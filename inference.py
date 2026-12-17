"""vLLM-Style Chunked Prefill & Continuous-Batching Inference Engine.

LLM inference has two phases with opposite hardware bottlenecks:
  1. Prefill (compute-bound): Processes many prompt tokens at once via dense GEMMs,
     saturating GPU Tensor Cores (on a T4, ~200+ tokens reaches the compute ridge point).
  2. Decode (memory-bandwidth-bound): Processes 1 token per active sequence. Every step
     must stream all ~2.4 GB of model weights from VRAM just to multiply a tiny
     (B, dim) matrix—leaving most Tensor Core FLOPs idle.

How "Piggybacking" Works
------------------------
Instead of running prefill and decode in separate stalls, this engine packs BOTH into
the same forward pass up to `max_num_batched_tokens` (decodes first, prefill chunks
filling the remaining budget):
  - The active decode tokens ALREADY force the GPU to load all model weights from VRAM
    into fast on-chip SRAM/registers for this step.
  - Piggybacking a prefill chunk (e.g. 256-512 tokens) onto that exact same forward
    pass reuses those already-loaded weights for `wqkv`, `wo`, `w13`, `w2`—turning
    wasted memory-bandwidth wait time into useful prefill compute with minimal extra
    step latency for active decode users.
  - Both prefill throughput stays high AND inter-token latency (TBT) stays smooth.

Continuous Batching WITH Decode-First Chunked Prefill:
   - Prioritizes 1 token for every active decode request first, then slices long
     prompts to fit the remaining `max_num_batched_tokens` budget. Short prompts finish
     in one step without waiting behind long ones, and active decodes never stall.
"""

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Iterator, Optional

import torch

from model import ModelArgs, SequenceStep, Transformer
from tokenizer import Tokenizer


@dataclass
class GenerationRequest:
    """Tracks the lifecycle of a single prompt from prefill through completion."""

    request_id: int             #  monotonically increasing (0, 1, 2, ...) for uniquely identifying requests
    prompt_tokens: list[int]
    max_gen_len: int             # max number of tokens to generate
    temperature: float
    top_p: float
    slot_idx: int = -1          # position in the KV cache for this sequence, ranges from 0 to max_num_seqs - 1
    num_prefilled: int = 0      # number of prompt tokens already processed
    generated_tokens: list[int] = field(default_factory=list)   # tokens generated so far, field(default_factory=list) tells Python's dataclasses module to call list() each time a new object is created, assigning a brand-new empty list [] to that specific instance
    pending_tokens: list[int] = field(default_factory=list)     # buffer only undecoded tail tokens for O(1) incremental detokenization.
    finished: bool = False      # whether the request is finished

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    @property
    def is_prefilling(self) -> bool:
        return self.num_prefilled < self.prompt_len 


@dataclass
class StreamChunk:
    """Incremental output emitted when a request samples a new token."""

    request_id: int
    token_id: int
    text_delta: str
    finished: bool


@dataclass
class _StepBatch:
    """Packed inputs and metadata built by the scheduler for one forward pass."""

    remaining_budget: int
    tokens: list[int] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    seq_steps: list[SequenceStep] = field(default_factory=list)
    logit_indices: list[int] = field(default_factory=list)
    sampling_reqs: list[GenerationRequest] = field(default_factory=list) # these are the requests that we will sample from after the forward pass

    def add_decode(self, req: GenerationRequest) -> None:
        """Schedule 1 decode token for an active generation request."""
        q_start = len(self.tokens)
        pos = req.prompt_len + len(req.generated_tokens) - 1

        self.tokens.append(req.generated_tokens[-1])
        self.positions.append(pos)
        self.seq_steps.append(
            SequenceStep(slot_idx=req.slot_idx, start_pos=pos, q_start=q_start, q_len=1)
        )
        self.logit_indices.append(q_start)
        self.sampling_reqs.append(req)
        self.remaining_budget -= 1

    def add_prefill(self, req: GenerationRequest) -> None:
        """Schedule up to `remaining_budget` prompt tokens (chunked automatically)."""
        remaining_prompt = req.prompt_len - req.num_prefilled
        chunk_len = min(remaining_prompt, self.remaining_budget)
        start_pos = req.num_prefilled
        q_start = len(self.tokens)

        self.tokens.extend(req.prompt_tokens[start_pos : start_pos + chunk_len])
        self.positions.extend(range(start_pos, start_pos + chunk_len))
        self.seq_steps.append(
            SequenceStep(
                slot_idx=req.slot_idx,
                start_pos=start_pos,
                q_start=q_start,
                q_len=chunk_len,
            )
        )
        req.num_prefilled += chunk_len
        self.remaining_budget -= chunk_len

        # Only compute logits & sample once the final prompt chunk finishes.
        if not req.is_prefilling:
            self.logit_indices.append(q_start + chunk_len - 1)
            self.sampling_reqs.append(req)


class InferenceEngine:
    """vLLM-style continuous-batching serving engine with chunked prefill and streaming."""

    def __init__(
        self,
        model: Transformer,
        tokenizer: Tokenizer,
        model_args: ModelArgs,
        max_num_batched_tokens: int = 512,
    ):
        assert model_args.max_batch_size > 0, "max_num_seqs must be positive"
        assert max_num_batched_tokens > 0, "max_num_batched_tokens must be positive"

        self.model = model
        self.tokenizer = tokenizer
        self.args = model_args
        self.max_num_seqs = model_args.max_batch_size
        self.max_num_batched_tokens = max_num_batched_tokens

        self._next_request_id = 0
        self._waiting: deque[GenerationRequest] = deque()
        self._active: dict[int, GenerationRequest] = {}     # dict keyed by request_id preserves FCFS order and gives O(1) removal.
        self._free_slots: deque[int] = deque(range(self.max_num_seqs))

    @staticmethod
    def build(
        checkpoints_dir: str,
        tokenizer_path: str,
        load_model: bool,
        max_seq_len: int,
        max_num_seqs: int,
        device: str,
        max_num_batched_tokens: int = 512,
        attn_version: str = "v3",
    ) -> "InferenceEngine":
        prev_time = time.time()
        checkpoint = None
        if load_model:
            checkpoints = sorted(Path(checkpoints_dir).glob("*.pth"))
            assert len(checkpoints) > 0, f"no checkpoint files found in {checkpoints_dir}"
            ckpt_path = checkpoints[0]
            print(f'Loading checkpoint "{ckpt_path}"')
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            print(f"Loaded checkpoint in {time.time() - prev_time:.2f}s")
            prev_time = time.time()

        with open(Path(checkpoints_dir) / "params.json", "r") as f:
            params = json.loads(f.read())
        params = {k: v for k, v in params.items() if k in ModelArgs.__dataclass_fields__}

        tokenizer = Tokenizer(tokenizer_path)
        model_args = ModelArgs(
            max_seq_len=max_seq_len,
            max_batch_size=max_num_seqs,
            attn_version=attn_version,
            device=device,
            **params,
        )
        model_args.vocab_size = tokenizer.n_words

        # Match checkpoint precision before allocating model weights and KV caches.
        if device == "cuda":
            torch.set_default_tensor_type(torch.cuda.HalfTensor)
        else:
            torch.set_default_tensor_type(torch.BFloat16Tensor)

        model = Transformer(model_args).to(device)
        model.eval()

        if load_model and checkpoint is not None:
            checkpoint.pop("rope.freqs", None)
            # Needed only if fused QKV (wqkv: v2/v3) and SwiGLU (w13) projections are used.
            for i in range(model_args.n_layers):
                p = f"layers.{i}."
                if attn_version != "v1":
                    checkpoint[f"{p}attention.wqkv.weight"] = torch.cat(
                        [
                            checkpoint.pop(f"{p}attention.wq.weight"),
                            checkpoint.pop(f"{p}attention.wk.weight"),
                            checkpoint.pop(f"{p}attention.wv.weight"),
                        ],
                        dim=0,
                    )
                checkpoint[f"{p}feed_forward.w13.weight"] = torch.cat(
                    [
                        checkpoint.pop(f"{p}feed_forward.w1.weight"),
                        checkpoint.pop(f"{p}feed_forward.w3.weight"),
                    ],
                    dim=0,
                )

            # Llama 3.2 1B ties lm_head (output.weight) to token embeddings.
            weights_are_tied = "output.weight" not in checkpoint
            if weights_are_tied:
                checkpoint["output.weight"] = checkpoint["tok_embeddings.weight"]

            model.load_state_dict(checkpoint, strict=True)
            if weights_are_tied:
                model.output.weight = model.tok_embeddings.weight
            del checkpoint
            print(f"Loaded state dict in {time.time() - prev_time:.2f}s")

        return InferenceEngine(
            model=model,
            tokenizer=tokenizer,
            model_args=model_args,
            max_num_batched_tokens=max_num_batched_tokens,
        )

    def add_request(
        self,
        prompt: str,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
    ) -> int:
        """Tokenizes a prompt and appends a GenerationRequest to _waiting."""
        prompt_tokens = self.tokenizer.encode(prompt, bos=True, eos=False)
        assert len(prompt_tokens) < self.args.max_seq_len, (
            f"prompt length ({len(prompt_tokens)}) must be less than max_seq_len ({self.args.max_seq_len})"
        )

        available_gen = self.args.max_seq_len - len(prompt_tokens)
        effective_max_gen = available_gen if max_gen_len is None else min(max_gen_len, available_gen)
        assert effective_max_gen > 0, "max_gen_len must be positive"

        request_id = self._next_request_id
        self._next_request_id += 1
        self._waiting.append(
            GenerationRequest(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                max_gen_len=effective_max_gen,
                temperature=temperature,
                top_p=top_p,
            )
        )
        return request_id

    # checks if there are any requests in _waiting or _active, self._waiting/self._active return False if empty
    def has_pending_requests(self) -> bool: 
        return bool(self._waiting or self._active)

    def step(self) -> list[StreamChunk]:
        """Run one vLLM-style iteration: Schedule -> Forward -> Sample & Emit."""
        if not self.has_pending_requests():
            return []

        batch = self._schedule_step()
        logits = self._run_model(batch)
        return self._process_outputs(batch, logits)

    def _schedule_step(self) -> _StepBatch:
        """Allocate `max_num_batched_tokens` across decodes first, then prefill chunks."""
        batch = _StepBatch(remaining_budget=self.max_num_batched_tokens)

        # 1. Decodes first: active generation requests always get priority (1 token each).
        for req in self._active.values():
            if req.is_prefilling:
                continue
            if batch.remaining_budget <= 0:
                break
            batch.add_decode(req)

        # 2. Continue already-admitted requests that are still mid-prefill.
        for req in self._active.values():
            if not req.is_prefilling:
                continue
            if batch.remaining_budget <= 0:
                break
            batch.add_prefill(req)

        # 3. Admit waiting requests while both sequence slots and token budget allow.
        while batch.remaining_budget > 0 and self._waiting and self._free_slots:
            req = self._waiting.popleft()
            req.slot_idx = self._free_slots.popleft()
            self._active[req.request_id] = req
            batch.add_prefill(req)

        return batch

    def _run_model(self, batch: _StepBatch) -> torch.Tensor:
        """Execute one packed forward pass and return logits for sampling requests only."""
        device = self.args.device
        tokens = torch.tensor(batch.tokens, dtype=torch.long, device=device).unsqueeze(0)   # (1, total_tokens)
        positions = torch.tensor(batch.positions, dtype=torch.long, device=device)          # (total_tokens,)
        logit_idx_tensor = torch.tensor(batch.logit_indices, dtype=torch.long, device=device) # (num_sampling_reqs,)

        with torch.inference_mode():
            logits = self.model.forward(
                tokens, positions, batch.seq_steps, logit_indices=logit_idx_tensor
            )
        return logits[0]  # (num_sampling_reqs, vocab_size)

    def _process_outputs(
        self, batch: _StepBatch, logits: torch.Tensor     # (num_sampling_reqs, vocab_size)
    ) -> list[StreamChunk]:
        """Sample next tokens in batch, emit text deltas, and recycle finished KV slots."""
        if not batch.sampling_reqs:
            return []

        # Sample all requests on GPU in groups by (temperature, top_p).
        sampled_ids = self._sample_batch(logits, batch.sampling_reqs)

        stream_chunks: list[StreamChunk] = []
        for req, next_token in zip(batch.sampling_reqs, sampled_ids):
            hit_stop = next_token in self.tokenizer.stop_tokens
            if not hit_stop:
                req.generated_tokens.append(next_token)
                req.pending_tokens.append(next_token)

            req.finished = hit_stop or len(req.generated_tokens) >= req.max_gen_len
            stream_chunks.append(
                StreamChunk(
                    request_id=req.request_id,
                    token_id=next_token,
                    text_delta=self._decode_delta(req),
                    finished=req.finished,
                )
            )
            if req.finished:
                self._free_slots.append(req.slot_idx)
                del self._active[req.request_id]

        return stream_chunks

    def _decode_delta(self, req: GenerationRequest) -> str:
        if not req.pending_tokens:
            return ""
        text = self.tokenizer.decode(req.pending_tokens)
        if req.finished or not text.endswith("\ufffd"):
            req.pending_tokens.clear()
            return text
        return ""

    def stream(
        self,
        prompts: list[str],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
    ) -> Iterator[StreamChunk]:
        """Enqueue a batch of prompts and yield generated tokens as they arrive."""
        for prompt in prompts:
            self.add_request(
                prompt,
                temperature=temperature,
                top_p=top_p,
                max_gen_len=max_gen_len,
            )

        while self.has_pending_requests():
            yield from self.step()      # self.step() returns a list[StreamChunk]. It yields each StreamChunk to the caller immediately as step() produces it. This is how we achieve concurrent streaming: as soon as one request is ready, it's yielded.

    def generate(
        self,
        prompts: list[str],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
    ) -> tuple[list[list[int]], list[str]]:
        """Offline helper that collects streamed outputs in original prompt order."""
        prompt_tokens = [self.tokenizer.encode(p, bos=True, eos=False) for p in prompts]
        req_ids = [
            self.add_request(
                prompt,
                temperature=temperature,
                top_p=top_p,
                max_gen_len=max_gen_len,
            )
            for prompt in prompts
        ]
        gen_tokens: dict[int, list[int]] = {req_id: [] for req_id in req_ids}

        while self.has_pending_requests():
            for chunk in self.step():
                if chunk.token_id not in self.tokenizer.stop_tokens:
                    gen_tokens[chunk.request_id].append(chunk.token_id)

        out_tokens = [prompt_tokens[i] + gen_tokens[req_id] for i, req_id in enumerate(req_ids)]
        out_texts = [self.tokenizer.decode(tokens) for tokens in out_tokens]
        return out_tokens, out_texts

    def _sample_batch(
        self, logits: torch.Tensor, sampling_reqs: list[GenerationRequest]   # logits: (num_sampling_reqs, vocab_size)
    ) -> list[int]:
        """Batch-sample on GPU grouped by (temperature, top_p)."""
        groups: dict[tuple[float, float], list[int]] = {}
        for i, req in enumerate(sampling_reqs):
            groups.setdefault((req.temperature, req.top_p), []).append(i)

        next_tokens = torch.empty(len(sampling_reqs), dtype=torch.long, device=logits.device)
        for (temperature, top_p), idxs in groups.items():
            group_logits = logits[idxs]                                     # (num_sampling_reqs_in_group, vocab_size)
            if temperature > 0:
                probs = torch.softmax(group_logits.float() / temperature, dim=-1)   # (num_sampling_reqs_in_group, vocab_size)
                next_tokens[idxs] = self._sample_top_p(probs, top_p).squeeze(-1)  # (num_sampling_reqs_in_group, 1) -> (num_sampling_reqs_in_group,)
            else:
                next_tokens[idxs] = torch.argmax(group_logits, dim=-1)        # (num_sampling_reqs_in_group,)

        return next_tokens.tolist()

    def _sample_top_p(
        self, probs: torch.Tensor, p: float, top_k: int = 256
    ) -> torch.Tensor:
        # pre-filter top k so sort only runs on `top_k` candidates, not 128k vocab.
        if p >= 1.0:
            return torch.multinomial(probs, num_samples=1)

        k = min(top_k, probs.shape[-1])
        top_probs, top_idx = torch.topk(probs, k=k, dim=-1, sorted=False)
        probs_sort, sort_idx = torch.sort(top_probs, dim=-1, descending=True)
        probs_idx = torch.gather(top_idx, -1, sort_idx)

        probs_sum = torch.cumsum(probs_sort, dim=-1)
        mask = probs_sum - probs_sort > p
        probs_sort[mask] = 0.0
        probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
        next_token = torch.multinomial(probs_sort, num_samples=1)
        return torch.gather(probs_idx, -1, next_token)              


if __name__ == "__main__":
    torch.manual_seed(0)

    allow_cuda = True
    device = "cuda" if torch.cuda.is_available() and allow_cuda else "cpu"

    prompts = [
        "Simply put, the theory of relativity states that ",
        "If Google was an Italian company founded in Milan, it would",
        """Translate English to French:

        sea otter => loutre de mer
        peppermint => menthe poivrée
        plush girafe => girafe peluche
        cheese =>""",
        """Tell me if the following person is actually Doraemon disguised as human:
        Name: Umar Jamil
        Decision:
        """,
    ]

    engine = InferenceEngine.build(
        checkpoints_dir="/content/drive/MyDrive/Llama-3.2-1B/original",
        tokenizer_path="/content/drive/MyDrive/Llama-3.2-1B/original/tokenizer.model",
        load_model=True,
        max_seq_len=1024,
        max_num_seqs=len(prompts),
        device=device,
        max_num_batched_tokens=512,
    )

    buffers: dict[int, list[str]] = {i: [p] for i, p in enumerate(prompts)}
    for chunk in engine.stream(prompts, max_gen_len=64):
        if chunk.text_delta:
            buffers[chunk.request_id].append(chunk.text_delta)
        if chunk.finished:
            print(f"[Request {chunk.request_id} finished]")
            print("".join(buffers[chunk.request_id]))
            print("-" * 50)
