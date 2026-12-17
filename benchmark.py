"""Benchmark chunked_prefill (model.py + inference.py) against vLLM on ShareGPT.

Example Colab usage:
    python benchmark.py \
        --checkpoints-dir /content/drive/MyDrive/Llama-3.2-1B/original \
        --tokenizer-path /content/drive/MyDrive/Llama-3.2-1B/original/tokenizer.model \
        --hf-model meta-llama/Llama-3.2-1B \
        --num-prompts 50
"""

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import time
from typing import Optional

import torch

from inference import InferenceEngine
from tokenizer import Tokenizer


@dataclass
class BenchmarkMetrics:
    name: str
    num_prompts: int
    total_prompt_tokens: int
    total_gen_tokens: int
    total_time_s: float
    ttft_ms: list[float]
    tbt_ms: list[float]
    peak_vram_mb: float

    @property
    def output_tok_per_s(self) -> float:
        return self.total_gen_tokens / self.total_time_s if self.total_time_s > 0 else 0.0

    @property
    def total_tok_per_s(self) -> float:
        total = self.total_prompt_tokens + self.total_gen_tokens
        return total / self.total_time_s if self.total_time_s > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = min(int(round((pct / 100.0) * (len(sorted_vals) - 1))), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _sync_cuda(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def load_sharegpt_prompts(
    tokenizer: Tokenizer,
    num_prompts: int,
    max_seq_len: int,
    max_gen_len: int,
    dataset_path: Optional[str] = None,
) -> list[str]:
    """Load variable-length ShareGPT prompts filtered to fit `max_seq_len - max_gen_len`."""
    max_prompt_len = max_seq_len - max_gen_len
    raw_prompts: list[str] = []

    if dataset_path:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            convs = item.get("conversations", [])
            if convs and isinstance(convs[0], dict) and convs[0].get("value"):
                raw_prompts.append(convs[0]["value"])
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset(
                "anon8231489123/ShareGPT_Vicuna_unfiltered",
                data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
                split="train",
            )
            for item in ds:
                convs = item.get("conversations", [])
                if convs and convs[0].get("from") in ("human", "user") and convs[0].get("value"):
                    raw_prompts.append(convs[0]["value"])
                if len(raw_prompts) >= num_prompts * 4:
                    break
        except Exception as exc:
            print(f"[WARN] Could not load ShareGPT ({exc}); using synthetic mixed-length fallback.")
            short = "Explain why the sky is blue in one sentence."
            medium = "Summarize the key differences between TCP and UDP in networking, including reliability, ordering, and typical use cases. " * 4
            long_p = "Analyze the trade-offs between memory-bandwidth-bound decoding and compute-bound prefill in transformer serving systems. " * 20
            raw_prompts = [short, medium, long_p] * ((num_prompts // 3) + 1)

    filtered: list[str] = []
    for prompt in raw_prompts:
        tok_len = len(tokenizer.encode(prompt, bos=True, eos=False))
        if 4 <= tok_len < max_prompt_len:
            filtered.append(prompt)
        if len(filtered) >= num_prompts:
            break

    assert len(filtered) > 0, "No valid prompts found within max_seq_len - max_gen_len."
    print(f"Prepared {len(filtered)} prompts (max prompt tokens < {max_prompt_len}).")
    return filtered


def benchmark_custom_engine(
    prompts: list[str],
    checkpoints_dir: str,
    tokenizer_path: str,
    max_seq_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_gen_len: int,
    temperature: float,
    top_p: float,
    device: str,
    attn_version: str = "v3",
) -> BenchmarkMetrics:
    engine = InferenceEngine.build(
        checkpoints_dir=checkpoints_dir,
        tokenizer_path=tokenizer_path,
        load_model=True,
        max_seq_len=max_seq_len,
        max_num_seqs=max_num_seqs,
        device=device,
        max_num_batched_tokens=max_num_batched_tokens,
        attn_version=attn_version,
    )

    # Warm up with max_num_seqs short prompts so full-batch paths are initialized before timing.
    warmup_prompts = ["Hello, how are you?"] * max_num_seqs
    for _ in engine.stream(warmup_prompts, temperature=temperature, top_p=top_p, max_gen_len=8):
        pass
    _sync_cuda(device)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prompt_tokens_total = sum(len(engine.tokenizer.encode(p, bos=True, eos=False)) for p in prompts)
    gen_counts: dict[int, int] = {}
    first_tok_time: dict[int, float] = {}
    last_tok_time: dict[int, float] = {}
    ttft_ms: list[float] = []
    tbt_ms: list[float] = []

    _sync_cuda(device)
    t_start = time.perf_counter()

    req_submit_times: dict[int, float] = {}
    for p in prompts:
        req_id = engine.add_request(p, temperature=temperature, top_p=top_p, max_gen_len=max_gen_len)
        req_submit_times[req_id] = t_start
        gen_counts[req_id] = 0

    while engine.has_pending_requests():
        chunks = engine.step()
        _sync_cuda(device)
        now = time.perf_counter()

        for chunk in chunks:
            rid = chunk.request_id
            gen_counts[rid] += 1
            if rid not in first_tok_time:
                first_tok_time[rid] = now
                ttft_ms.append((now - req_submit_times[rid]) * 1000.0)
            else:
                tbt_ms.append((now - last_tok_time[rid]) * 1000.0)
            last_tok_time[rid] = now

    _sync_cuda(device)
    total_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    # Free GPU memory cleanly before running vLLM.
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return BenchmarkMetrics(
        name=f"Custom Engine (SelfAttention_{attn_version})",
        num_prompts=len(prompts),
        total_prompt_tokens=prompt_tokens_total,
        total_gen_tokens=sum(gen_counts.values()),
        total_time_s=total_time_s,
        ttft_ms=ttft_ms,
        tbt_ms=tbt_ms,
        peak_vram_mb=peak_vram_mb,
    )


def benchmark_vllm(
    prompts: list[str],
    hf_model: str,
    max_seq_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_gen_len: int,
    temperature: float,
    top_p: float,
    gpu_memory_utilization: float,
) -> BenchmarkMetrics:
    from vllm import EngineArgs, LLMEngine, SamplingParams

    engine_args = EngineArgs(
        model=hf_model,
        dtype="float16",  # T4 (Turing) requires float16.
        max_model_len=max_seq_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_chunked_prefill=True,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    engine = LLMEngine.from_engine_args(engine_args)
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        max_tokens=max_gen_len,
    )

    # Warm up with max_num_seqs short prompts so vLLM's full-batch CUDA graphs are captured before timing.
    warmup_params = SamplingParams(
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        max_tokens=8,
    )
    for i in range(max_num_seqs):
        engine.add_request(f"warmup_{i}", "Hello, how are you?", warmup_params)
    while engine.has_unfinished_requests():
        engine.step()
    _sync_cuda("cuda")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prev_len: dict[str, int] = {}
    last_tok_time: dict[str, float] = {}
    ttft_ms: list[float] = []
    tbt_ms: list[float] = []
    total_prompt_tokens = 0
    total_gen_tokens = 0

    _sync_cuda("cuda")
    t_start = time.perf_counter()

    for i, p in enumerate(prompts):
        rid = str(i)
        engine.add_request(rid, p, sampling_params)
        prev_len[rid] = 0

    while engine.has_unfinished_requests():
        outputs = engine.step()
        _sync_cuda("cuda")
        now = time.perf_counter()

        for out in outputs:
            rid = out.request_id
            cur_len = len(out.outputs[0].token_ids)
            if cur_len > prev_len[rid]:
                if prev_len[rid] == 0:
                    ttft_ms.append((now - t_start) * 1000.0)
                else:
                    tbt_ms.append((now - last_tok_time[rid]) * 1000.0)
                last_tok_time[rid] = now
                prev_len[rid] = cur_len
            if out.finished:
                total_prompt_tokens += len(out.prompt_token_ids or [])
                total_gen_tokens += cur_len

    _sync_cuda("cuda")
    total_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return BenchmarkMetrics(
        name="vLLM",
        num_prompts=len(prompts),
        total_prompt_tokens=total_prompt_tokens,
        total_gen_tokens=total_gen_tokens,
        total_time_s=total_time_s,
        ttft_ms=ttft_ms,
        tbt_ms=tbt_ms,
        peak_vram_mb=peak_vram_mb,
    )


def print_report(results: list[BenchmarkMetrics]) -> None:
    print("\n" + "=" * 76)
    print("BENCHMARK RESULTS (ShareGPT / Mixed-Length Workload)")
    print("=" * 76)
    for r in results:
        mean_ttft = sum(r.ttft_ms) / len(r.ttft_ms) if r.ttft_ms else 0.0
        mean_tbt = sum(r.tbt_ms) / len(r.tbt_ms) if r.tbt_ms else 0.0
        print(f"\n[{r.name}]")
        print(f"  Prompts            : {r.num_prompts}")
        print(f"  Prompt / Gen Tokens: {r.total_prompt_tokens} / {r.total_gen_tokens}")
        print(f"  Total Time         : {r.total_time_s:.2f} s")
        print(f"  Output Throughput  : {r.output_tok_per_s:.2f} tok/s")
        print(f"  Total Throughput   : {r.total_tok_per_s:.2f} tok/s")
        print(
            f"  TTFT (ms)          : mean={mean_ttft:.1f} | p50={_percentile(r.ttft_ms, 50):.1f} | p95={_percentile(r.ttft_ms, 95):.1f}"
        )
        print(
            f"  TBT / ITL (ms)     : mean={mean_tbt:.2f} | p50={_percentile(r.tbt_ms, 50):.2f} | p95={_percentile(r.tbt_ms, 95):.2f} | p99={_percentile(r.tbt_ms, 99):.2f}"
        )
        print(f"  Peak Driver VRAM   : {r.peak_vram_mb:.1f} MB")

    vllm_res = next((r for r in results if r.name == "vLLM"), None)
    if vllm_res is not None and len(results) >= 2:
        print("\n" + "-" * 76)
        for r in results:
            if r is vllm_res:
                continue
            speedup = vllm_res.output_tok_per_s / max(r.output_tok_per_s, 1e-9)
            print(f"Relative Output Throughput: vLLM is {speedup:.2f}x vs. {r.name}")
    print("=" * 76)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark SelfAttention v1/v2/v3 vs vLLM on T4.")
    parser.add_argument(
        "--mode",
        choices=["all", "both", "v1", "v2", "v3", "vllm"],
        default="all",
        help="all: v1 + v2 + v3 + vLLM; both: v3 + vLLM.",
    )
    parser.add_argument("--checkpoints-dir", default="/content/drive/MyDrive/Llama-3.2-1B/original")
    parser.add_argument("--tokenizer-path", default="/content/drive/MyDrive/Llama-3.2-1B/original/tokenizer.model")
    parser.add_argument("--hf-model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--dataset-path", default=None, help="Optional local ShareGPT JSON file.")
    parser.add_argument("--num-prompts", type=int, default=50)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-gen-len", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--vllm-gpu-util", type=float, default=0.75)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer(args.tokenizer_path)
    prompts = load_sharegpt_prompts(
        tokenizer=tokenizer,
        num_prompts=args.num_prompts,
        max_seq_len=args.max_seq_len,
        max_gen_len=args.max_gen_len,
        dataset_path=args.dataset_path,
    )

    results: list[BenchmarkMetrics] = []
    versions_to_run = (
        ["v1", "v2", "v3"] if args.mode == "all"
        else ["v3"] if args.mode == "both"
        else [args.mode] if args.mode in ("v1", "v2", "v3")
        else []
    )
    for version in versions_to_run:
        results.append(
            benchmark_custom_engine(
                prompts=prompts,
                checkpoints_dir=args.checkpoints_dir,
                tokenizer_path=args.tokenizer_path,
                max_seq_len=args.max_seq_len,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_gen_len=args.max_gen_len,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
                attn_version=version,
            )
        )

    if args.mode in ("all", "both", "vllm"):
        results.append(
            benchmark_vllm(
                prompts=prompts,
                hf_model=args.hf_model,
                max_seq_len=args.max_seq_len,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_gen_len=args.max_gen_len,
                temperature=args.temperature,
                top_p=args.top_p,
                gpu_memory_utilization=args.vllm_gpu_util,
            )
        )

    print_report(results)
