from dataclasses import dataclass
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rope import apply_rotary_embeddings, precompute_theta_pos_frequencies


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5

    rope_theta: float = 500000.0
    use_scaled_rope: bool = True
    rope_scaling_factor: float = 32.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_original_max_position: int = 8192

    max_batch_size: int = 32
    max_seq_len: int = 2048
    attn_version: str = "v3"  # "v1" (naive), "v2" (SDPA + fused QKV), "v3" (vectorized decode + SDPA)

    device: str = None


@dataclass
class SequenceStep:
    """Describes one sequence's token slice inside a packed forward step."""
    slot_idx: int   # KV cache slot index
    start_pos: int  # KV cache start position
    q_start: int    # Query start position
    q_len: int      # Query length


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        # Fused F.rms_norm kernel instead of manual fp32 pow/mean/rsqrt.
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x.unsqueeze(3)
        .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
        .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
    )


class SelfAttention_v1(nn.Module):
    """v1: Unfused QKV + manual attention + repeat_kv + BSND (Batch, Max_Seq_Len, Num_KV_Heads, Head_Dim) KV cache."""

    def __init__(self, args: ModelArgs):
        super().__init__()

        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_heads_q = args.n_heads
        self.n_rep = self.n_heads_q // self.n_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.register_buffer(
            "cache_k",
            torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)),
            persistent=False,
        )
        self.register_buffer(
            "cache_v",
            torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)),
            persistent=False,
        )
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones((args.max_seq_len, args.max_seq_len), dtype=torch.bool)).view(
                1, 1, args.max_seq_len, args.max_seq_len
            ),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_complex: torch.Tensor,
        seq_steps: list[SequenceStep],
        decode_ctx=None,
    ):
        batch_size, total_tokens, _ = x.shape  # (1, total_tokens, dim)
        assert batch_size == 1, "Packed forward expects batch_size == 1"

        xq = self.wq(x).view(1, total_tokens, self.n_heads_q, self.head_dim)   # (1, total_tokens, n_heads_q, head_dim)
        xk = self.wk(x).view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)
        xv = self.wv(x).view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)

        xq = apply_rotary_embeddings(xq, freqs_complex, device=x.device)       # (1, total_tokens, n_heads_q, head_dim)
        xk = apply_rotary_embeddings(xk, freqs_complex, device=x.device)       # (1, total_tokens, n_kv_heads, head_dim)

        attn_outputs = []
        for step in seq_steps:
            q_end = step.q_start + step.q_len
            kv_len = step.start_pos + step.q_len

            q_i = xq[:, step.q_start:q_end]  # (1, q_len, n_heads_q, head_dim)
            k_i = xk[0, step.q_start:q_end]  # (q_len, n_kv_heads, head_dim)
            v_i = xv[0, step.q_start:q_end]  # (q_len, n_kv_heads, head_dim)

            self.cache_k[step.slot_idx, step.start_pos:kv_len] = k_i
            self.cache_v[step.slot_idx, step.start_pos:kv_len] = v_i

            keys = self.cache_k[step.slot_idx : step.slot_idx + 1, :kv_len]    # (1, kv_len, n_kv_heads, head_dim)
            values = self.cache_v[step.slot_idx : step.slot_idx + 1, :kv_len]  # (1, kv_len, n_kv_heads, head_dim)

            keys = repeat_kv(keys, self.n_rep)    # (1, kv_len, n_heads_q, head_dim)
            values = repeat_kv(values, self.n_rep)  # (1, kv_len, n_heads_q, head_dim)

            q = q_i.transpose(1, 2)     # (1, n_heads_q, q_len, head_dim)
            k = keys.transpose(1, 2)    # (1, n_heads_q, kv_len, head_dim)
            v = values.transpose(1, 2)  # (1, n_heads_q, kv_len, head_dim)

            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (1, n_heads_q, q_len, kv_len)
            att = att.masked_fill(
                self.causal_mask[:, :, step.start_pos:kv_len, :kv_len] == 0,
                float("-inf"),
            )
            att = F.softmax(att.float(), dim=-1).type_as(q)  # (1, n_heads_q, q_len, kv_len)
            y = att @ v                                      # (1, n_heads_q, q_len, head_dim)

            y = y.transpose(1, 2).contiguous().view(1, step.q_len, -1)  # (1, q_len, dim)
            attn_outputs.append(y)

        output = torch.cat(attn_outputs, dim=1)  # (1, total_tokens, dim)
        return self.wo(output)                   # (1, total_tokens, dim)


class SelfAttention_v2(nn.Module):
    """v2: Fused QKV + BNSD (Batch, Num_KV_Heads, Max_Seq_Len, Head_Dim) KV cache + per-sequence SDPA (F.scaled_dot_product_attention)."""

    def __init__(self, args: ModelArgs):
        super().__init__()

        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_heads_q = args.n_heads
        self.head_dim = args.dim // args.n_heads
        self.q_dim = self.n_heads_q * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.wqkv = nn.Linear(args.dim, self.q_dim + 2 * self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, args.dim, bias=False)

        self.register_buffer(
            "cache_k",
            torch.zeros((args.max_batch_size, self.n_kv_heads, args.max_seq_len, self.head_dim)),
            persistent=False,
        )
        self.register_buffer(
            "cache_v",
            torch.zeros((args.max_batch_size, self.n_kv_heads, args.max_seq_len, self.head_dim)),
            persistent=False,
        )
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones((args.max_seq_len, args.max_seq_len), dtype=torch.bool)).view(
                1, 1, args.max_seq_len, args.max_seq_len
            ),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_complex: torch.Tensor,
        seq_steps: list[SequenceStep],
        decode_ctx=None,
    ):
        batch_size, total_tokens, _ = x.shape  # (1, total_tokens, dim)
        assert batch_size == 1, "Packed forward expects batch_size == 1"

        xq, xk, xv = self.wqkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        xq = xq.view(1, total_tokens, self.n_heads_q, self.head_dim)   # (1, total_tokens, n_heads_q, head_dim)
        xk = xk.view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)
        xv = xv.view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)

        xq = apply_rotary_embeddings(xq, freqs_complex, device=x.device)
        xk = apply_rotary_embeddings(xk, freqs_complex, device=x.device)

        xq = xq.transpose(1, 2)  # (1, n_heads_q, total_tokens, head_dim)
        xk = xk.transpose(1, 2)  # (1, n_kv_heads, total_tokens, head_dim)
        xv = xv.transpose(1, 2)  # (1, n_kv_heads, total_tokens, head_dim)

        attn_outputs = []
        for step in seq_steps:
            q_end = step.q_start + step.q_len
            kv_len = step.start_pos + step.q_len

            q_i = xq[:, :, step.q_start:q_end, :]  # (1, n_heads_q, q_len, head_dim)
            k_i = xk[0, :, step.q_start:q_end, :]  # (n_kv_heads, q_len, head_dim)
            v_i = xv[0, :, step.q_start:q_end, :]  # (n_kv_heads, q_len, head_dim)

            self.cache_k[step.slot_idx, :, step.start_pos:kv_len, :] = k_i
            self.cache_v[step.slot_idx, :, step.start_pos:kv_len, :] = v_i

            keys = self.cache_k[step.slot_idx : step.slot_idx + 1, :, :kv_len, :]    # (1, n_kv_heads, kv_len, head_dim)
            values = self.cache_v[step.slot_idx : step.slot_idx + 1, :, :kv_len, :]  # (1, n_kv_heads, kv_len, head_dim)

            attn_mask = self.causal_mask[:, :, step.start_pos:kv_len, :kv_len]       # (1, 1, q_len, kv_len)
            y = F.scaled_dot_product_attention(
                q_i,
                keys,
                values,
                attn_mask=attn_mask,
                enable_gqa=True,
            )  # (1, n_heads_q, q_len, head_dim)

            y = y.transpose(1, 2).contiguous().view(1, step.q_len, -1)  # (1, q_len, dim)
            attn_outputs.append(y)

        output = torch.cat(attn_outputs, dim=1)  # (1, total_tokens, dim)
        return self.wo(output)                   # (1, total_tokens, dim)


class SelfAttention_v3(SelfAttention_v2):
    """ 
        Issue:
            In SelfAttention_v2.forward, wqkv, RoPE and wo already process all packed tokens in one GPU op, except attention, which drops into a Python loop for step in seq_steps:
            When max_batch_size (32) requests are decoding (q_len = 1 each):
                - Every layer executes 32 separate Python iterations: slicing q_i/k_i/v_i, writing 1 token to cache_k/cache_v, slicing keys/values, slicing causal_mask, launching F.scaled_dot_product_attention for just 1 query token, and reshaping.
                - Across 16 layers, that is 16 × 32 = 512 separate SDPA kernel launches (plus thousands of tiny slice/view ops) per single token 

        Fix: We Can Vectorize Decodes
            - Our scheduler already places all decode tokens contiguously at the front (0 .. B_d - 1), and any prefill chunks after them (B_d .. total_tokens - 1).
            - The only reason all B_d decode sequences couldn't be stacked directly is that each sequence has a different kv_len. We solve that by reading up to max_kv_len (across all decode requests) and passing one boolean decode_mask to hide slots past each sequence's own kv_len.

        Result: 
            - Slice all B_d queries at once -> One vectorized KV cache write -> One vectorized KV cache gather -> One single batched SDPA launch for all B_d decodes
            - Keep the existing loop only for prefill_steps
        
        Impact:
            - This reduces decode attention from 16 × B_d (max 32) = (up to 512) SDPA launches + Python loop iterations per step down to 16 batched SDPA launches per step.
    """

    """v3: Vectorizes all decode (q_len == 1) tokens into one batched SDPA call per layer."""

    def forward(
        self,
        x: torch.Tensor,
        freqs_complex: torch.Tensor,
        seq_steps: list[SequenceStep],
        decode_ctx=None,
    ):
        batch_size, total_tokens, _ = x.shape  # (1, total_tokens, dim)
        assert batch_size == 1, "Packed forward expects batch_size == 1"

        xq, xk, xv = self.wqkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        xq = xq.view(1, total_tokens, self.n_heads_q, self.head_dim)   # (1, total_tokens, n_heads_q, head_dim)
        xk = xk.view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)
        xv = xv.view(1, total_tokens, self.n_kv_heads, self.head_dim)  # (1, total_tokens, n_kv_heads, head_dim)

        xq = apply_rotary_embeddings(xq, freqs_complex, device=x.device)
        xk = apply_rotary_embeddings(xk, freqs_complex, device=x.device)

        xq = xq.transpose(1, 2)  # (1, n_heads_q, total_tokens, head_dim)
        xk = xk.transpose(1, 2)  # (1, n_kv_heads, total_tokens, head_dim)
        xv = xv.transpose(1, 2)  # (1, n_kv_heads, total_tokens, head_dim)

        n_decodes, decode_slots, decode_pos, max_kv_len, decode_mask, prefill_steps = decode_ctx
        outputs = []

        # 1. Batched decode
        if n_decodes > 0:
            # Slice all decode queries at once
            q_dec = xq[0, :, :n_decodes, :].transpose(0, 1).unsqueeze(2)  # (B_d, n_heads_q, 1, head_dim)
            k_dec = xk[0, :, :n_decodes, :].transpose(0, 1)               # (B_d, n_kv_heads, head_dim)
            v_dec = xv[0, :, :n_decodes, :].transpose(0, 1)               # (B_d, n_kv_heads, head_dim)

            # One vectorized KV cache write
            self.cache_k[decode_slots, :, decode_pos, :] = k_dec
            self.cache_v[decode_slots, :, decode_pos, :] = v_dec

            # One vectorized KV cache gather
            keys = self.cache_k[decode_slots, :, :max_kv_len, :]          # (B_d, n_kv_heads, max_kv_len, head_dim)
            values = self.cache_v[decode_slots, :, :max_kv_len, :]        # (B_d, n_kv_heads, max_kv_len, head_dim)

            # One single batched SDPA launch for all B_d decodes
            y_dec = F.scaled_dot_product_attention(
                q_dec,
                keys,
                values,
                attn_mask=decode_mask,                                    # (B_d, 1, 1, max_kv_len)
                enable_gqa=True,
            )  # (B_d, n_heads_q, 1, head_dim)
            outputs.append(y_dec.squeeze(2).reshape(1, n_decodes, -1))    # (1, B_d, dim)

        # 2. Prefill chunks (usually 0-2 chunks per step).
        for step in prefill_steps:
            q_end = step.q_start + step.q_len
            kv_len = step.start_pos + step.q_len

            q_i = xq[:, :, step.q_start:q_end, :]  # (1, n_heads_q, q_len, head_dim)
            k_i = xk[0, :, step.q_start:q_end, :]  # (n_kv_heads, q_len, head_dim)
            v_i = xv[0, :, step.q_start:q_end, :]  # (n_kv_heads, q_len, head_dim)

            self.cache_k[step.slot_idx, :, step.start_pos:kv_len, :] = k_i
            self.cache_v[step.slot_idx, :, step.start_pos:kv_len, :] = v_i

            keys = self.cache_k[step.slot_idx : step.slot_idx + 1, :, :kv_len, :]    # (1, n_kv_heads, kv_len, head_dim)
            values = self.cache_v[step.slot_idx : step.slot_idx + 1, :, :kv_len, :]  # (1, n_kv_heads, kv_len, head_dim)

            attn_mask = self.causal_mask[:, :, step.start_pos:kv_len, :kv_len]       # (1, 1, q_len, kv_len)
            y = F.scaled_dot_product_attention(
                q_i,
                keys,
                values,
                attn_mask=attn_mask,
                enable_gqa=True,
            )  # (1, n_heads_q, q_len, head_dim)
            outputs.append(y.transpose(1, 2).contiguous().view(1, step.q_len, -1))   # (1, q_len, dim)

        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)  # (1, total_tokens, dim)
        return self.wo(output)                                                   # (1, total_tokens, dim)


ATTN_VERSIONS = {
    "v1": SelfAttention_v1,
    "v2": SelfAttention_v2,
    "v3": SelfAttention_v3,
}

class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        hidden_dim = 4 * args.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)
        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)

        # Old unfused SwiGLU projections:
        # self.w1 = nn.Linear(args.dim, hidden_dim, bias=False)
        # self.w2 = nn.Linear(hidden_dim, args.dim, bias=False)
        # self.w3 = nn.Linear(args.dim, hidden_dim, bias=False)

        # Fuse w1 and w3 into a single linear projection.
        self.w13 = nn.Linear(args.dim, 2 * hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias=False)

    def forward(self, x: torch.Tensor):
        # Old unfused SwiGLU forward:
        # swish = F.silu(self.w1(x))
        # x_V = self.w3(x)
        # x = swish * x_V
        # return self.w2(x)

        x_W, x_V = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(x_W) * x_V)


class EncoderBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads

        assert args.attn_version in ATTN_VERSIONS, f"Unknown attn_version: {args.attn_version}"
        self.attention = ATTN_VERSIONS[args.attn_version](args)     # ATTN_VERSIONS[...] looks up the class; (args) instantiates an object of that class, with its own weights and KV cache.
        self.feed_forward = FeedForward(args)

        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        freqs_complex: torch.Tensor,
        seq_steps: list[SequenceStep],
        decode_ctx=None,
    ):
        h = x + self.attention.forward(
            self.attention_norm(x), freqs_complex, seq_steps, decode_ctx=decode_ctx
        )
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        assert args.vocab_size != -1, "Vocab size must be set"

        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim)

        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            self.layers.append(EncoderBlock(args))

        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, self.vocab_size, bias=False)

        self.freqs_complex = precompute_theta_pos_frequencies(
            self.args.dim // self.args.n_heads,
            self.args.max_seq_len * 2,
            device=self.args.device,
            args=self.args,
        )

    def _build_decode_ctx(self, seq_steps: list[SequenceStep], device: torch.device):
        # Scheduler places all q_len == 1 decode steps contiguously at the front.
        n_decodes = 0
        while n_decodes < len(seq_steps) and seq_steps[n_decodes].q_len == 1:
            n_decodes += 1

        if n_decodes == 0:
            return (0, None, None, 0, None, seq_steps)

        decode_steps = seq_steps[:n_decodes]
        prefill_steps = seq_steps[n_decodes:]
        decode_slots = torch.tensor(
            [s.slot_idx for s in decode_steps], dtype=torch.long, device=device
        )
        decode_pos = torch.tensor(
            [s.start_pos for s in decode_steps], dtype=torch.long, device=device
        )
        max_kv_len = max(s.start_pos for s in decode_steps) + 1
        # During decode (q_len = 1), each token attends up to index `start_pos` (prior KV cache + current token).
        # We add +1 to max(start_pos) because torch.arange(max_kv_len) excludes the upper bound.
        #
        # Example (n_decodes = 5):
        #   decode_pos = [2, 4, 1, 5, 3]  -> shape (5,)
        #   max_kv_len = max([2, 4, 1, 5, 3]) + 1 = 6
        #   torch.arange(6)               = [0, 1, 2, 3, 4, 5]
        #   decode_pos.unsqueeze(1)       = [[2], [4], [1], [5], [3]]  -> shape (5, 1)
        #   torch.arange(max_kv_len, device=device) <= decode_pos.unsqueeze(1) 
        #   [0, 1, 2, 3, 4, 5] <= [2]
        #                         [4]
        #                         [1]
        #                         [5]
        #                         [3]
        #   Broadcasting result:
        #   [0, 1, 2, 3, 4, 5] <= [2 2 2 2 2 2]
        #   [0, 1, 2, 3, 4, 5] <= [4 4 4 4 4 4]
        #   [0, 1, 2, 3, 4, 5] <= [1 1 1 1 1 1]
        #   [0, 1, 2, 3, 4, 5] <= [5 5 5 5 5 5]
        #   [0, 1, 2, 3, 4, 5] <= [3 3 3 3 3 3]
        #   decode_mask (before .view)    = [[T, T, T, F, F, F],   # seq 0 attends to 0..2
        #                                    [T, T, T, T, T, F],   # seq 1 attends to 0..4
        #                                    [T, T, F, F, F, F],   # seq 2 attends to 0..1
        #                                    [T, T, T, T, T, T],   # seq 3 attends to 0..5
        #                                    [T, T, T, T, F, F]]   # seq 4 attends to 0..3
        #   .view(5, 1, 1, 6) broadcasts across (batch=5, heads, q_len=1, kv_len=6).
        decode_mask = (
            torch.arange(max_kv_len, device=device) <= decode_pos.unsqueeze(1)
        ).view(n_decodes, 1, 1, max_kv_len)
        return (n_decodes, decode_slots, decode_pos, max_kv_len, decode_mask, prefill_steps)

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,            # (total_tokens,)
        seq_steps: list[SequenceStep],
        logit_indices: Optional[torch.Tensor] = None,
    ):
        batch_size, _ = tokens.shape    # (1, total_tokens)
        assert batch_size == 1, "Packed forward expects shape (1, total_tokens)"

        h = self.tok_embeddings(tokens)     # (1, total_tokens, dim)
        freqs_complex = self.freqs_complex[positions]   # (total_tokens, n_heads_q, head_dim / 2)
        decode_ctx = (
            self._build_decode_ctx(seq_steps, tokens.device)
            if self.args.attn_version == "v3"
            else None
        )

        for layer in self.layers:
            h = layer(h, freqs_complex, seq_steps, decode_ctx=decode_ctx)   # h: (1, total_tokens, dim)

        h = self.norm(h)   # (1, total_tokens, dim)
        if logit_indices is not None:
            h = h[:, logit_indices, :]  # (1, num_sampling_reqs, dim)
        return self.output(h)           # (1, total_tokens, vocab_size) or (1, num_sampling_reqs, vocab_size)
