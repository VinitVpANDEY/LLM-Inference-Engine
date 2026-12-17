# LLM Inference Engine (Llama-3.2-1B)

A continuous-batching LLM serving engine built from scratch in PyTorch for **Llama-3.2-1B**, featuring **vLLM-style decode-first chunked prefill**, **vectorized batched decode attention**, **fused linear projections**, and **UTF-8-safe token streaming**.

Benchmarked on **50 ShareGPT prompts** on an **NVIDIA Tesla T4 (15 GB)**, the optimized engine (`SelfAttention_v3`) achieves **707.74 tok/s** output throughput (**7.75×** faster than the naive baseline) and comes within **1.35×** of production **vLLM**—with lower median Time-To-First-Token (**213.9 ms** vs. **247.5 ms**).

---

## Key Features & Optimizations

* **vLLM-Style Chunked Prefill Scheduler ([`inference.py`](inference.py)):**
  * Prioritizes active decode requests (1 token each), then fills the remaining `max_num_batched_tokens` budget with prefill chunks, gating new admissions by `max_num_seqs`.
  * Prevents long prompts from stalling active decode users while keeping GPU Tensor Cores utilized.
* **Progressive Attention Implementations ([`model.py`](model.py)):**
  * **`SelfAttention_v1` (Baseline):** Unfused `wq`/`wk`/`wv`, `BSND` KV cache, `repeat_kv`, and manual causal attention.
  * **`SelfAttention_v2`:** Fused `wqkv` projection, `BNSD` KV cache layout, and per decode sequence/request SDPA (`F.scaled_dot_product_attention(..., enable_gqa=True)`).
  * **`SelfAttention_v3` (Default):** Vectorizes all decode (`q_len == 1`) tokens into one batched SDPA call per layer (with a single vectorized KV write and gather).

---

## Benchmark Results (Tesla T4 · 50 ShareGPT Prompts)

Setup: `max_seq_len = 1024` · `max_num_seqs = 32` · `max_num_batched_tokens = 512` · `max_gen_len = 64` · `FP16`

| Engine | Total Time | Output Throughput | TTFT (mean / p50 / p95) | TBT (mean / p50 / p95) | Gap vs. vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SelfAttention_v1`** | 27.38 s | 91.36 tok/s | 8316.4 / 4664.3 / 22164.6 ms | 253.24 / 255.93 / 356.27 ms | 10.43× slower |
| **`SelfAttention_v2`** | 11.13 s | 221.54 tok/s | 1851.9 / 247.1 / 7911.7 ms | 110.04 / 113.12 / 156.62 ms | 4.30× slower |
| **`SelfAttention_v3`** | **3.56 s** | **707.74 tok/s** | 642.1 / **213.9** / 2361.6 ms | **31.30 / 32.05 / 56.46 ms** | **1.35× slower** |
| **vLLM** | 2.45 s | 953.01 tok/s | 485.4 / 247.5 / 1579.1 ms | 21.49 / 18.83 / 51.08 ms | 1.00× (Baseline) |

See [`result.md`](result.md) for full metric definitions and VRAM breakdown.

---

## Repository Structure

```text
├── inference.py   # Continuous-batching InferenceEngine, chunked prefill scheduler, and streaming
├── model.py       # Transformer, RMSNorm, SwiGLU FeedForward, and SelfAttention v1/v2/v3
├── rope.py        # Llama 3.2 frequency-scaled Rotary Position Embeddings (RoPE)
├── tokenizer.py   # Tiktoken BPE tokenizer with Llama 3.2 special/stop tokens
├── benchmark.py   # ShareGPT benchmark comparing SelfAttention v1/v2/v3 against vLLM
└── result.md      # Full benchmark report, metric definitions, and VRAM analysis
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install torch tiktoken
# Optional (for running benchmark.py against vLLM & ShareGPT):
pip install vllm datasets
```

### 2. Run Streaming Inference
Update `checkpoints_dir` and `tokenizer_path` in [`inference.py`](inference.py) to point to your Meta `Llama-3.2-1B/original` weights, then run:
```bash
python inference.py
```

### 3. Run Benchmarks (`v1` vs. `v2` vs. `v3` vs. `vLLM`)
```bash
python benchmark.py \
    --checkpoints-dir /path/to/Llama-3.2-1B/original \
    --tokenizer-path /path/to/Llama-3.2-1B/original/tokenizer.model \
    --hf-model meta-llama/Llama-3.2-1B \
    --mode all \
    --num-prompts 50 \
    --max-seq-len 1024 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 512
```
