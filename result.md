# Llama-3.2-1B Inference Benchmark Results

**Setup:** NVIDIA Tesla T4 (15 GB VRAM) · Llama-3.2-1B (FP16) · 50 ShareGPT Prompts (`4,436` prompt tokens) · `max_seq_len = 1024` · `max_num_seqs = 32` · `max_num_batched_tokens = 512` · `max_gen_len = 64`

---

## 1. Benchmark Comparison

| Engine | Total Time | Output Throughput | Total Throughput | TTFT (mean / p50 / p95) | TBT (mean / p50 / p95 / p99) | Peak Driver VRAM | Gap vs. vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom Engine (`SelfAttention_v1`)** | 27.38 s | 91.36 tok/s | 253.40 tok/s | 8316.4 / 4664.3 / 22164.6 ms | 253.24 / 255.93 / 356.27 / 406.33 ms | 3965.3 MB | 10.43× slower |
| **Custom Engine (`SelfAttention_v2`)** | 11.13 s | 221.54 tok/s | 620.07 tok/s | 1851.9 / 247.1 / 7911.7 ms | 110.04 / 113.12 / 156.62 / 171.85 ms | 3956.1 MB | 4.30× slower |
| **Custom Engine (`SelfAttention_v3`)** | 3.56 s | 707.74 tok/s | 1955.07 tok/s | 642.1 / **213.9** / 2361.6 ms | 31.30 / 32.05 / 56.46 / 67.32 ms | 3956.1 MB | **1.35× slower** |
| **vLLM** | **2.45 s** | **953.01 tok/s** | **2763.52 tok/s** | **485.4** / 247.5 / **1579.1** ms | **21.49** / **18.83** / **51.08** / **70.70** ms | 8.1 MB* | 1.00× (Baseline) |

*\*See (#4-memory-usage--vram-breakdown) for why vLLM reports `8.1 MB` in the driver process.*

### Progression Summary
* **`v1` → `v2` (2.42× speedup):** Replacing manual attention + `repeat_kv` + unfused `wq/wk/wv` with fused `wqkv`, `BNSD` KV cache, and `F.scaled_dot_product_attention(..., enable_gqa=True)`.
* **`v2` → `v3` (3.19× speedup, 7.75× over `v1`):** Vectorizing all active decode tokens (`q_len == 1`) into a single batched SDPA call per layer—cutting TBT from `110.0 ms` → `31.3 ms` and dropping queued `p95` TTFT from `7.91 s` → `2.36 s`.

---

## 2. Key Metric Definitions

### Serving Metrics
* **TTFT (Time-To-First-Token):** Time from request submission to the first generated token. Reflects prefill speed plus any time spent waiting in the queue (`_waiting`).
* **TBT / ITL (Time-Between-Tokens / Inter-Token Latency):** Time between consecutive generated tokens for a request. Reflects decode step speed and streaming smoothness.
* **Output Throughput (`tok/s`):** Total generated tokens divided by total wall-clock time.
* **Total Throughput (`tok/s`):** Combined `(prompt + generated)` tokens divided by total wall-clock time.

### Statistical Aggregations
* **`mean` (Average):** Sum of all measurements divided by count. Useful overall, **but sensitive to outliers** (a few queued requests pull `mean` TTFT up even when most requests start fast).
* **`p50` (Median / 50th Percentile):** Half of all measurements are faster, half are slower. 
* **`p95` (95th Percentile):** 95% of measurements are faster; the slowest 5% exceed this value.
* **`p99` (99th Percentile):** 99% of measurements are faster; only the worst 1% exceed this value. Catches **worst-case latency spikes/jitter** (e.g., a decode step delayed by a large prefill chunk).

---


## 3. Memory Usage & VRAM Breakdown

### Why vLLM Shows `Peak Driver VRAM: 8.1 MB`
* **vLLM V1 runs its GPU engine (`EngineCore`) in a separate subprocess.**
* `torch.cuda.max_memory_allocated()` only tracks PyTorch allocations inside the **main driver process**, so it only sees `8.1 MB`.
* In practice, with `gpu_memory_utilization = 0.75` on a 15.3 GB T4, vLLM reserves **~11,500 MB** of GPU VRAM (`~2.47 GB` weights + `~9 GB` paged KV pool)—more than the `3.96 GB` used by the custom engine.

### Where Every MB of the Custom Engine's `3956.1 MB` Comes From
1. **Model Weights (FP16): `~2,360 MB` (`~2.36 GB`)**
   * Llama-3.2-1B has ~1.23B parameters (with tied embeddings / LM head), taking ~2.36–2.47 GB in FP16.
2. **Static KV Cache (`max_seq_len = 1024`, `max_num_seqs = 32`): `1,024 MB` (`1.00 GB`)**
   * $\text{KV/token} = 2\text{ (K+V)} \times 16\text{ layers} \times 8\text{ kv\_heads} \times 64\text{ head\_dim} \times 2\text{ B} = 32\text{ KB/token}$
   * $32\text{ KB/token} \times 1024 \times 32 = 1,048,576\text{ KB} = \mathbf{1,024\text{ MB}}$
3. **Activations, Gathers & Buffers: `~570 MB`**
   * In `SelfAttention_v3`, indexing `self.cache_k[decode_slots, :, :max_kv_len, :]` allocates a temporary contiguous `(B_d, 8, max_kv_len, 64)` tensor during each layer, alongside prefill activations (512-token MLP intermediates), FP32 `softmax` in `_sample_batch` (`32 × 128,256 × 4 B = 16 MB`), `causal_mask` (`16 MB`), and PyTorch's caching allocator block overhead.

$$\mathbf{2,360\text{ MB (weights)}} + \mathbf{1,024\text{ MB (KV cache)}} + \mathbf{\sim 570\text{ MB (activations/copies/allocator)}} \approx \mathbf{3,956\text{ MB}}$$
