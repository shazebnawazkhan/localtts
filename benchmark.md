# Benchmark Results — Chatterbox Multilingual v3 on ONNX Runtime

Local TTS latency benchmarking of `onnx-community/chatterbox-multilingual-ONNX`
(0.5B Llama backbone + S3Gen vocoder) via ONNX Runtime. English + Hindi.

## Test machine

| Component | Detail |
|-----------|--------|
| GPU | NVIDIA GeForce **GTX 1650**, **4 GB** VRAM, Turing TU117, **no Tensor Cores** |
| Driver / CUDA | Driver CUDA 13.3 capable; **CUDA Toolkit 12.6** installed |
| CPU | Intel Core **i7-9750H** @ 2.6 GHz, 12 logical cores |
| RAM | 19.8 GB |
| OS / Python | Windows 11, Python 3.12.10 (`.venv`) |
| ONNX Runtime | `onnxruntime-gpu` **1.22.0** (CUDA-12 build) + cuDNN 9 / cuBLAS pip wheels |

## Metrics

- **TTFT** — time to first speech token (streaming-start latency).
- **generate** — full autoregressive language-model loop.
- **decode** — S3Gen conditional decoder (speech tokens → 24 kHz waveform).
- **total** — end-to-end (prep + generate + decode).
- **tok/s** — autoregressive throughput.
- **RTF** — Real-Time Factor = `total_time / audio_duration`. **< 1.0 = faster than real time.**

---

## Result 1 — CUDA EP, `q4f16` language model  ✅ (completed)

ONNX Runtime 1.22.0 · CUDAExecutionProvider (all 4 sessions) · median of 2 runs ·
peak VRAM ~3.2 / 4 GB · model load ~98 s (cached weights).

| Lang | Total | TTFT | Generate | Decode | tok/s | Audio | **RTF** |
|------|------:|-----:|---------:|-------:|------:|------:|--------:|
| EN   | 10.37 s | 0.97 s | 5.49 s | 4.88 s | 30.8 | 6.72 s | **1.54** |
| HI   | 14.11 s | 1.13 s | 8.17 s | 5.93 s | 27.2 | 8.84 s | **1.60** |

**Observations**
- Runs fully on GPU but **not real-time** (RTF ~1.5–1.6).
- Bottlenecks split roughly evenly: autoregressive LM (~28–31 tok/s) and the
  Conv-heavy S3Gen decoder (~5 s per clip).
- `q4f16` (`MatMulNBits`) forced ~157 memcpy nodes on CUDA — measurable overhead.
- Output audio: `out/chatterbox_en.wav`, `out/chatterbox_hi.wav`.

---

## Result 2 — CUDA EP, `fp16` language model  ✅ (completed — regression)

Hypothesis: `fp16` avoids the `MatMulNBits`/memcpy overhead of `q4f16`, so it might be
faster. **Result: the opposite — ~9× slower.** ONNX Runtime 1.22.0 · median of 2 runs ·
peak VRAM **3871 / 4096 MiB (card essentially full)**.

| Lang | Total | TTFT | Generate | Decode | tok/s | Audio | **RTF** |
|------|------:|-----:|---------:|-------:|------:|------:|--------:|
| EN   | 105.2 s | 2.22 s | 18.1 s | **87.1 s** | 10.1 | 7.24 s | **14.54** |
| HI   |  98.6 s | 2.39 s | 26.5 s | **72.1 s** |  8.3 | 8.80 s | **11.21** |

**Why it collapsed (VRAM exhaustion):**
- The 1 GB fp16 LM + Conv-heavy encoder/decoder pushed VRAM to ~3.9 / 4 GB.
- With no headroom, the S3Gen decoder's cuDNN Conv kernels can't get workspace and fall
  back to ultra-slow algorithms → **decode time exploded from ~5 s to ~72–87 s**.
- LM throughput also dropped (10 vs 31 tok/s) under memory pressure.

**Takeaway: on a 4 GB GPU, `q4f16` is the right choice precisely because it leaves VRAM
headroom for the vocoder. Bigger precision is worse here, not better.**

---

## Result 3 — Split placement `lm-gpu` (LM+embed on GPU, encoder+decoder on CPU)  ✅ (completed — regression)

Hypothesis (from Result 2): free VRAM by moving the Conv-heavy encoder/decoder to the
12-thread CPU. `q4f16` LM · median of 2 clean runs (no concurrent load).

Placement in use: `speech_encoder=CPU, embed_tokens=CUDA, language_model=CUDA, conditional_decoder=CPU`.

| Lang | Total | TTFT | Generate | **Decode (CPU)** | tok/s | Audio | **RTF** |
|------|------:|-----:|---------:|-----------------:|------:|------:|--------:|
| EN   | 58.2 s | 2.35 s | 7.44 s | **50.7 s** | 22.7 | 6.72 s | **8.66** |
| HI   | 86.2 s | 3.06 s | 12.8 s | **73.3 s** | 17.3 | 8.80 s | **9.75** |

**Why it collapsed:** the S3Gen vocoder (`conditional_decoder`) runs **50–73 s on CPU vs
~5 s on GPU** — ~10–15× slower. It is the single most GPU-hungry component. Splitting
only helps when all-GPU is VRAM-*starved* (the `fp16` case); with `q4f16` everything
fits in 3.2 GB, so keeping all four sessions on the GPU is optimal.

> A first run of this test was contaminated by concurrent CPU load (graph export + pip
> install running during timing) and showed even wilder numbers (RTF 9–16). The table
> above is the clean re-run.

---

---

## Result 4 — All-CPU, multicore (i7-9750H, 12 logical cores)  ✅ (completed)

`--provider cpu`, ORT auto intra-op threading (parallel across cores). `q4f16` LM ·
1 timed run (CPU is slow) · all four sessions on `CPUExecutionProvider`.

| Lang | Total | TTFT | Generate | Decode | tok/s | Audio | **RTF** |
|------|------:|-----:|---------:|-------:|------:|------:|--------:|
| EN   | 99.9 s | 9.92 s | 30.5 s | 69.5 s | 5.5 | 6.72 s | **14.87** |
| HI   | 95.9 s | 8.14 s | 28.6 s | 67.3 s | 7.7 | 8.80 s | **10.89** |

**GPU vs CPU (how much the GTX 1650 buys, EN):**

| Stage | CPU | GPU (q4f16 all) | GPU speed-up |
|-------|----:|----------------:|-------------:|
| Generate (LM) | 30.5 s | 5.5 s | ~5.5× |
| Decode (vocoder) | 69.5 s | 4.9 s | **~14×** |
| TTFT | 9.9 s | 1.0 s | ~10× |
| **Total (RTF)** | **14.87** | **1.54** | **~9.7×** |

Even a modest 4 GB GPU is decisively worth it — ~7–10× faster end-to-end. The vocoder
benefits most (~14×). All-CPU is roughly tied with the failed `fp16` all-GPU config and
worse than the `lm-gpu` split (which at least kept the LM on GPU).

---

## Master comparison (median RTF)

| Config | LM | Placement | Peak VRAM | EN RTF | HI RTF | Verdict |
|--------|----|-----------|----------:|-------:|-------:|---------|
| **Result 1** | `q4f16` | all-GPU | 3.2 GB | **1.54** | **1.60** | ✅ **best on this GPU** |
| Result 2 | `fp16` | all-GPU | 3.9 GB | 14.54 | 11.21 | ❌ VRAM-starved vocoder |
| Result 3 | `q4f16` | lm-gpu (vocoder→CPU) | ~1 GB | 8.66 | 9.75 | ❌ CPU vocoder 10–15× slower |
| Result 4 | `q4f16` | all-CPU (12 threads) | 0 | 14.87 | 10.89 | ❌ ~9.7× slower than GPU |

**Winner: `q4f16`, all sessions on CUDA (RTF ~1.5–1.6).** Key insight: the vocoder must
stay on the GPU, and the low-VRAM quantized LM is what leaves room for it to run fast.
The GPU is ~7–10× faster than the 12-thread CPU end-to-end.

---

## Environment findings (non-obvious, load-bearing)

1. **Wrong-CUDA ORT silently falls back to CPU.** The default PyPI `onnxruntime-gpu`
   (1.23+) is built for **CUDA 13**; this box has CUDA 12.6, so it fails to load
   `cublasLt64_13.dll` and drops to CPU. Fix: `onnxruntime-gpu==1.22.0` (CUDA-12) +
   `nvidia-*-cu12` runtime wheels.
2. **cuDNN 9 split sub-libraries.** cuDNN 9 ships many DLLs; loading only
   `cudnn64_9.dll` isn't enough — Conv nodes fail with
   `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. Fix: register every `nvidia/*/bin` dir
   via `os.add_dll_directory` + PATH before creating sessions (done in `tts_engine.py`).
3. **First CUDA call is slow (~12 s).** One-time cuDNN Conv autotune/JIT; absorbed by
   the benchmark warm-up run.
4. **Devanagari console output.** Windows console is cp1252; Hindi text needs UTF-8
   stdout (set at top of `benchmark.py`).

## Why TensorRT is not used here

- GTX 16-series has **no Tensor Cores** → no FP16/INT8 TRT speedup.
- Building a TRT engine for a 0.5B autoregressive model with dynamic KV-cache shapes
  typically **OOMs on 4 GB**.
- `q4/q4f16` variants use `MatMulNBits`, which the **TensorRT EP cannot execute**.
- NVIDIA's official TensorRT-Chatterbox path is a datacenter **NIM** container.

---

## Future options

| # | Option | Expected effect | Effort | Status |
|---|--------|-----------------|--------|--------|
| 1 | **CPU baseline** (`--provider cpu`, 12 threads) | Quantify GPU value | Low | ✅ done — GPU ~9.7× faster (RTF 14.87 vs 1.54) |
| 2 | **`fp16` LM on CUDA** | Hypothesised lower RTF | Low | ❌ done — 9× worse (VRAM-starved) |
| 3 | **Split placement (`lm-gpu`)** | Free VRAM by moving encoder/decoder to CPU | Medium | ❌ done — 5–6× worse (CPU vocoder) |
| 4 | **Streaming / chunked decode** | Emit audio as tokens generate → hide latency behind TTFT (~2 s) even if RTF > 1 | Medium | pending — most promising |
| 5 | **Shorter `--max-new-tokens` / sentence batching** | Lower per-request latency for short utterances | Low | pending |
| 6 | **RTX-class GPU (Tensor Cores)** | Only realistic route to RTF < 1 (real-time) | Hardware | — |
| 7 | **TensorRT via NVIDIA NIM** | Production real-time, but needs datacenter GPU + container | High | — |

> After Results 2 & 3, placement/precision tuning is exhausted: **`q4f16` all-GPU is the
> optimum on this 4 GB card.** The vocoder must stay on GPU and needs VRAM headroom, which
> the quantized LM provides. The only remaining software lever is **streaming (option 4)** —
> it won't lower RTF but can hide latency behind the ~2 s TTFT. Real-time (RTF < 1) needs
> different hardware (option 6).

## How to reproduce

```powershell
.\.venv\Scripts\python.exe benchmark.py --provider cuda --lm-variant q4f16 --save-audio
.\.venv\Scripts\python.exe benchmark.py --provider cuda --lm-variant fp16  --save-audio
.\.venv\Scripts\python.exe benchmark.py --provider cpu                     --save-audio
```
