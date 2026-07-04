# Local TTS — Chatterbox Multilingual v3 on ONNX Runtime

Local, on-device text-to-speech using [Resemble AI's Chatterbox Multilingual](https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX)
(0.5B Llama backbone + S3Gen vocoder, 23 languages incl. **English** and **Hindi**),
run entirely through **ONNX Runtime** — no PyTorch. Includes zero-shot voice cloning
and an English/Hindi latency benchmark.

## Pipeline

Four exported ONNX models run in sequence:

```
reference.wav ─► speech_encoder ─┐
text ─► tokenizer ─► embed_tokens ─► language_model (autoregressive, KV-cache) ─► speech tokens
                                                                                       │
                              speaker embedding + features ──► conditional_decoder ─► 24 kHz waveform
```

## Setup (this repo uses the local `.venv`)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The GPU path needs the **CUDA-12 build of ONNX Runtime** plus the cuDNN 9 / cuBLAS
runtime wheels (see note below). Models (~1.5 GB) download automatically on first run.

## Usage

```powershell
# English + Hindi benchmark on the GPU (CUDA)
.\.venv\Scripts\python.exe benchmark.py --provider cuda --lm-variant q4f16 --save-audio

# CPU baseline
.\.venv\Scripts\python.exe benchmark.py --provider cpu

# Clone your own voice (zero-shot; any mono clip, ~6-20 s of clean speech is ideal)
.\.venv\Scripts\python.exe benchmark.py --provider cuda --voice "C:\path\to\my_voice.wav"
```

Programmatic use:

```python
from tts_engine import ChatterboxONNX
import soundfile as sf

engine = ChatterboxONNX(provider="cuda", lm_variant="q4f16")
wav, metrics = engine.synthesize("Hello world!", language_id="en", voice_path="my_voice.wav")
sf.write("hello.wav", wav, 24000)
print(metrics.as_row())
```

## Metrics

* **TTFT** — time to first speech token (streaming-start latency)
* **generate / decode** — autoregressive LM time vs. vocoder time
* **RTF** — Real-Time Factor = `total_time / audio_duration`; **< 1.0 = faster than real time**

## Benchmark results — NVIDIA GTX 1650 (4 GB, Turing, no Tensor Cores)

ORT 1.22 · CUDA EP · `q4f16` language model · median of 2 runs · peak VRAM ~3.2 GB.

| Lang | Total | TTFT | Generate | Decode | tok/s | Audio | **RTF** |
|------|------:|-----:|---------:|-------:|------:|------:|--------:|
| EN   | 10.4 s | 0.97 s | 5.49 s | 4.88 s | 30.8 | 6.72 s | **1.54** |
| HI   | 14.1 s | 1.13 s | 8.17 s | 5.93 s | 27.2 | 8.84 s | **1.60** |

**Conclusion: it runs on the GPU but is not real-time on this card (RTF ~1.5–1.6).**
Both the autoregressive LM (~28–31 tok/s) and the Conv-heavy S3Gen decoder (~5 s) are
bottlenecks on a 4 GB, Tensor-Core-less Turing GPU. Real-time (RTF < 1) needs an
RTX-class GPU with Tensor Cores.

## Why not TensorRT?

The engine has a `--provider trt` option (TensorRT → CUDA → CPU fallback), but on this
hardware TensorRT is not viable:

1. **No TensorRT install / no Tensor Cores.** The GTX 16-series lacks Tensor Cores, so
   TRT's FP16/INT8 speedups don't apply, and building a TRT engine for a 0.5B
   autoregressive model with dynamic KV-cache shapes typically OOMs on 4 GB.
2. **Quantized ops are incompatible.** The `q4/q4f16` variants use `MatMulNBits` nodes
   the TensorRT EP cannot execute (they fall back to CUDA anyway).

NVIDIA's official TensorRT path for Chatterbox ships as a containerized **NIM** for
datacenter GPUs, not consumer cards.

## Environment gotcha (important)

The default PyPI `onnxruntime-gpu` (1.23+) is built for **CUDA 13**. This machine has
**CUDA 12.6**, so that build silently falls back to CPU (`cublasLt64_13.dll missing`).
Fix — pin the CUDA-12 build and supply the runtime via pip wheels:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.22.0
.\.venv\Scripts\python.exe -m pip install nvidia-cuda-runtime-cu12 "nvidia-cudnn-cu12>=9,<10" nvidia-cublas-cu12 nvidia-cufft-cu12
```

`tts_engine.py` registers the `nvidia/*/bin` folders on the DLL search path at import
so cuDNN 9's split sub-libraries load correctly.

## ONNX graph visualization

Export each ONNX model to a standalone, **scroll/zoom** HTML graph (Netron-style):

```powershell
.\.venv\Scripts\python.exe export_graphs.py     # writes ./graphs/*.html + index.html
```

Open `graphs/index.html`. Each page renders the operator graph client-side with viz.js
(Graphviz WASM) and pans/zooms via svg-pan-zoom — no system Graphviz binary needed
(needs internet on first load for the two CDN scripts). Graph sizes vary hugely:

| Model | Op nodes | Auto-render |
|-------|---------:|-------------|
| embed_tokens | 330 | yes |
| language_model_fp16 / q4f16 | ~1.9k / ~2.0k | yes |
| speech_encoder | 13.4k | on click (heavy) |
| conditional_decoder | 93.1k | on click (very heavy — may freeze the tab) |

Graphs above `MAX_AUTO_NODES` (6000) don't auto-render — the page shows the node count
and a "Render anyway" button, since an in-browser Graphviz layout of tens of thousands
of nodes can hang the browser. For the 93k-node decoder, prefer [Netron](https://netron.app)
if you need to explore it interactively.

## Files

| File | Purpose |
|------|---------|
| `tts_engine.py` | `ChatterboxONNX` engine: EP selection/fallback, per-session placement, DLL setup, full pipeline |
| `benchmark.py`  | EN/HI latency benchmark with warm-up + median stats |
| `export_graphs.py` | Export ONNX models to zoomable HTML operator graphs (`graphs/`) |
| `benchmark.md`  | Captured benchmark results + future options |
| `requirements.txt` | Pinned dependencies |
