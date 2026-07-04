# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Local, on-device TTS using Resemble AI's **Chatterbox Multilingual v3** ONNX export
(`onnx-community/chatterbox-multilingual-ONNX`), run through **ONNX Runtime — no PyTorch**.
Supports zero-shot voice cloning; targets English + Hindi with a latency benchmark.

## Commands

Always use the local venv Python: `.\.venv\Scripts\python.exe`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # setup
.\.venv\Scripts\python.exe benchmark.py --provider cuda --save-audio   # GPU EN/HI benchmark
.\.venv\Scripts\python.exe benchmark.py --provider cpu                 # CPU baseline
.\.venv\Scripts\python.exe benchmark.py --voice path\to\ref.wav        # clone a voice
```

Key flags: `--provider {trt,cuda,cpu}`, `--lm-variant {fp32,fp16,q4,q4f16}`,
`--languages en hi`, `--runs N`, `--max-new-tokens N`.

## Architecture

`tts_engine.py` — `ChatterboxONNX` runs a 4-stage ONNX pipeline as separate
`InferenceSession`s: `speech_encoder` (reference audio → speaker embedding/features),
`embed_tokens`, `language_model` (0.5B Llama, autoregressive greedy loop with an
explicit KV-cache passed as `past_key_values.{layer}.{key,value}` inputs), and
`conditional_decoder` (speech tokens → 24 kHz waveform). The generation loop, sampling,
and KV-cache plumbing live in `synthesize()`. Float dtypes are auto-detected from the LM
session so fp32/fp16/q4f16 variants all work.

`benchmark.py` — driver: warm-up (absorbs cuDNN autotune) then median-over-runs metrics
(TTFT, generate, decode, total, tok/s, RTF).

## GPU environment (non-obvious, load-bearing)

- Machine is a **GTX 1650, 4 GB, CUDA 12.6**. Use `onnxruntime-gpu==1.22.0` (CUDA-12
  build) — the current PyPI default is CUDA-13 and silently falls back to CPU here.
- CUDA/cuDNN come from `nvidia-*-cu12` pip wheels. `tts_engine.py` registers each
  `nvidia/*/bin` dir via `os.add_dll_directory` + PATH at import so cuDNN 9's split
  sub-DLLs (e.g. `cudnn_engines_tensor_ir64_9.dll`) resolve. Without this, Conv nodes
  fail with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`.
- **Measured RTF ~1.5–1.6 on this GPU — not real-time.** No Tensor Cores; TensorRT EP is
  not viable (won't build on 4 GB; `MatMulNBits` in q4 variants is unsupported by TRT).

## Notes

- `models/`, `out/`, `benchmark_results.json` are git-ignored (large / generated).
- Devanagari output requires UTF-8 stdout (handled at the top of `benchmark.py`); the
  Windows console is cp1252 by default.
