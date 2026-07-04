"""
Real-time TTS latency benchmark for Chatterbox Multilingual v3 (ONNX Runtime).

Generates speech for English and Hindi sample text and reports latency metrics:
  * prep_ms       -- voice conditioning (tokenize + speech encoder)
  * ttft_ms       -- time to first speech token (streaming-start latency)
  * generate_ms   -- full autoregressive token generation
  * decode_ms     -- tokens -> waveform (vocoder)
  * total_ms      -- end-to-end latency
  * tokens_per_sec-- autoregressive throughput
  * rtf           -- Real-Time Factor = total_time / audio_duration
                     (< 1.0 means faster than real time)

Usage:
    python benchmark.py                         # default: CUDA provider, q4f16 LM
    python benchmark.py --provider trt          # try TensorRT -> CUDA -> CPU
    python benchmark.py --provider cpu          # CPU-only baseline
    python benchmark.py --lm-variant fp16       # heavier, higher quality
    python benchmark.py --runs 3 --save-audio
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

# Windows consoles default to cp1252 and cannot print Devanagari (Hindi) text.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import soundfile as sf

from tts_engine import ChatterboxONNX, S3GEN_SR

SAMPLES = {
    "en": "The quick brown fox jumps over the lazy dog. "
          "This is a real time text to speech latency test on a local GPU.",
    "hi": "नमस्ते, यह चैटरबॉक्स बहुभाषी मॉडल का हिंदी में वास्तविक समय भाषण परीक्षण है। "
          "यह मॉडल स्थानीय जीपीयू पर चल रहा है।",
}


def gpu_info() -> str:
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["trt", "cuda", "cpu"], default="cuda")
    ap.add_argument("--placement", default=None,
                    choices=["all-gpu", "all-cpu", "lm-gpu", "vocoder-gpu"],
                    help="Per-session execution-provider split (overrides --provider "
                         "per session). E.g. 'lm-gpu' puts the language model on GPU and "
                         "the Conv-heavy encoder/decoder on CPU.")
    ap.add_argument("--lm-variant", choices=["fp32", "fp16", "q4", "q4f16"], default="q4f16")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--runs", type=int, default=2, help="timed runs per language")
    ap.add_argument("--languages", nargs="+", default=["en", "hi"])
    ap.add_argument("--save-audio", action="store_true")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (CPU)")
    ap.add_argument("--voice", default=None,
                    help="Path to a reference WAV to clone (zero-shot). "
                         "Any mono clip works; ~6-20s of clean speech is ideal. "
                         "Defaults to the model's bundled default_voice.wav.")
    args = ap.parse_args()

    if args.voice and not Path(args.voice).is_file():
        ap.error(f"--voice file not found: {args.voice}")

    import onnxruntime as ort
    print("=" * 72)
    print("Chatterbox Multilingual v3  |  ONNX Runtime TTS latency benchmark")
    print("=" * 72)
    print(f"Host           : {platform.node()}  ({platform.system()} {platform.release()})")
    print(f"GPU            : {gpu_info()}")
    print(f"ORT version    : {ort.__version__}")
    print(f"ORT providers  : {ort.get_available_providers()}")
    print(f"Requested EP   : {args.provider}   |  LM variant: {args.lm_variant}")
    print(f"Reference voice: {args.voice or 'default_voice.wav (bundled)'}")
    print("-" * 72)

    print(f"Placement      : {args.placement or f'(uniform: {args.provider})'}")
    t0 = time.perf_counter()
    engine = ChatterboxONNX(
        provider=args.provider, lm_variant=args.lm_variant,
        intra_op_threads=args.threads, placement=args.placement,
    )
    load_s = time.perf_counter() - t0
    print(f"Model load     : {load_s:.1f}s")
    used = engine.providers_in_use()
    for name, provs in used.items():
        print(f"  {name:20s}: {provs[0]}")
    print("-" * 72)

    out_dir = Path(args.out_dir)
    if args.save_audio:
        out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for lang in args.languages:
        text = SAMPLES.get(lang)
        if text is None:
            print(f"[skip] no sample text for '{lang}'")
            continue
        print(f"\n### {lang.upper()}  \"{text[:60]}...\"")

        # Warm-up (excluded from stats): first run pays lazy-init / cuDNN autotune.
        print("  warm-up ...", end="", flush=True)
        wav, _ = engine.synthesize(text, lang, voice_path=args.voice,
                                   max_new_tokens=args.max_new_tokens)
        print(" done")

        runs = []
        for r in range(args.runs):
            wav, mt = engine.synthesize(text, lang, voice_path=args.voice,
                                        max_new_tokens=args.max_new_tokens)
            runs.append(mt)
            print(f"  run {r+1}: total={mt.total_ms:7.0f}ms  ttft={mt.ttft_ms:6.0f}ms  "
                  f"tok/s={mt.tokens_per_sec:5.1f}  audio={mt.audio_seconds:4.1f}s  "
                  f"RTF={mt.rtf:.2f}")

        if args.save_audio:
            path = out_dir / f"chatterbox_{lang}.wav"
            sf.write(path, wav, S3GEN_SR)
            print(f"  saved: {path}")

        # aggregate (median across runs)
        def med(attr):
            return float(np.median([getattr(x, attr) for x in runs]))
        agg = {
            "language": lang,
            "runs": args.runs,
            "prep_ms": round(med("prep_ms"), 1),
            "ttft_ms": round(med("ttft_ms"), 1),
            "generate_ms": round(med("generate_ms"), 1),
            "decode_ms": round(med("decode_ms"), 1),
            "total_ms": round(med("total_ms"), 1),
            "tokens_per_sec": round(med("tokens_per_sec"), 1),
            "audio_seconds": round(med("audio_seconds"), 3),
            "rtf": round(med("rtf"), 3),
        }
        all_rows.append(agg)

    # summary table
    print("\n" + "=" * 72)
    print("SUMMARY (median over timed runs)")
    print("=" * 72)
    hdr = ["lang", "total_ms", "ttft_ms", "gen_ms", "dec_ms", "tok/s", "audio_s", "RTF"]
    print("  ".join(f"{h:>9s}" for h in hdr))
    for r in all_rows:
        print("  ".join(f"{v:>9}" for v in [
            r["language"], r["total_ms"], r["ttft_ms"], r["generate_ms"],
            r["decode_ms"], r["tokens_per_sec"], r["audio_seconds"], r["rtf"],
        ]))
    print("\nRTF < 1.0  => faster than real time (real-time capable).")

    result = {
        "provider_requested": args.provider,
        "placement": args.placement or f"uniform:{args.provider}",
        "lm_variant": args.lm_variant,
        "ort_version": ort.__version__,
        "providers_in_use": used,
        "gpu": gpu_info(),
        "model_load_seconds": round(load_s, 2),
        "results": all_rows,
    }
    Path("benchmark_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nWrote benchmark_results.json")


if __name__ == "__main__":
    main()
