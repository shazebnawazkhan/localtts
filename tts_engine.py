"""
Chatterbox Multilingual v3 -- ONNX Runtime TTS engine.

Runs the exported 4-stage Chatterbox pipeline
(speech_encoder -> embed_tokens -> 0.5B Llama language_model -> conditional_decoder)
entirely on ONNX Runtime -- no PyTorch.

Execution-provider strategy (honours a "use TensorRT" request while staying
runnable on a 4 GB GTX 1650):

    --provider trt   ->  [TensorRT, CUDA, CPU]   (TRT best-effort, falls back)
    --provider cuda  ->  [CUDA, CPU]             (recommended on this GPU)
    --provider cpu   ->  [CPU]

Notes for small-VRAM GPUs (GTX 1650, 4 GB):
  * Use a quantized language model (`q4f16` ~305 MB or `fp16` ~1 GB); FP32 (2 GB)
    plus the decoder/encoder will not fit alongside the KV-cache + CUDA context.
  * The q4/q4f16 variants use MatMulNBits ops that the TensorRT EP cannot handle;
    those nodes fall back to CUDA automatically. This is expected.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

def _register_nvidia_dll_dirs() -> list[str]:
    """Put the nvidia-*-cu12 wheel `bin` folders on the Windows DLL search path.

    cuDNN 9 is split across many DLLs (cudnn_engines_tensor_ir64_9.dll, ...).
    ort.preload_dlls() loads only the top-level cudnn64_9.dll; when cuDNN then
    lazily loads a sub-engine the OS loader must be able to find it, which needs
    the containing directory registered via os.add_dll_directory + PATH.
    """
    import importlib.util
    import os

    added = []
    spec = importlib.util.find_spec("nvidia")
    if not spec or not spec.submodule_search_locations:
        return added
    nvidia_root = Path(list(spec.submodule_search_locations)[0])
    for bin_dir in sorted(nvidia_root.glob("*/bin")):
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            added.append(str(bin_dir))
    return added


# Load CUDA/cuDNN/cuBLAS DLLs shipped as nvidia-*-cu12 pip wheels so the CUDA
# and TensorRT execution providers can initialize without a system-wide CUDA
# install on PATH. Order matters: register the sub-DLL directories first, then
# let ORT preload the primary libraries. Safe no-op on CPU-only / older ORT.
_NVIDIA_DLL_DIRS = _register_nvidia_dll_dirs()
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as _e:  # pragma: no cover
        print(f"[warn] ort.preload_dlls() failed: {_e}")

MODEL_ID = "onnx-community/chatterbox-multilingual-ONNX"
S3GEN_SR = 24_000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562

# Llama backbone config (from the exported model card)
NUM_HIDDEN_LAYERS = 30
NUM_KV_HEADS = 16
HEAD_DIM = 64

SUPPORTED_LANGUAGES = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}

# Language model precision variants available in the onnx/ folder.
LM_VARIANTS = {
    "fp32": "language_model.onnx",
    "fp16": "language_model_fp16.onnx",
    "q4": "language_model_q4.onnx",
    "q4f16": "language_model_q4f16.onnx",
}

_ONNX_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def _np_dtype(onnx_type: str) -> np.dtype:
    return _ONNX_TO_NP.get(onnx_type, np.float32)


def build_providers(provider: str, workspace_gb: float = 2.0):
    """Return an ORT provider list for the requested strategy."""
    cuda_opts = {"arena_extend_strategy": "kSameAsRequested"}
    trt_opts = {
        "trt_fp16_enable": True,
        "trt_max_workspace_size": int(workspace_gb * (1 << 30)),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(Path("trt_cache").resolve()),
    }
    if provider == "trt":
        return [
            ("TensorrtExecutionProvider", trt_opts),
            ("CUDAExecutionProvider", cuda_opts),
            "CPUExecutionProvider",
        ]
    if provider == "cuda":
        return [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
    if provider == "cpu":
        return ["CPUExecutionProvider"]
    raise ValueError(f"Unknown provider {provider!r} (use trt|cuda|cpu)")


class RepetitionPenaltyLogitsProcessor:
    def __init__(self, penalty: float = 1.2):
        self.penalty = penalty

    def __call__(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        score = np.take_along_axis(scores, input_ids, axis=1)
        score = np.where(score < 0, score * self.penalty, score / self.penalty)
        out = scores.copy()
        np.put_along_axis(out, input_ids, score, axis=1)
        return out


@dataclass
class GenerationMetrics:
    language: str
    provider_used: dict = field(default_factory=dict)
    prep_ms: float = 0.0          # tokenize + speech-encoder (voice conditioning)
    ttft_ms: float = 0.0          # time to first speech token
    generate_ms: float = 0.0      # full autoregressive loop
    decode_ms: float = 0.0        # conditional decoder (tokens -> waveform)
    total_ms: float = 0.0         # prep + generate + decode
    num_tokens: int = 0
    tokens_per_sec: float = 0.0
    audio_seconds: float = 0.0
    rtf: float = 0.0              # total_ms/1000 / audio_seconds  (<1 => faster than real-time)

    def as_row(self) -> dict:
        return {
            "language": self.language,
            "prep_ms": round(self.prep_ms, 1),
            "ttft_ms": round(self.ttft_ms, 1),
            "generate_ms": round(self.generate_ms, 1),
            "decode_ms": round(self.decode_ms, 1),
            "total_ms": round(self.total_ms, 1),
            "num_tokens": self.num_tokens,
            "tokens_per_sec": round(self.tokens_per_sec, 1),
            "audio_seconds": round(self.audio_seconds, 3),
            "rtf": round(self.rtf, 3),
        }


SESSION_NAMES = ("speech_encoder", "embed_tokens", "language_model", "conditional_decoder")

# Named placement presets: which execution provider runs each session. Useful on
# small-VRAM GPUs where putting everything on CUDA starves the Conv-heavy vocoder of
# workspace (see benchmark.md, fp16 regression).
PLACEMENT_PRESETS = {
    "all-gpu":     {n: "cuda" for n in SESSION_NAMES},
    "all-cpu":     {n: "cpu" for n in SESSION_NAMES},
    # LM on GPU (matmul-heavy, benefits most), Conv-heavy encoder+decoder on CPU:
    "lm-gpu":      {"speech_encoder": "cpu", "embed_tokens": "cuda",
                    "language_model": "cuda", "conditional_decoder": "cpu"},
    # Inverse: vocoder+encoder on GPU, autoregressive LM on CPU:
    "vocoder-gpu": {"speech_encoder": "cuda", "embed_tokens": "cpu",
                    "language_model": "cpu", "conditional_decoder": "cuda"},
}


class ChatterboxONNX:
    def __init__(
        self,
        provider: str = "cuda",
        lm_variant: str = "q4f16",
        cache_dir: str = "models",
        intra_op_threads: int = 0,
        placement: str | dict | None = None,
    ):
        if lm_variant not in LM_VARIANTS:
            raise ValueError(f"lm_variant must be one of {list(LM_VARIANTS)}")
        self.provider = provider
        self.lm_variant = lm_variant
        self.cache_dir = cache_dir
        self.providers = build_providers(provider)
        self.placement = self._resolve_placement(placement, provider)

        self.so = ort.SessionOptions()
        self.so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads:
            self.so.intra_op_num_threads = intra_op_threads

        self._download()
        self._load_sessions()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        # Detect the float dtype the language model expects (fp32 vs fp16 variants).
        lm_in = {i.name: i.type for i in self.lm.get_inputs()}
        self._embed_dtype = _np_dtype(lm_in["inputs_embeds"])
        self._kv_dtype = _np_dtype(lm_in["past_key_values.0.key"])

    # ---- setup -----------------------------------------------------------
    def _dl(self, filename: str) -> str:
        return hf_hub_download(repo_id=MODEL_ID, filename=filename, local_dir=self.cache_dir)

    def _download(self):
        lm_file = LM_VARIANTS[self.lm_variant]
        files = [
            "onnx/speech_encoder.onnx", "onnx/speech_encoder.onnx_data",
            "onnx/embed_tokens.onnx", "onnx/embed_tokens.onnx_data",
            "onnx/conditional_decoder.onnx", "onnx/conditional_decoder.onnx_data",
            f"onnx/{lm_file}", f"onnx/{lm_file}_data",
            "default_voice.wav",
        ]
        paths = {Path(f).name: self._dl(f) for f in files}
        self._voice_path = paths["default_voice.wav"]
        self._p_speech_encoder = paths["speech_encoder.onnx"]
        self._p_embed = paths["embed_tokens.onnx"]
        self._p_decoder = paths["conditional_decoder.onnx"]
        self._p_lm = paths[lm_file]

    @staticmethod
    def _resolve_placement(placement, provider: str) -> dict:
        """Return a {session_name: provider_str} map. Defaults every session to
        `provider` (backwards-compatible with the single-provider behaviour)."""
        if placement is None:
            return {n: provider for n in SESSION_NAMES}
        if isinstance(placement, str):
            if placement not in PLACEMENT_PRESETS:
                raise ValueError(
                    f"Unknown placement preset {placement!r}; "
                    f"choose from {list(PLACEMENT_PRESETS)} or pass a dict."
                )
            return dict(PLACEMENT_PRESETS[placement])
        # explicit dict; fill any missing sessions with `provider`
        return {n: placement.get(n, provider) for n in SESSION_NAMES}

    def _session(self, path: str, provider: str) -> ort.InferenceSession:
        return ort.InferenceSession(
            path, sess_options=self.so, providers=build_providers(provider)
        )

    def _load_sessions(self):
        self.speech_encoder = self._session(self._p_speech_encoder, self.placement["speech_encoder"])
        self.embed = self._session(self._p_embed, self.placement["embed_tokens"])
        self.lm = self._session(self._p_lm, self.placement["language_model"])
        self.decoder = self._session(self._p_decoder, self.placement["conditional_decoder"])

    def providers_in_use(self) -> dict:
        return {
            "speech_encoder": self.speech_encoder.get_providers(),
            "embed_tokens": self.embed.get_providers(),
            "language_model": self.lm.get_providers(),
            "conditional_decoder": self.decoder.get_providers(),
        }

    # ---- text prep -------------------------------------------------------
    @staticmethod
    def _prepare_text(text: str, language_id: str) -> str:
        # EN/HI need no special normalization -- just prepend the language tag.
        return f"[{language_id.lower()}]{text}" if language_id else text

    # ---- inference -------------------------------------------------------
    def synthesize(
        self,
        text: str,
        language_id: str = "en",
        voice_path: str | None = None,
        max_new_tokens: int = 400,
        exaggeration: float = 0.5,
        repetition_penalty: float = 1.2,
    ) -> tuple[np.ndarray, GenerationMetrics]:
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language_id {language_id!r}")

        m = GenerationMetrics(language=language_id, provider_used=self.providers_in_use())
        voice = voice_path or self._voice_path

        t_prep0 = time.perf_counter()
        audio_values = librosa_load(voice, S3GEN_SR)[np.newaxis, :].astype(np.float32)

        text = self._prepare_text(text, language_id)
        input_ids = self.tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
        position_ids = np.where(
            input_ids >= START_SPEECH_TOKEN,
            0,
            np.arange(input_ids.shape[1])[np.newaxis, :] - 1,
        ).astype(np.int64)

        embed_inputs = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "exaggeration": np.array([exaggeration], dtype=np.float32),
        }
        rep_proc = RepetitionPenaltyLogitsProcessor(repetition_penalty)
        generated = np.array([[START_SPEECH_TOKEN]])

        prompt_token = ref_x_vector = prompt_feat = None
        past_kv = attention_mask = None
        batch_size = 1
        t_prep_end = None
        t_first_token = None
        t_gen0 = time.perf_counter()

        for i in range(max_new_tokens):
            inputs_embeds = self.embed.run(None, embed_inputs)[0].astype(self._embed_dtype)

            if i == 0:
                cond_emb, prompt_token, ref_x_vector, prompt_feat = self.speech_encoder.run(
                    None, {"audio_values": audio_values}
                )
                inputs_embeds = np.concatenate(
                    (cond_emb.astype(self._embed_dtype), inputs_embeds), axis=1
                )
                batch_size, seq_len, _ = inputs_embeds.shape
                past_kv = {
                    f"past_key_values.{layer}.{kv}": np.zeros(
                        [batch_size, NUM_KV_HEADS, 0, HEAD_DIM], dtype=self._kv_dtype
                    )
                    for layer in range(NUM_HIDDEN_LAYERS)
                    for kv in ("key", "value")
                }
                attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
                t_prep_end = time.perf_counter()  # conditioning done -> generation starts

            logits, *present_kv = self.lm.run(
                None,
                dict(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **past_kv),
            )
            logits = logits[:, -1, :].astype(np.float32)
            next_logits = rep_proc(generated, logits)
            next_token = np.argmax(next_logits, axis=-1, keepdims=True).astype(np.int64)

            if t_first_token is None:
                t_first_token = time.perf_counter()

            generated = np.concatenate((generated, next_token), axis=-1)
            if (next_token.flatten() == STOP_SPEECH_TOKEN).all():
                break

            embed_inputs["input_ids"] = next_token
            embed_inputs["position_ids"] = np.full((input_ids.shape[0], 1), i + 1, dtype=np.int64)
            attention_mask = np.concatenate(
                [attention_mask, np.ones((batch_size, 1), dtype=np.int64)], axis=1
            )
            for j, key in enumerate(past_kv):
                past_kv[key] = present_kv[j]

        t_gen_end = time.perf_counter()

        speech_tokens = generated[:, 1:-1]
        speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)

        t_dec0 = time.perf_counter()
        wav = self.decoder.run(
            None,
            {
                "speech_tokens": speech_tokens,
                "speaker_embeddings": ref_x_vector,
                "speaker_features": prompt_feat,
            },
        )[0]
        wav = np.squeeze(wav, axis=0).astype(np.float32)
        t_dec_end = time.perf_counter()

        # metrics
        m.prep_ms = (t_prep_end - t_prep0) * 1000.0
        m.ttft_ms = (t_first_token - t_prep0) * 1000.0
        m.generate_ms = (t_gen_end - t_gen0) * 1000.0
        m.decode_ms = (t_dec_end - t_dec0) * 1000.0
        m.total_ms = (t_dec_end - t_prep0) * 1000.0
        m.num_tokens = int(generated.shape[1] - 1)
        gen_secs = max(t_gen_end - t_gen0, 1e-9)
        m.tokens_per_sec = m.num_tokens / gen_secs
        m.audio_seconds = len(wav) / S3GEN_SR
        m.rtf = (m.total_ms / 1000.0) / max(m.audio_seconds, 1e-9)
        return wav, m


def librosa_load(path: str, sr: int) -> np.ndarray:
    import librosa
    audio, _ = librosa.load(path, sr=sr)
    return audio
