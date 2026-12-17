"""Shared hardware profiles, synthetic dry-run fixtures, and artifact writers for training recipes."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from speech_ai.common.audio_io import add_awgn, generate_formant_vowel, save_wav
from speech_ai.common.device import select_device

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE_OUTPUT_ROOT = REPO_ROOT / "outputs" / "recipes"


@dataclass(frozen=True)
class TrainingProfile:
    """Hardware-aware precision, batching, and fallback settings for speech recipes."""

    profile_name: str
    device: str
    torch_dtype: str
    mixed_precision: str
    gradient_checkpointing: bool
    per_device_batch_size: int
    grad_accum_steps: int
    use_cpu_fallback_for_ctc: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_training_profile(
    prefer_mps: bool = True,
    force_cpu: bool = False,
) -> TrainingProfile:
    """Select GPU (RTX 4060 8 GB class), Apple Silicon (M4 24 GB class), or CPU profile."""
    if force_cpu:
        return TrainingProfile(
            profile_name="cpu-fallback",
            device="cpu",
            torch_dtype="float32",
            mixed_precision="no",
            gradient_checkpointing=False,
            per_device_batch_size=2,
            grad_accum_steps=2,
            use_cpu_fallback_for_ctc=False,
            notes="Portable CPU execution (safe for CI, dry-runs, and headless containers).",
        )

    dev = select_device(prefer_mps=prefer_mps)
    if dev.type == "cuda":
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        prec = "bf16" if bf16_ok else "fp16"
        return TrainingProfile(
            profile_name="cuda-8gb-vram",
            device="cuda",
            torch_dtype="bfloat16" if bf16_ok else "float16",
            mixed_precision=prec,
            gradient_checkpointing=True,
            per_device_batch_size=2,
            grad_accum_steps=8,
            use_cpu_fallback_for_ctc=False,
            notes="Tuned for 8 GB VRAM GPUs (e.g. RTX 4060): micro-batch 2 x 8 accum = 16 effective.",
        )

    if dev.type == "mps":
        return TrainingProfile(
            profile_name="apple-silicon-mps",
            device="mps",
            torch_dtype="float32",
            mixed_precision="no",
            gradient_checkpointing=False,
            per_device_batch_size=4,
            grad_accum_steps=4,
            use_cpu_fallback_for_ctc=True,
            notes="Tuned for Apple M-series unified memory (e.g. M4 24 GB) with safe CPU CTC fallback.",
        )

    return TrainingProfile(
        profile_name="cpu-fallback",
        device="cpu",
        torch_dtype="float32",
        mixed_precision="no",
        gradient_checkpointing=False,
        per_device_batch_size=2,
        grad_accum_steps=2,
        use_cpu_fallback_for_ctc=False,
        notes="No CUDA/MPS accelerator detected; using CPU baseline.",
    )


def synthetic_indic_asr_batch(
    lang: str = "te",
    sample_rate: int = 16000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic EN/HI/TE synthetic speech examples for offline ``--dry-run`` testing."""
    texts_by_lang: dict[str, list[str]] = {
        "te": [
            "నమస్కారం audio check",
            "పాలు పలు తేడా",
            "తెలుగు voice test",
            "కై వరుస clear",
            "అక్క మాట audio",
            "ఈ model fast",
        ],
        "hi": [
            "नमस्ते speech test",
            "कमल कमला भेद",
            "क़लम clear voice",
            "नमकीन audio clip",
            "सत्य बात check",
            "हिंदी model ready",
        ],
    }
    if lang not in texts_by_lang:
        raise ValueError(f"Unsupported Indic recipe lang '{lang}'; expected 'hi' or 'te'")

    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    for idx, text in enumerate(texts_by_lang[lang]):
        f0 = 120.0 + idx * 18.0
        formants = (700.0 - idx * 35.0, 1200.0 + idx * 120.0, 2500.0)
        wav = generate_formant_vowel(
            f0_hz=f0,
            formants_hz=formants,
            duration_sec=1.0,
            sample_rate=sample_rate,
        )
        noisy = add_awgn(wav, snr_db=22.0, rng=rng)
        items.append({"id": f"{lang}_{idx:02d}", "audio": noisy, "text": text, "lang": lang})
    return items


def check_hf_token_status() -> dict[str, Any]:
    """Check whether Hugging Face authentication env vars exist without logging secrets."""
    has_env = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    return {
        "hf_token_present": has_env,
        "instructions": "Run `huggingface-cli login` or export HF_TOKEN after accepting gated dataset terms.",
    }


def save_recipe_artifacts(
    recipe_slug: str,
    metrics: dict[str, Any],
    markdown_report: str,
    wav_outputs: dict[str, tuple[np.ndarray, int]] | None = None,
    output_dir: Path | None = None,
) -> dict[str, str]:
    """Write JSON metrics, Markdown evaluation report, and optional WAVs under outputs/recipes/."""
    target_dir = output_dir or (DEFAULT_RECIPE_OUTPUT_ROOT / recipe_slug)
    target_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = target_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = target_dir / "report.md"
    report_path.write_text(markdown_report, encoding="utf-8")

    written: dict[str, str] = {
        "output_dir": str(target_dir),
        "metrics_json": str(metrics_path),
        "report_md": str(report_path),
    }
    if wav_outputs:
        for name, (audio, sr) in wav_outputs.items():
            wav_path = save_wav(target_dir / f"{name}.wav", audio, sample_rate=sr)
            written[f"wav_{name}"] = str(wav_path)
    return written
