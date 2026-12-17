"""Chapter 19: Deterministic seeds, experiment configs, ablation comparisons, and Markdown report generation."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TypeVar

import numpy as np
import torch

T = TypeVar("T")


def set_global_seed(seed: int = 42, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch for repeatable speech experiments.

    When ``deterministic=True``, sets ``torch.use_deterministic_algorithms(True, warn_only=True)``
    for controlled repeatability (warns rather than failing on CUDA/MPS ops that lack
    deterministic kernels; cross-hardware determinism is not guaranteed).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


@dataclass
class ExperimentConfig:
    """Configuration fingerprint hashed with SHA-256 to track hyperparameter & provenance drift."""

    experiment_name: str
    seed: int = 42
    model_type: str = "conformer_ctc"
    dataset_name: str = "google/fleurs"
    dataset_revision: str = ""
    split_id: str = "test"
    checkpoint_revision: str = ""
    preprocessing_config: str = "16kHz_mono_nfc"
    tokenizer_version: str = ""
    code_commit: str = ""
    lockfile_sha256: str = ""
    languages: tuple[str, ...] = ("en", "hi", "te")
    learning_rate: float = 1e-4
    batch_size: int = 16
    lora_rank: int = 8
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> ExperimentConfig:
        data = json.loads(raw)
        data["languages"] = tuple(data["languages"])
        return cls(**data)

    def config_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class AblationRun:
    """Measured evaluation row for a single hypothesis/ablation cell in an experiment report."""

    run_name: str
    config_hash: str
    wer: float
    cer: float
    mcd_db: float | None = None
    rtf: float = 0.0
    trainable_params: int = 0
    notes: str = ""
    extra: dict[str, float] = field(default_factory=dict)


def compare_ablation_runs(baseline: AblationRun, candidate: AblationRun) -> dict[str, float]:
    """Compute exact absolute and relative error reductions vs. baseline."""
    wer_delta = candidate.wer - baseline.wer
    cer_delta = candidate.cer - baseline.cer
    wer_rel = (wer_delta / baseline.wer) * 100.0 if baseline.wer > 0 else 0.0
    return {
        "wer_delta": round(wer_delta, 4),
        "wer_rel_pct": round(wer_rel, 2),
        "cer_delta": round(cer_delta, 4),
        "rtf_delta": round(candidate.rtf - baseline.rtf, 4),
        "param_delta": float(candidate.trainable_params - baseline.trainable_params),
    }


def format_ablation_markdown_table(runs: list[AblationRun]) -> str:
    """Render structured Markdown comparison table matching the Chapter 19 experimental report template."""
    lines = [
        "| Run | Hash | WER | CER | MCD (dB) | RTF | Trainable Params | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in runs:
        mcd_str = f"{r.mcd_db:.2f}" if r.mcd_db is not None else "—"
        lines.append(
            f"| {r.run_name} | `{r.config_hash}` | {r.wer:.4f} | {r.cer:.4f} | {mcd_str} | {r.rtf:.4f} | {r.trainable_params:,} | {r.notes} |"
        )
    return "\n".join(lines)


def verify_reproducibility(fn: Callable[[], np.ndarray], seed: int = 42, atol: float = 1e-6) -> bool:
    """Run an array-returning experiment twice under the same seed and verify bit-identical / close results."""
    set_global_seed(seed)
    first = np.asarray(fn(), dtype=np.float64)
    set_global_seed(seed)
    second = np.asarray(fn(), dtype=np.float64)
    if first.shape != second.shape:
        return False
    return bool(np.allclose(first, second, atol=atol))
