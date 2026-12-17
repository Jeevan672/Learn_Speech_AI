"""Offline CI tests verifying all Epic 3 real-speech training & evaluation recipes in --dry-run mode."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from recipes._common import select_training_profile

ROOT = Path(__file__).resolve().parents[1]


def test_select_training_profile_cpu_fallback() -> None:
    cpu_prof = select_training_profile(force_cpu=True)
    assert cpu_prof.device == "cpu"
    assert cpu_prof.per_device_batch_size == 2
    assert cpu_prof.grad_accum_steps == 2

    auto_prof = select_training_profile(prefer_mps=True)
    assert auto_prof.device in {"cuda", "mps", "cpu"}
    assert auto_prof.per_device_batch_size >= 2


def test_recipe_01_whisper_lora_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "r01"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "recipes" / "01_whisper_lora_fleurs_indic.py"),
            "--dry-run",
            "--max-steps",
            "2",
            "--lang",
            "te",
            "--force-cpu",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "dry-run"
    assert metrics["fleurs_load_kwargs"]["revision"] == "refs/convert/parquet"
    assert metrics["checkpoint_audit"]["all_covered"] is True
    assert metrics["lora_replaced_layers"] > 0
    assert len(metrics["losses"]) == 2
    assert len(metrics["top_error_utterances"]) > 0
    assert (out_dir / "report.md").exists()


def test_recipe_02_xlsr_ctc_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "r02"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "recipes" / "02_xlsr_ctc_indic.py"),
            "--dry-run",
            "--max-steps",
            "2",
            "--lang",
            "hi",
            "--force-cpu",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "dry-run"
    assert metrics["cnn_frozen"] is True
    assert metrics["specaugment_max_time_mask"] <= 10
    assert len(metrics["losses"]) == 2
    assert "greedy_eval" in metrics and "beam_lm_eval" in metrics

    bad_mask = subprocess.run(
        [
            sys.executable,
            str(ROOT / "recipes" / "02_xlsr_ctc_indic.py"),
            "--dry-run",
            "--max-steps",
            "1",
            "--max-time-mask",
            "14",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_mask.returncode != 0


def test_recipe_03_tts_acoustic_vocoder_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "r03"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "recipes" / "03_tts_acoustic_vocoder_check.py"),
            "--dry-run",
            "--max-steps",
            "2",
            "--dataset",
            "indicvoices-r",
            "--force-cpu",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "dry-run"
    assert metrics["dataset_license_audit"]["license"] == "CC-BY-4.0"
    assert metrics["slaney_mel_audit"]["slaney_norm_valid"] is True
    assert len(metrics["losses"]) == 2
    assert (out_dir / "reference.wav").stat().st_size > 100
    assert (out_dir / "griffin_lim.wav").stat().st_size > 100
    assert (out_dir / "hifigan.wav").stat().st_size > 100
