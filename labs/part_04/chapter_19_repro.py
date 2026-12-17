#!/usr/bin/env python3
"""Chapter 19 Lab — Deterministic Experiment Manifests, Controlled Ablations & Report Export.

Run offline demo:
    uv run python labs/part_04/chapter_19_repro.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console

from speech_ai.phase4_prod.repro import (
    AblationRun,
    ExperimentConfig,
    compare_ablation_runs,
    format_ablation_markdown_table,
    set_global_seed,
    verify_reproducibility,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run reproducible config & ablation table demo")] = True,
) -> None:
    """Demonstrate SHA-256 config tracking, seed determinism check, and Markdown ablation table generation."""
    if not demo:
        raise typer.Exit()

    set_global_seed(42)
    base_cfg = ExperimentConfig(experiment_name="telugu_asr_lora", lora_rank=0, notes="Zero-shot baseline")
    lora_cfg = ExperimentConfig(experiment_name="telugu_asr_lora", lora_rank=8, notes="LoRA r=8 + NFC")

    det_ok = verify_reproducibility(lambda: (torch.randn(8, 8) @ torch.randn(8, 4)).numpy(), seed=42)
    r0 = AblationRun("Whisper-Small Zero-Shot", base_cfg.config_hash(), wer=0.312, cer=0.145, mcd_db=None, rtf=0.22, trainable_params=0, notes="Baseline (NFC)")
    r1 = AblationRun("Whisper-Small + LoRA r=8", lora_cfg.config_hash(), wer=0.194, cer=0.068, mcd_db=None, rtf=0.23, trainable_params=589_824, notes="FLEURS te_in train")

    deltas = compare_ablation_runs(r0, r1)
    console.print(f"[bold]Deterministic Tensor Verification Passed:[/bold] {det_ok}")
    console.print(f"[bold]Controlled Delta (r0 -> r1):[/bold] {deltas}")
    console.print("\n[bold]Markdown Report Table Preview:[/bold]\n" + format_ablation_markdown_table([r0, r1]))


if __name__ == "__main__":
    app()
