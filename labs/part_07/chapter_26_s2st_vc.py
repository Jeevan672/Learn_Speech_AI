#!/usr/bin/env python3
"""Chapter 26 Lab — Direct Discrete-Unit S2ST, kNN-VC & Prosody Preservation.

Run offline demo:
    uv run python labs/part_07/chapter_26_s2st_vc.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase7_understanding import (
    CascadedS2STBudget,
    DiscreteUnitS2ST,
    compute_prosody_preservation,
    knn_voice_conversion,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run S2ST budget, discrete-unit decode, and kNN-VC demo")] = True,
) -> None:
    """Compare cascaded vs. direct S2ST, run discrete-unit decoding, and inspect kNN-VC."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(26)
    budget = CascadedS2STBudget()
    model = DiscreteUnitS2ST(in_dim=16, d_model=16, target_unit_vocab=32, n_heads=2, num_layers=1)
    src_t = torch.randn(2, 12, 16)
    tgt_u = torch.randint(2, 32, (2, 7))
    out = model(src_t, tgt_u)
    gen = model.greedy_translate(src_t[:1], max_units=6)

    src_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    pool_np = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.0, 1.0]])
    knn_res = knn_voice_conversion(src_np, pool_np, k=2)
    pros = compute_prosody_preservation(np.array([100.0, 150.0, 200.0, 0.0]), np.array([200.0, 300.0, 400.0, 0.0]))

    table = Table(title="Chapter 26 — S2ST & kNN Voice Conversion")
    table.add_column("Metric / Stage", style="cyan")
    table.add_column("Measured Value", style="white")
    table.add_row("Cascaded vs. Direct Latency", f"{budget.cascaded_latency_ms:.0f} ms vs {budget.direct_s2st_ms:.0f} ms (saves {budget.latency_saving_ms:.0f} ms)")
    table.add_row("Compounded Error (ASR/MT/TTS)", f"{budget.cascaded_compounded_error_rate * 100:.2f}% (clean={budget.cascaded_clean_prob:.4f})")
    table.add_row("DiscreteUnitS2ST Loss / Gen", f"{out['loss'].item():.4f} / {gen[0].tolist()}")
    table.add_row("kNN-VC Hand-Trace Mean Cos", f"{knn_res['mean_cosine_sim']:.4f} | out={knn_res['converted'].tolist()}")
    table.add_row("Prosody (Octave Shift)", f"r={pros['log_f0_pearson_r']:.4f}, RMSE={pros['semitone_rmse']:.1f} st")
    console.print(table)


if __name__ == "__main__":
    app()
