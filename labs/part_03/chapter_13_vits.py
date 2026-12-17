#!/usr/bin/env python3
"""Chapter 13 Lab — Glow-TTS & VITS: Affine Coupling Flow Invertibility & Monotonic Alignment Search.

Run offline demo:
    uv run python labs/part_03/chapter_13_vits.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase3_tts.vits_pipeline import (
    AffineCouplingFlow,
    TinyVITS,
    monotonic_alignment_search,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Verify exact flow inverse, MAS DP, and TinyVITS inference")] = True,
) -> None:
    """Verify exact invertible flow round-trip, MAS dynamic programming, and end-to-end TinyVITS."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(13)
    flow = AffineCouplingFlow(channels=16, hidden_channels=32)
    with torch.no_grad():
        flow.net[-1].weight.normal_(0.0, 0.2)
        flow.net[-1].bias.normal_(0.0, 0.05)

    z = torch.randn(2, 16, 15)
    with torch.no_grad():
        z_p, ld_fwd = flow(z, reverse=False)
        z_rec, ld_inv = flow(z_p, reverse=True)
    rec_err = float((z - z_rec).abs().max())
    det_err = float((ld_fwd + ld_inv).abs().max())

    log_prob = np.array([
        [0.0, 0.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
        [-5.0, -5.0, 0.0, 0.0, 0.0, -5.0, -5.0, -5.0],
        [-5.0, -5.0, -5.0, -5.0, -5.0, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    align = monotonic_alignment_search(log_prob)
    durs = [int(x) for x in align.sum(axis=1)]

    vits = TinyVITS(vocab_size=20, n_mels=80, latent_channels=16, upsample_rates=(5, 4, 4))
    tokens = torch.tensor([[2, 5, 9]], dtype=torch.long)
    mel = torch.randn(1, 80, 12)
    out = vits(tokens, mel)
    wav_inf = vits.infer(tokens, noise_scale=0.667, length_scale=1.15)

    tbl = Table(title="Chapter 13 — VITS Normalizing Flows & MAS Verification")
    tbl.add_column("Component", style="cyan")
    tbl.add_column("Result", style="white")
    tbl.add_row("AffineCouplingFlow Inverse Error", f"max |z - f^-1(f(z))| = {rec_err:.2e}")
    tbl.add_row("Log-Determinant Conservation", f"max |det_fwd + det_inv| = {det_err:.2e}")
    tbl.add_row("MAS Phoneme Frame Durations", f"{durs} (total frames = {sum(durs)})")
    tbl.add_row("TinyVITS Train Pass", f"wav={tuple(out['waveform'].shape)} | kl={float(out['kl_loss'].detach()):.3f} | dur_loss={float(out['dur_loss'].detach()):.3f}")
    tbl.add_row("TinyVITS End-to-End Inference", f"length_scale=1.15 -> waveform={tuple(wav_inf.shape)}")
    console.print(tbl)


if __name__ == "__main__":
    app()
