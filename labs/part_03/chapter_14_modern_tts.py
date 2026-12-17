#!/usr/bin/env python3
"""Chapter 14 Lab — Neural Audio Codecs (RVQ), VALL-E AR+NAR LM & Optimal-Transport Flow Matching.

Run offline demo:
    uv run python labs/part_03/chapter_14_modern_tts.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase3_tts.modern_tts import (
    CodecLanguageModel,
    ConditionalFlowMatcher,
    TinyNeuralCodec,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run EnCodec RVQ bitrate, VALL-E AR/NAR, and OT-CFM demo")] = True,
) -> None:
    """Benchmark RVQ compression bitrate, AR+NAR codec modeling, and Fast ODE flow matching."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(14)
    codec = TinyNeuralCodec(n_quantizers=4, codebook_size=64, dim=32, stride=80)
    wav = torch.randn(1, 1, 800)  # 10 codec frames @ 75 Hz demo
    wav_hat, codes, commit_loss = codec(wav)
    bps = codec.rvq.bitrate_bps(frame_rate_hz=75.0)

    lm = CodecLanguageModel(text_vocab=32, code_vocab=64, n_quantizers=4, d_model=64)
    text_ids = torch.tensor([[1, 4, 8, 2]], dtype=torch.long)
    ar_logits = lm.forward_ar(text_ids, codes[:, 0, :-1])
    nar_logits = lm.forward_nar_stage(text_ids, codes, target_stage=2)

    cfm = ConditionalFlowMatcher(mel_dim=80, cond_dim=64)
    x_target = torch.randn(2, 80, 12)
    cond = torch.randn(2, 64, 12)
    opt = torch.optim.Adam(cfm.parameters(), lr=3e-3)
    loss_start = float(cfm.compute_loss(x_target, cond).detach())
    for _ in range(30):
        opt.zero_grad()
        loss = cfm.compute_loss(x_target, cond)
        loss.backward()
        opt.step()
    loss_end = float(cfm.compute_loss(x_target, cond).detach())
    ode_mel = cfm.sample_ode(cond[:1], n_steps=8, seed=7)

    tbl = Table(title="Chapter 14 — Modern Generative TTS (RVQ Codecs & Flow Matching)")
    tbl.add_column("Architecture / Stage", style="cyan")
    tbl.add_column("Metrics / Shapes", style="white")
    tbl.add_row("RVQ Neural Codec (N_q=4, V=64)", f"codes={tuple(codes.shape)} | bitrate={bps/1000:.2f} kbps @ 75 Hz | wav_hat={tuple(wav_hat.shape)}")
    tbl.add_row("Codec Commitment Loss", f"{float(commit_loss.detach()):.4f} (straight-through enabled)")
    tbl.add_row("VALL-E AR Stage-0 / NAR Stage-2", f"AR={tuple(ar_logits.shape)} | NAR={tuple(nar_logits.shape)}")
    tbl.add_row("OT-CFM Loss (30 quick steps)", f"{loss_start:.4f} -> {loss_end:.4f}")
    tbl.add_row("8-Step Midpoint ODE Sample", f"{tuple(ode_mel.shape)} from N(0, I)")
    console.print(tbl)


if __name__ == "__main__":
    app()
