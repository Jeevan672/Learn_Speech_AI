#!/usr/bin/env python3
"""Chapter 23 Lab — Mimi Split-RVQ Bitrate, Moshi Causality & Indic Subword Alignment.

Run offline demo:
    uv run python labs/part_06/chapter_23_full_duplex.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase6_frontier.full_duplex import (
    DualStreamTemporalDepthLM,
    DuplexBudget,
    MimiStyleSplitRVQ,
    align_text_audio_delay,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run Mimi 1.1 kbps audit & dual-stream causality check")] = True,
) -> None:
    """Audit Mimi 12.5 Hz Split-RVQ bitrates, Moshi future-frame isolation, and Indic subword rates."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(23)

    # 1. Mimi 12.5 Hz Split-RVQ bitrate & forward check
    budget = DuplexBudget()
    mimi = MimiStyleSplitRVQ(in_dim=32, latent_dim=32, codebook_size=2048, n_acoustic_q=7, frame_rate_hz=12.5)
    bd = mimi.bitrate_breakdown()
    z = torch.randn(1, 32, 15)
    ssl_teacher = torch.randn(1, 15, 32)
    q_out = mimi(z, ssl_teacher=ssl_teacher)

    # 2. Dual-stream causality under sudden user barge-in at t >= 7
    lm = DualStreamTemporalDepthLM(
        text_vocab_size=64,
        audio_vocab_size=2048,
        n_codebooks=8,
        d_temporal=32,
        d_depth=16,
        n_heads=4,
    ).eval()
    sys_txt = torch.randint(0, 64, (1, 15))
    sys_aud = align_text_audio_delay(q_out["all_codes"], delay_frames=1, pad_id=0)
    usr_clean = torch.randint(0, 2048, (1, 8, 15))
    usr_barge = usr_clean.clone()
    usr_barge[:, :, 7:] = (usr_barge[:, :, 7:] + 19) % 2048
    with torch.no_grad():
        out1 = lm(sys_txt, sys_aud, usr_clean)
        out2 = lm(sys_txt, sys_aud, usr_barge)
    causal_err_txt = float((out1["text_logits"][:, :7] - out2["text_logits"][:, :7]).abs().max().item())
    causal_err_aud = float((out1["audio_logits"][:, :, :7] - out2["audio_logits"][:, :, :7]).abs().max().item())

    # 3. Indic UTF-8 bytes vs SentencePiece token density at 12.5 Hz
    te_phrase = "నమస్కారం అండి"
    n_bytes = len(te_phrase.encode("utf-8"))
    n_frames = 15  # 1.2s at 12.5 Hz
    sp_tokens = 3

    table = Table(title="Chapter 23 — Moshi & Mimi Full-Duplex Contract")
    table.add_column("Subsystem Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Mimi Frame Step (12.5 Hz)", f"{bd['frame_step_ms']:.1f} ms")
    table.add_row("Semantic Q0 / Acoustic Q1..7", f"{bd['semantic_bps']:.1f} bps / {bd['acoustic_bps']:.1f} bps")
    table.add_row("Total Codec Bitrate", f"{bd['total_kbps']:.2f} kbps ({384000 / bd['total_bps']:.1f}x compression)")
    table.add_row("Theoretical Floor (delay=1)", f"{budget.theoretical_duplex_latency_ms:.1f} ms")
    table.add_row("Future User Barge-In Leakage (< t=7)", f"txt={causal_err_txt:.1e}, aud={causal_err_aud:.1e}")
    table.add_row("Telugu Byte Rate (37B / 15f)", f"{n_bytes / n_frames:.2f} tok/frame (OVERFLOW)")
    table.add_row("Telugu SentencePiece (3 / 15f)", f"{sp_tokens / n_frames:.2f} tok/frame (SYNCED)")
    console.print(table)


if __name__ == "__main__":
    app()
