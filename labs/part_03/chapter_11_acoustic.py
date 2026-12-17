#!/usr/bin/env python3
"""Chapter 11 Lab — Autoregressive Tacotron 2 vs. Parallel FastSpeech 2 Variance Adaptor.

Run offline demo:
    uv run python labs/part_03/chapter_11_acoustic.py --demo
"""

from __future__ import annotations

import time
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase3_tts.acoustic import TinyFastSpeech2, TinyTacotron2

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Compare Tacotron 2 & FastSpeech 2 latency and controls")] = True,
) -> None:
    """Compare autoregressive Location-Sensitive Tacotron 2 against parallel FastSpeech 2."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(11)
    tokens = torch.tensor([[1, 4, 7, 2, 9, 5, 3, 8]], dtype=torch.long)
    durs = torch.tensor([[3, 5, 2, 4, 3, 6, 2, 4]], dtype=torch.long)

    taco = TinyTacotron2(vocab_size=24, n_mels=80, d_model=64, prenet_dim=32)
    target_mel = torch.randn(1, 80, int(durs.sum()))
    _, mel_post, stop_logits, align_tf = taco(tokens, target_mel)

    t0 = time.perf_counter()
    mel_inf, align_inf, _ = taco.infer(tokens, max_steps=30, stop_threshold=0.98)
    dt_taco_ms = (time.perf_counter() - t0) * 1000.0

    fs2 = TinyFastSpeech2(vocab_size=24, n_mels=80, d_model=64, n_heads=4).eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        fs_normal = fs2(tokens, duration_target=durs, duration_control=1.0)
        fs_fast = fs2(tokens, duration_control=0.7, pitch_control=1.2, energy_control=1.0)
    dt_fs2_ms = (time.perf_counter() - t1) * 1000.0

    tbl = Table(title="Chapter 11 — Acoustic TTS Models (Tacotron 2 vs. FastSpeech 2)")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="white")
    tbl.add_row("Tacotron 2 Teacher-Forced Mel Shape", str(tuple(mel_post.shape)))
    tbl.add_row("Tacotron 2 Attention Sum Check", f"mean={float(align_tf.sum(-1).mean().detach()):.6f} | stop_logits={tuple(stop_logits.shape)}")
    tbl.add_row("Tacotron 2 Autoregressive Infer", f"{tuple(mel_inf.shape)} in {dt_taco_ms:.2f} ms (align={tuple(align_inf.shape)})")
    tbl.add_row("FastSpeech 2 Parallel (rate=1.0)", f"{tuple(fs_normal['mel'].shape)} in {dt_fs2_ms:.2f} ms (2 runs)")
    tbl.add_row("FastSpeech 2 Fast+High Pitch (α=0.7)", f"mel={tuple(fs_fast['mel'].shape)} | pitch={tuple(fs_fast['pitch'].shape)}")
    console.print(tbl)


if __name__ == "__main__":
    app()
