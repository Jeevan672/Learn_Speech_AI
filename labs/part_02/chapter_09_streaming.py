#!/usr/bin/env python3
"""Chapter 9 Lab — Conformer, RNN-T 2D Lattice Loss Parity, Chunked Streaming, and Forced Alignment.

Run offline demo:
    uv run python labs/part_02/chapter_09_streaming.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import torchaudio
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase2_asr.streaming import (
    ChunkedStreamingASR,
    ConformerBlock,
    RNNTJointNetwork,
    RNNTPredictor,
    ctc_forced_align,
    rnnt_greedy_decode,
    rnnt_loss_from_scratch,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run causal Conformer, RNN-T parity, streaming, and alignment lab")] = True,
) -> None:
    """Verify causal Conformer future-isolation, RNN-T parity vs torchaudio, streaming chunks, and alignment."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(4)
    causal_conf = ConformerBlock(d_model=32, n_heads=4, kernel_size=7, causal=True).eval()
    x1 = torch.randn(1, 24, 32)
    x2 = x1.clone()
    x2[:, 14:, :] += 4.0
    with torch.no_grad():
        y1 = causal_conf(x1)
        y2 = causal_conf(x2)
    causality_err = float(torch.max(torch.abs(y1[:, :14, :] - y2[:, :14, :])).item())

    logits = torch.randn(2, 6, 4, 7, requires_grad=True)
    targets = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int32)
    l_lens = torch.tensor([6, 5], dtype=torch.int32)
    t_lens = torch.tensor([3, 2], dtype=torch.int32)
    ours = rnnt_loss_from_scratch(logits, targets, l_lens, t_lens, blank_id=0)
    ref = torchaudio.functional.rnnt_loss(logits, targets, l_lens, t_lens, blank=0, reduction="mean")
    rnnt_diff = abs(float(ours.item()) - float(ref.item()))

    pred = RNNTPredictor(vocab_size=7, emb_dim=16, hidden_dim=32)
    joint = RNNTJointNetwork(enc_dim=32, pred_dim=32, joint_dim=16, vocab_size=7)
    decoded = rnnt_greedy_decode(y1[:, :8, :], pred, joint, blank_id=0)

    streamer = ChunkedStreamingASR(chunk_frames=6, left_context_frames=12, frame_step_ms=20.0)
    chunks = streamer.stream_features(causal_conf, torch.nn.Linear(32, 7), x1)

    probs = torch.full((8, 4), 1e-4)
    probs[0:2, 0] = 0.96
    probs[2:4, 1] = 0.96
    probs[4:5, 0] = 0.96
    probs[5:8, 2] = 0.96
    segs = ctc_forced_align(torch.log(probs / probs.sum(dim=-1, keepdim=True)), [1, 2], frame_duration_sec=0.02)

    table = Table(title="Chapter 9 — Conformer, RNN-T & Streaming ASR")
    table.add_column("Check / Output", style="cyan")
    table.add_column("Result", style="white")
    table.add_row("Causal Conformer future-leak error (frames 0..13)", f"{causality_err:.2e}")
    table.add_row("From-scratch vs torchaudio rnnt_loss diff", f"{rnnt_diff:.2e}")
    table.add_row("RNN-T greedy decode tokens", str(decoded))
    table.add_row("Chunked streaming steps (20 ms/frame)", f"{len(chunks)} chunks | last latency={chunks[-1]['latency_ms']} ms")
    table.add_row("CTC Forced Alignment timestamps", str([(s.token_id, s.start_sec, s.end_sec, s.confidence) for s in segs]))
    console.print(table)


if __name__ == "__main__":
    app()
