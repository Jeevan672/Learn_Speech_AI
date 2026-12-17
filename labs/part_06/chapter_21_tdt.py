#!/usr/bin/env python3
"""Chapter 21 Lab — Token-and-Duration Transducers (TDT): RNN-T Parity & Frame Skipping.

Run offline demo:
    uv run python labs/part_06/chapter_21_tdt.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase2_asr.streaming import RNNTPredictor, rnnt_loss_from_scratch
from speech_ai.phase6_frontier.tdt import (
    TDTJointNetwork,
    tdt_greedy_decode,
    tdt_loss_from_scratch,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Verify TDT D_max=0 RNN-T parity and frame-skipping decode")] = True,
) -> None:
    """Inspect TDT RNN-T equivalence (D_max=0), 3x3 numerical lattice trace, and greedy skip speedup."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(21)

    # 1. Exact parity check when D_max = 0
    tok_logits = torch.randn(2, 5, 4, 6, requires_grad=True)
    tok_ref = tok_logits.detach().clone().requires_grad_(True)
    dur_zero = torch.zeros(2, 5, 4, 1, requires_grad=True)
    targets = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long)
    in_lens = torch.tensor([5, 4], dtype=torch.long)
    tg_lens = torch.tensor([3, 2], dtype=torch.long)

    loss_tdt0 = tdt_loss_from_scratch(tok_logits, dur_zero, targets, in_lens, tg_lens, blank_id=0, sigma=0.0)
    loss_rnnt = rnnt_loss_from_scratch(tok_ref, targets, in_lens, tg_lens, blank_id=0)
    loss_tdt0.backward()
    loss_rnnt.backward()
    grad_diff = float((tok_logits.grad - tok_ref.grad).abs().max().item()) if tok_logits.grad is not None and tok_ref.grad is not None else -1.0

    # 2. Worked 3x3 lattice hand-trace check
    tok_raw = torch.zeros(1, 3, 3, 3)
    dur_raw = torch.zeros(1, 3, 3, 3)
    tok_raw[0, 0, 0] = torch.log(torch.tensor([0.1, 0.8, 0.1]))
    dur_raw[0, 0, 0] = torch.log(torch.tensor([0.1, 0.2, 0.7]))
    tok_raw[0, 0, 1] = torch.log(torch.tensor([0.5, 0.1, 0.4]))
    dur_raw[0, 0, 1] = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    tok_raw[0, 2, 1] = torch.log(torch.tensor([0.1, 0.1, 0.8]))
    dur_raw[0, 2, 1] = torch.log(torch.tensor([0.2, 0.6, 0.2]))
    for t in range(3):
        for u in range(3):
            if (t, u) not in {(0, 0), (0, 1), (2, 1)}:
                tok_raw[0, t, u] = torch.log(torch.tensor([0.5, 0.25, 0.25]))
                dur_raw[0, t, u] = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    loss_trace = float(
        tdt_loss_from_scratch(tok_raw, dur_raw, torch.tensor([[1, 2]]), torch.tensor([3]), torch.tensor([2])).item()
    )

    # 3. Greedy frame-skipping decode demo with multi-frame duration bias
    predictor = RNNTPredictor(vocab_size=8, emb_dim=16, hidden_dim=32)
    joint = TDTJointNetwork(enc_dim=32, pred_dim=32, joint_dim=32, vocab_size=8, d_max=4)
    with torch.no_grad():
        joint.duration_head.bias.copy_(torch.tensor([-2.0, -1.0, 2.5, 1.0, 0.5]))
    enc_out = torch.randn(1, 24, 32)
    dec_res = tdt_greedy_decode(enc_out, predictor, joint, blank_id=0)

    table = Table(title="Chapter 21 — Token-and-Duration Transducer (TDT) Audit")
    table.add_column("Metric", style="cyan")
    table.add_column("Measured Value", justify="right")
    table.add_row("D_max=0 |L_TDT - L_RNNT|", f"{abs(float(loss_tdt0.item()) - float(loss_rnnt.item())):.2e}")
    table.add_row("D_max=0 Max Grad Diff", f"{grad_diff:.2e}")
    table.add_row("3x3 Hand-Trace Loss (-log P)", f"{loss_trace:.4f}")
    table.add_row("Greedy Total Frames (T)", str(dec_res.total_frames))
    table.add_row("Greedy Joint Steps Taken", str(dec_res.steps_taken))
    table.add_row("Frames Skipped", str(dec_res.frames_skipped))
    table.add_row("Speedup Ratio vs. RNN-T", f"{dec_res.speedup_ratio:.2f}x")
    console.print(table)
    console.print(f"[bold]Decoded Tokens:[/bold] {dec_res.tokens[:10]}  [bold]Durations:[/bold] {dec_res.durations[:10]}")


if __name__ == "__main__":
    app()
