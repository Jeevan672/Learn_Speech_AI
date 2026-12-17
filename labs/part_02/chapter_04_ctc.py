#!/usr/bin/env python3
"""Chapter 4 Lab — GMM–HMM Viterbi Alignment and Connectionist Temporal Classification (CTC).

Run offline demo:
    uv run python labs/part_02/chapter_04_ctc.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import torch.nn.functional as F
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.device import run_with_cpu_fallback
from speech_ai.phase2_asr.ctc import (
    DiagonalGMM,
    TinyCTCEncoder,
    ctc_collapse,
    ctc_greedy_decode,
    ctc_loss_from_scratch,
    viterbi_hmm_decode,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run synthetic GMM-HMM and CTC parity lab")] = True,
) -> None:
    """Demonstrate Chapter 4 GMM-HMM Viterbi alignment and pure-PyTorch CTC parity."""
    if not demo:
        console.print("Use --demo to run Chapter 4 HMM/CTC lab.")
        raise typer.Exit()

    # 1. GMM-HMM Viterbi alignment over 3 acoustic phone states
    means = np.array([[[0.0, 0.0]], [[3.0, 0.0]], [[0.0, 4.0]]], dtype=np.float64)
    vars_ = np.full((3, 1, 2), 0.25, dtype=np.float64)
    gmm = DiagonalGMM(means=means, vars_=vars_, weights=np.ones((3, 1), dtype=np.float64))
    feats = np.vstack([np.tile([0.0, 0.0], (4, 1)), np.tile([3.0, 0.0], (4, 1)), np.tile([0.0, 4.0], (4, 1))])
    log_emit = gmm.log_emission(feats)
    log_trans = np.log(np.array([[0.7, 0.3, 1e-6], [1e-6, 0.7, 0.3], [1e-6, 1e-6, 1.0]]))
    path, score = viterbi_hmm_decode(log_emit, log_trans, np.log(np.array([0.98, 0.01, 0.01])))

    # 2. CTC collapse + PyTorch parity verification
    raw = torch.randn(14, 2, 6, requires_grad=True)
    lp = F.log_softmax(raw, dim=-1)
    targets = torch.tensor([[1, 2, 2, 4], [3, 1, 5, 0]], dtype=torch.long)
    in_lens = torch.tensor([14, 12], dtype=torch.long)
    tgt_lens = torch.tensor([4, 3], dtype=torch.long)

    loss_ours = ctc_loss_from_scratch(lp, targets, in_lens, tgt_lens, blank_id=0)
    loss_ref = run_with_cpu_fallback(
        lambda x: F.ctc_loss(x, targets, in_lens, tgt_lens, blank=0, zero_infinity=True),
        lp.detach().cpu(),
    )
    parity_diff = abs(float(loss_ours.item()) - float(loss_ref.item()))

    # 3. TinyCTCEncoder forward inspection
    enc = TinyCTCEncoder(n_mels=16, hidden_dim=32, vocab_size=8)
    with torch.no_grad():
        out = enc(torch.randn(1, 16, 40))
    collapsed_demo = ctc_collapse([0, 3, 3, 0, 5, 0, 5, 5, 0], blank_id=0)

    table = Table(title="Chapter 4 — GMM-HMM & CTC Lab Summary")
    table.add_column("Experiment", style="cyan")
    table.add_column("Measured Result", style="white")
    table.add_row("GMM-HMM Viterbi state path", str(path))
    table.add_row("Viterbi log-score", f"{score:.2f}")
    table.add_row("CTC blank double-letter collapse", f"[0,3,3,0,5,0,5,5,0] -> {collapsed_demo}")
    table.add_row("From-scratch vs PyTorch CTCLoss diff", f"{parity_diff:.2e}")
    table.add_row("TinyCTCEncoder output shape", str(tuple(out.shape)))
    table.add_row("Greedy untrained sample decode", str(ctc_greedy_decode(out[:, 0, :])))
    console.print(table)


if __name__ == "__main__":
    app()
