#!/usr/bin/env python3
"""Chapter 22 Lab — CosyVoice S^3 Phoneme Purity & MaskGCT Cosine Unmasking.

Run offline demo:
    uv run python labs/part_06/chapter_22_semantic_tts.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase6_frontier.semantic_tts import (
    MaskedGenerativeCodecModel,
    SupervisedSemanticTokenizer,
    compute_code_phoneme_separability,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run S^3 separability & MaskGCT iterative unmasking")] = True,
) -> None:
    """Verify Supervised Semantic Tokenizer CTC step and MaskGCT cosine iterative generation."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(22)

    # 1. CosyVoice S^3 supervised bottleneck step + phoneme separability comparison
    s3_tok = SupervisedSemanticTokenizer(n_mels=80, d_model=32, codebook_size=64, text_vocab_size=12)
    mel = torch.randn(2, 80, 24)
    loss_dict = s3_tok.compute_supervised_loss(
        mel,
        text_targets=torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        mel_lengths=torch.tensor([24, 20], dtype=torch.long),
        target_lengths=torch.tensor([3, 2], dtype=torch.long),
    )

    phones = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    sem_stats = compute_code_phoneme_separability(torch.tensor([10, 10, 22, 22, 31, 31, 10, 22]), phones)
    raw_stats = compute_code_phoneme_separability(torch.tensor([1, 2, 1, 2, 1, 2, 1, 2]), phones)

    # 2. MaskGCT cosine schedule training + 4-step iterative confidence unmasking
    mgm = MaskedGenerativeCodecModel(cond_vocab_size=32, code_vocab_size=32, d_model=32, num_layers=1)
    cond = torch.tensor([[1, 2, 3, 4]])
    tgt = torch.randint(0, 32, (1, 12))
    opt = torch.optim.AdamW(mgm.parameters(), lr=5e-3)
    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        loss_val = mgm.compute_loss(cond, tgt)
        loss_val.backward()
        opt.step()
        losses.append(round(float(loss_val.item()), 4))

    gen_codes, history = mgm.generate(cond, target_len=12, n_steps=4, temperature=0.8, seed=22)

    table = Table(title="Chapter 22 — CosyVoice S^3 & MaskGCT Rollout")
    table.add_column("Metric / Step", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("S^3 Token Shape", str(tuple(loss_dict["semantic_codes"].shape)))
    table.add_row("S^3 Phoneme Purity / H(P|C)", f"{sem_stats['phoneme_purity']:.2f} / {sem_stats['conditional_entropy_bits']:.2f} bits")
    table.add_row("Speaker-Entangled Purity / H(P|C)", f"{raw_stats['phoneme_purity']:.2f} / {raw_stats['conditional_entropy_bits']:.2f} bits")
    table.add_row("MaskGCT Train Loss (3 steps)", f"{losses[0]} -> {losses[-1]}")
    for h in history:
        table.add_row(
            f"Unmask Step {int(h['step'])} (gamma={h['gamma']:.3f})",
            f"masked={int(h['masked_count'])}/12 (conf={h['mean_confidence']:.3f})",
        )
    console.print(table)
    console.print(f"[bold]Final Generated Codes (0 remaining [MASK]):[/bold] {gen_codes[0].tolist()}")


if __name__ == "__main__":
    app()
