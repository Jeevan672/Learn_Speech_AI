#!/usr/bin/env python3
"""Chapter 6 Lab — Self-Supervised Speech Encoders (Wav2Vec 2.0, HuBERT, XLS-R).

Run offline demo:
    uv run python labs/part_02/chapter_06_ssl.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import generate_formant_vowel
from speech_ai.phase2_asr.ssl_features import (
    TinySSLEncoder,
    compute_mask_indices,
    fit_kmeans_units,
    gumbel_vector_quantizer,
    hubert_masked_ce_loss,
    infonce_contrastive_loss,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run raw-audio SSL, InfoNCE, and HuBERT k-means demo")] = True,
) -> None:
    """Demonstrate 320x conv tokenization, Gumbel product quantization, InfoNCE, and HuBERT clustering."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(0)
    vowel = generate_formant_vowel(f0_hz=125.0, duration_sec=1.0, sample_rate=16000)
    wav = torch.from_numpy(vowel)[None, :]  # (1, 16000)
    ssl = TinySSLEncoder(hidden_dim=64, n_heads=4, num_layers=3, num_units=16)

    with torch.no_grad():
        base_out = ssl(wav, return_all_layers=True)
    t_frames = base_out["cnn_features"].shape[1]
    mask = compute_mask_indices(1, t_frames, mask_prob=0.10, mask_length=5, rng=np.random.default_rng(7))
    masked_out = ssl(wav, mask_indices=mask, return_all_layers=True)

    _, _, div_loss = gumbel_vector_quantizer(torch.randn(16, 2 * 32), num_groups=2, num_vars=32)
    pos = torch.randn(8, 64)
    neg = torch.randn(8, 12, 64)
    nce_match = infonce_contrastive_loss(pos, pos, neg)
    nce_rand = infonce_contrastive_loss(torch.randn(8, 64), pos, neg)

    _, cluster_labels = fit_kmeans_units(base_out["last_hidden_state"][0].detach().numpy(), num_clusters=8, seed=0)
    tgt_units = torch.from_numpy(cluster_labels)[None, :]
    hubert_loss = hubert_masked_ce_loss(masked_out["unit_logits"], tgt_units, mask)

    table = Table(title="Chapter 6 — Wav2Vec 2.0 & HuBERT SSL Summary")
    table.add_column("Metric / Stage", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("CNN total waveform stride", f"{ssl.feature_encoder.total_stride}x (16000 -> {t_frames} frames @ 50Hz)")
    table.add_row("Masked frames fraction", f"{int(mask.sum().item())} / {t_frames}")
    table.add_row("Extracted Transformer layers", str(len(masked_out["layer_states"])))
    table.add_row("Gumbel codebook diversity loss", f"{float(div_loss.item()):.4f}")
    table.add_row("InfoNCE (matched vs random)", f"{float(nce_match.item()):.4f} vs {float(nce_rand.item()):.4f}")
    table.add_row("HuBERT k-means masked CE loss", f"{float(hubert_loss.item()):.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
