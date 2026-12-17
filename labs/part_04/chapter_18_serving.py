#!/usr/bin/env python3
"""Chapter 18 Lab — Cross-Platform INT8 Quantization, Length-Sorted Batching & Service Telemetry.

Run offline demo:
    uv run python labs/part_04/chapter_18_serving.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import torch.nn as nn
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase4_prod.serving import (
    DynamicBatchQueue,
    ProductionInferenceMetrics,
    SpeechServiceRouter,
    check_quantization_backends,
    quantize_model_int8,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run INT8 quantization, batching & telemetry demo")] = True,
) -> None:
    """Demonstrate safe INT8 weight quantization, length-sorted batching, and Prometheus counters."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(18)
    encoder_mlp = nn.Sequential(nn.Linear(80, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64))
    q_model, q_stats = quantize_model_int8(encoder_mlp)

    sample = torch.randn(4, 80)
    with torch.no_grad():
        max_diff = float((encoder_mlp(sample) - q_model(sample)).abs().max().item())

    backends = check_quantization_backends()
    console.print(f"[bold]Host & Quantization Backends:[/bold] {backends}")
    console.print(f"[bold]INT8 Compression Stats:[/bold] {q_stats} (max activation diff={max_diff:.4f})")

    queue = DynamicBatchQueue(max_batch_size=3)
    queue.enqueue("utt_long", torch.randn(140, 40))
    queue.enqueue("utt_short", torch.randn(28, 40))
    queue.enqueue("utt_mid", torch.randn(64, 40))
    ids, batch, lengths = queue.pop_batch()  # type: ignore[misc]

    table = Table(title="Chapter 18 — Length-Bucketed Dynamic Batch Output")
    table.add_column("Order", style="cyan")
    table.add_column("Frame Length", justify="right")
    for uid, t_len in zip(ids, lengths.tolist(), strict=True):
        table.add_row(uid, str(t_len))
    console.print(table)
    console.print(f"Padded batch tensor shape: {tuple(batch.shape)}")

    metrics = ProductionInferenceMetrics()
    router = SpeechServiceRouter(metrics=metrics)
    for n_samp in (8000, 16000, 24000):
        router.transcribe_waveform(n_samp, sample_rate=16000)
    console.print("[bold]Prometheus /metrics Output:[/bold]\n" + metrics.to_prometheus_text())


if __name__ == "__main__":
    app()
