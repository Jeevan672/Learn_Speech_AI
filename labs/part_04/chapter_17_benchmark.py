#!/usr/bin/env python3
"""Chapter 17 Lab — ASR/TTS Benchmarking: Per-Language WER/CER, MCD, Paired Bootstrap CI & RTF.

Run offline demo:
    uv run python labs/part_04/chapter_17_benchmark.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import add_awgn, generate_formant_vowel
from speech_ai.phase4_prod.benchmark import (
    benchmark_audio_pipeline,
    compute_objective_quality_proxy,
    generate_benchmark_summary,
    paired_bootstrap_eval,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run multilingual ASR/TTS evaluation dashboard")] = True,
) -> None:
    """Demonstrate per-language WER/CER slicing, paired bootstrap CI, MCD quality, and RTF percentiles."""
    if not demo:
        raise typer.Exit()

    refs = ["learn speech ai", "नमस्ते भारत", "తెలుగు వాయిస్ మోడల్", "zero shot voice"]
    hyps_base = ["learn speak ai", "नमस्ते भार", "తెలుగు వాయిస్ మోడల్", "zero shot voice"]
    hyps_cand = ["learn speech ai", "नमस्ते भारत", "తెలుగు వాయిస్ మోడల్", "zero shot voice"]

    boot = paired_bootstrap_eval(refs, hyps_base, hyps_cand, metric="cer", num_resamples=300, seed=42)
    clean = generate_formant_vowel(140.0, duration_sec=0.45, sample_rate=16000)
    degraded = add_awgn(clean, snr_db=14.0, rng=np.random.default_rng(7))
    tts_q = compute_objective_quality_proxy(clean, degraded, sample_rate=16000)
    perf = benchmark_audio_pipeline(lambda x: np.abs(x).mean(), [clean, degraded] * 4, sample_rate=16000, warmup=1)

    records = [
        {"lang": "en", "ref": "learn speech ai", "hyp": "learn speech ai"},
        {"lang": "hi", "ref": "नमस्ते भारत", "hyp": "नमस्ते भारत"},
        {"lang": "te", "ref": "తెలుగు వాయిస్ మోడల్", "hyp": "తెలుగు వాయిస మోడల్"},
    ]
    summary = generate_benchmark_summary(records, tts_metrics=tts_q, system_perf=perf)

    table = Table(title="Chapter 17 — Multilingual ASR Slice Summary (EN / HI / TE)")
    table.add_column("Language", style="cyan")
    table.add_column("Utterances", justify="right")
    table.add_column("WER", justify="right")
    table.add_column("CER", justify="right")
    by_lang = summary["asr_by_language"]  # type: ignore[assignment]
    for lang, vals in by_lang.items():
        table.add_row(lang, str(vals["count"]), f"{vals['wer']:.4f}", f"{vals['cer']:.4f}")
    console.print(table)
    console.print("[bold]Paired Bootstrap CER Delta:[/bold]", boot)
    console.print("[bold]TTS Quality + Latency SLA:[/bold]", {"tts": tts_q, "perf": perf})


if __name__ == "__main__":
    app()
