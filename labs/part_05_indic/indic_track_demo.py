#!/usr/bin/env python3
"""Part V Lab — Consolidated English (en), Hindi (hi), and Telugu (te) Indic Speech AI Track.

Run offline demo:
    uv run python labs/part_05_indic/indic_track_demo.py --demo
"""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase5_indic import (
    INDIC_DATASETS,
    analyze_bilingual_utterance,
    audit_all_checkpoints,
    inspect_unicode_normalization,
    split_indic_aksharas,
    transliterate_with_backend,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run EN/HI/TE Unicode, code-switch, dataset & checkpoint audit")] = True,
) -> None:
    """Demonstrate Unicode Composition Exclusions, akṣara segmentation, te-en/hi-en CMI, and checkpoint audits."""
    if not demo:
        raise typer.Exit()

    u_hi = inspect_unicode_normalization("\u0958")
    u_te = inspect_unicode_normalization("కై")
    console.print(f"[bold]Devanagari U+0958 Composition Exclusion:[/bold] {u_hi}")
    console.print(f"[bold]Telugu కై NFC vs NFD:[/bold] {u_te}")
    console.print(f"[bold]Akṣaras ('తెలుగు' / 'నమస్కారం' / 'नमस्ते'):[/bold] {split_indic_aksharas('తెలుగు')} | {split_indic_aksharas('నమస్కారం')} | {split_indic_aksharas('नमस्ते')}")

    te_mix = analyze_bilingual_utterance("ఈ audio చాలా clear గా ఉంది")
    tenglish = analyze_bilingual_utterance("nenu audio record chestunnanu")
    console.print("[bold]Native te-en CMI:[/bold]", te_mix["native_script_metrics"], "Tags:", te_mix["word_tags"])
    console.print("[bold]Romanized Tenglish Tags:[/bold]", tenglish["word_tags"], "CMI:", tenglish["word_cmi_including_romanized"])
    console.print("[bold]Transliterate Telugu:[/bold]", transliterate_with_backend("నమస్కారం తెలుగు", lang="te"))

    ckpt_table = Table(title="Part V — Checkpoint EN / HI / TE Manifest Audits")
    ckpt_table.add_column("Checkpoint", style="cyan")
    ckpt_table.add_column("Covered")
    ckpt_table.add_column("Missing", style="red")
    for row in audit_all_checkpoints(("en", "hi", "te")):
        ckpt_table.add_row(str(row["checkpoint"]), ", ".join(row["covered"]), ", ".join(row["missing"]) or "None")  # type: ignore[arg-type]
    console.print(ckpt_table)

    ds_table = Table(title="Part V — Verified Datasets (Mozilla Data Collective, IndicVoices-R, FLEURS)")
    ds_table.add_column("ID", style="cyan")
    ds_table.add_column("Languages")
    ds_table.add_column("Gated")
    ds_table.add_column("URL")
    for spec in INDIC_DATASETS.values():
        ds_table.add_row(spec.dataset_id, ", ".join(spec.languages), str(spec.gated), spec.url)
    console.print(ds_table)


if __name__ == "__main__":
    app()
