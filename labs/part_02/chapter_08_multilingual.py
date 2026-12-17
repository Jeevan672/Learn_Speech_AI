#!/usr/bin/env python3
"""Chapter 8 Lab — Multilingual ASR, Checkpoint Audits, Acoustic LID, and EN/HI/TE Code-Switching.

Run offline demo:
    uv run python labs/part_02/chapter_08_multilingual.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase2_asr.multilingual import (
    CHECKPOINT_LANGUAGE_SUPPORT,
    CosinePrototypeLID,
    compute_code_switch_metrics,
    detect_script_segments,
    mixed_script_cer,
    romanize_indic_text,
    verify_checkpoint_languages,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run EN/HI/TE audit, LID, and code-switching demo")] = True,
) -> None:
    """Audit published checkpoint coverage, run acoustic LID, and score Indic code-switching."""
    if not demo:
        raise typer.Exit()

    audit_table = Table(title="Chapter 8 — Checkpoint Coverage Audit (Required: en, hi, te)")
    audit_table.add_column("Checkpoint", style="cyan")
    audit_table.add_column("Covered", style="green")
    audit_table.add_column("Missing", style="red")
    audit_table.add_column("Status", style="white")
    for ckpt in CHECKPOINT_LANGUAGE_SUPPORT:
        res = verify_checkpoint_languages(ckpt, ("en", "hi", "te"))
        audit_table.add_row(
            ckpt,
            ", ".join(res["covered"]) or "none",
            ", ".join(res["missing"]) or "none",
            "PASS" if res["all_covered"] else "GAP DETECTED",
        )
    console.print(audit_table)

    rng = np.random.default_rng(1)
    embs = np.vstack([
        rng.normal([2.5, 0, 0], 0.12, (6, 3)),
        rng.normal([0, 2.5, 0], 0.12, (6, 3)),
        rng.normal([0, 0, 2.5], 0.12, (6, 3)),
    ])
    lid = CosinePrototypeLID()
    lid.fit(embs, ["en"] * 6 + ["hi"] * 6 + ["te"] * 6)
    preds = lid.predict(np.eye(3) * 2.5)

    sample = "meeting start అయింది let us go"
    spans = detect_script_segments(sample)
    cs = compute_code_switch_metrics(sample)
    cer = mixed_script_cer("नमस्ते తెలుగు", "नमस्ते తెలుగు")

    cs_table = Table(title="Acoustic LID & Indic Code-Switching Analysis")
    cs_table.add_column("Metric", style="cyan")
    cs_table.add_column("Value", style="white")
    cs_table.add_row("CosinePrototypeLID predictions", str(preds))
    cs_table.add_row("Mixed utterance", sample)
    cs_table.add_row("Script segments", str([(s.script, s.text) for s in spans]))
    cs_table.add_row("Code-Mixing Index (CMI) / switches", f"CMI={cs['cmi']}% | switches={cs['switch_points']}")
    cs_table.add_row("Transliteration preview", romanize_indic_text("नमस्ते తెలుగు"))
    cs_table.add_row("NFC Native vs Romanized CER", f"{cer['native_cer']:.2f} vs {cer['romanized_cer']:.2f}")
    console.print(cs_table)


if __name__ == "__main__":
    app()
