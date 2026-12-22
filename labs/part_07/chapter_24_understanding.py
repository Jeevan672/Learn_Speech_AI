#!/usr/bin/env python3
"""Chapter 24 Lab — Speech Understanding: AST, CLAP, Joint SLU, Emotion & Event Localization.

Run offline demo:
    uv run python labs/part_07/chapter_24_understanding.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase7_understanding import (
    AudioEventSpan,
    DualEncoderCLAP,
    EmotionParalinguisticHead,
    JointSLUHead,
    TinyAudioSpectrogramTransformer,
    clap_contrastive_loss,
    event_detection_f1,
    temporal_event_localization,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run AST, CLAP, SLU, emotion, and SED localization demo")] = True,
) -> None:
    """Demonstrate multi-task audio understanding models and Ch. 24 numerical hand-traces."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(24)
    ast = TinyAudioSpectrogramTransformer(n_mels=64, patch_f=16, patch_t=10, d_model=32, num_classes=6)
    ast_out = ast(torch.randn(2, 64, 100))

    a_hand = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
    t_hand = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    clap_loss_hand, _ = clap_contrastive_loss(a_hand, t_hand, logit_scale=2.0)

    clap = DualEncoderCLAP(audio_dim=32, text_vocab_size=64, embed_dim=16)
    clap_out = clap(torch.randn(4, 12, 32), torch.randint(1, 64, (4, 6)))

    slu = JointSLUHead(d_model=32, num_intents=5, num_slots=9)
    slu_out = slu(torch.randn(2, 15, 32))
    emo = EmotionParalinguisticHead(d_model=32, num_emotions=4)
    emo_out = emo(torch.randn(2, 15, 32))

    probs = np.array(
        [
            [0.10, 0.05],
            [0.55, 0.10],
            [0.80, 0.20],
            [0.40, 0.60],
            [0.42, 0.85],
            [0.20, 0.70],
            [0.10, 0.25],
            [0.60, 0.10],
        ]
    )
    spans = temporal_event_localization(
        probs, ["siren", "speech"], frame_step_ms=20.0, on_threshold=0.5, off_threshold=0.35, min_duration_ms=40.0
    )
    ref = [
        AudioEventSpan("siren", 0.02, 0.10, 0.9),
        AudioEventSpan("speech", 0.06, 0.12, 0.9),
        AudioEventSpan("dog", 0.20, 0.30, 0.8),
    ]
    sed_metrics = event_detection_f1(ref, spans, min_iou=0.5)

    table = Table(title="Chapter 24 — Speech Understanding & Audio Intelligence")
    table.add_column("Component / Check", style="cyan")
    table.add_column("Measured Output", style="white")
    table.add_row("AST Logits / Patch Tokens", f"{tuple(ast_out['logits'].shape)} / {tuple(ast_out['patch_tokens'].shape)}")
    table.add_row("CLAP 2x2 Hand-Trace Loss", f"{clap_loss_hand.item():.4f} (expected 0.2987)")
    table.add_row("CLAP 4x4 Random Batch Loss", f"{clap_out['loss'].item():.4f}")
    table.add_row("SLU Intent / BIO Slot Shapes", f"{tuple(slu_out['intent_logits'].shape)} / {tuple(slu_out['slot_logits'].shape)}")
    table.add_row("Emotion / VAD Shapes", f"{tuple(emo_out['emotion_logits'].shape)} / {tuple(emo_out['vad_scores'].shape)}")
    table.add_row("Localized Spans (hysteresis)", str([(s.label, s.start_sec, s.end_sec) for s in spans]))
    table.add_row("SED IoU>=0.5 P / R / F1", f"{sed_metrics['precision']:.4f} / {sed_metrics['recall']:.4f} / {sed_metrics['f1']:.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
