#!/usr/bin/env python3
"""Chapter 27 Lab — Semantic Turn-Taking (VAP), Barge-In FSM & Speculative Tool Scheduling.

Run offline demo:
    uv run python labs/part_08/chapter_27_turn_taking.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase8_agents import (
    SpeculativeToolScheduler,
    TurnTakingStateMachine,
    VoiceActivityProjector,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run causal VAP, turn-taking FSM, and tool scheduler demo")] = True,
) -> None:
    """Verify causal Voice Activity Projection, backchannel vs barge-in handling, and speculative tools."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(27)
    vap = VoiceActivityProjector(d_model=16, n_heads=2, num_layers=1, n_horizons=4).eval()
    x1 = torch.randn(1, 10, 16)
    x2 = x1.clone()
    x2[:, 6:, :] += 25.0
    with torch.no_grad():
        o1 = vap(x1)
        o2 = vap(x2)
    leak = float((o1["p_eot"][:, :6] - o2["p_eot"][:, :6]).abs().max().item())

    fsm = TurnTakingStateMachine()
    t = 0.0
    for _ in range(6):
        fsm.step(t, 50.0, user_speaking=True, p_eot=0.1)
        t += 50.0
    for _ in range(10):
        fsm.step(t, 50.0, user_speaking=False, p_eot=0.85)
        t += 50.0
    fsm.mark_agent_speaking(t)
    t_old = fsm.turn_id
    for _ in range(7):
        fsm.step(t, 50.0, user_speaking=True, p_eot=0.1)
        t += 50.0
    stale_ok = fsm.accept_chunk(t_old)

    sched = SpeculativeToolScheduler().compare()

    table = Table(title="Chapter 27 — Turn-Taking, VAP & Barge-In")
    table.add_column("Check / Metric", style="cyan")
    table.add_column("Measured Value", style="white")
    table.add_row("VAP Future Leakage (t < 6)", f"{leak:.2e}")
    table.add_row("VAP Output Shapes", f"p_eot={tuple(o1['p_eot'].shape)}, bins={tuple(o1['user_future_probs'].shape)}")
    table.add_row("FSM Post-Barge-In State", f"{fsm.state.value} (turn_id {t_old} -> {fsm.turn_id})")
    table.add_row("Stale Turn-1 Chunk Accepted?", str(stale_ok))
    table.add_row("Serial vs. Speculative Tool TTFB", f"{sched['serial_ttfb_ms']:.0f} ms -> {sched['speculative_first_audio_ms']:.0f} ms (saves {sched['perceived_ttfb_saved_ms']:.0f} ms)")
    console.print(table)


if __name__ == "__main__":
    app()
