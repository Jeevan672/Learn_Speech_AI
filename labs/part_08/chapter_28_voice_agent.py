#!/usr/bin/env python3
"""Chapter 28 Lab — WebRTC/WS/SIP Transport, RFC 3550 Jitter Buffer, Memory & Voice Orchestrator.

Run offline demo:
    uv run python labs/part_08/chapter_28_voice_agent.py --demo
"""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase8_agents import (
    AdaptiveJitterBuffer,
    ConversationMemoryWindow,
    VoiceAgentLatencyBudget,
    VoiceAgentOrchestrator,
    compare_transport_protocols,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run transport, jitter buffer, memory, and live call demo")] = True,
) -> None:
    """Compare audio transports, simulate RFC 3550 jitter, and trace a multi-turn voice call."""
    if not demo:
        raise typer.Exit()

    transports = compare_transport_protocols()
    jb = AdaptiveJitterBuffer()
    for seq, send, arr in [(0, 0, 20), (1, 20, 45), (3, 60, 80), (2, 40, 85)]:
        jb.push(seq, send, arr)
    popped = [jb.pop_next()[0] for _ in range(4)]
    jb.push(1, 20, 120)

    mem = ConversationMemoryWindow("You are a helpful multilingual assistant.", max_tokens=28)
    for i in range(6):
        mem.add_turn("user", f"turn {i} booking details for hyderabad airport pickup")

    m2e = VoiceAgentLatencyBudget().breakdown()
    call = VoiceAgentOrchestrator().simulate_demo_call()

    table = Table(title="Chapter 28 — Live Voice Agent Transport & Orchestration")
    table.add_column("Subsystem / Check", style="cyan")
    table.add_column("Measured Value", style="white")
    for tp in transports:
        table.add_row(str(tp["name"]), f"wire={tp['wire_kbps']} kbps | HOL={tp['head_of_line_blocking']}")
    table.add_row("Jitter Buffer Reordered Pop", f"seqs={popped}, stats={jb.stats()}")
    table.add_row("Memory Compaction (max=28)", f"tokens={mem.current_tokens()}, compacted={mem.compacted_turns}")
    table.add_row("Total Mouth-to-Ear Budget", f"{m2e['total_mouth_to_ear_ms']:.1f} ms (endpoint={m2e['endpoint_wait_ms']:.0f} ms)")
    table.add_row("Demo Call Orchestrator", f"state={call['final_state']}, turn={call['current_turn_id']}, stale_dropped={call['dropped_stale_chunks']}")
    console.print(table)


if __name__ == "__main__":
    app()
