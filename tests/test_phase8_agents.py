"""Tests for Part VIII (Chapters 27-28): Turn-Taking, VAP, Barge-In, Jitter Buffer & Orchestrator."""

from __future__ import annotations

import pytest
import torch

from speech_ai.phase8_agents import (
    AdaptiveJitterBuffer,
    AgentState,
    ConversationMemoryWindow,
    SpeculativeToolScheduler,
    TurnTakingStateMachine,
    VoiceActivityProjector,
    VoiceAgentLatencyBudget,
    VoiceAgentOrchestrator,
    compare_transport_protocols,
)


def test_ch27_vap_causality_turn_fsm_and_speculative_tools() -> None:
    torch.manual_seed(27)
    vap = VoiceActivityProjector(d_model=16, n_heads=2, num_layers=1, n_horizons=4).eval()
    x1 = torch.randn(1, 10, 16)
    x2 = x1.clone()
    x2[:, 6:, :] += 30.0
    with torch.no_grad():
        o1 = vap(x1)
        o2 = vap(x2)
    assert o1["p_eot"].shape == (1, 10)
    assert torch.allclose(o1["p_eot"][:, :6], o2["p_eot"][:, :6], atol=1e-6)
    assert torch.allclose(o1["user_future_probs"][:, :6, :], o2["user_future_probs"][:, :6, :], atol=1e-6)

    # Low p_eot extends hold pause cleanly (does not commit at 400 ms)
    fsm_hold = TurnTakingStateMachine(min_silence_ms=350.0, hold_extension_ms=450.0, eot_threshold=0.65)
    for k in range(4):
        fsm_hold.step(k * 50.0, 50.0, user_speaking=True, p_eot=0.1)
    for k in range(8):
        fsm_hold.step(200.0 + k * 50.0, 50.0, user_speaking=False, p_eot=0.2)
    assert fsm_hold.state == AgentState.HOLD_PAUSE

    # High p_eot commits at 350 ms; backchannel ignored; sustained barge-in increments turn_id
    fsm = TurnTakingStateMachine()
    for k in range(4):
        fsm.step(k * 50.0, 50.0, user_speaking=True, p_eot=0.1)
    for k in range(8):
        fsm.step(200.0 + k * 50.0, 50.0, user_speaking=False, p_eot=0.9)
    assert fsm.state == AgentState.ENDPOINT_COMMIT
    fsm.mark_agent_thinking(600.0)
    fsm.mark_agent_speaking(700.0)
    t1 = fsm.turn_id
    # 150 ms backchannel -> remains AGENT_SPEAKING on turn 1
    for k in range(3):
        fsm.step(750.0 + k * 50.0, 50.0, user_speaking=True, p_eot=0.1)
    ev_bc = fsm.step(900.0, 50.0, user_speaking=False, p_eot=0.1)
    assert ev_bc is not None and ev_bc.action == "ignore_backchannel"
    assert fsm.state == AgentState.AGENT_SPEAKING and fsm.turn_id == t1

    # 300 ms barge-in -> INTERRUPTED, turn_id incremented, stale chunk rejected
    for k in range(6):
        fsm.step(1000.0 + k * 50.0, 50.0, user_speaking=True, p_eot=0.1)
    assert fsm.state == AgentState.INTERRUPTED
    assert fsm.turn_id == t1 + 1
    assert fsm.accept_chunk(t1) is False
    assert fsm.accept_chunk(t1 + 1) is True

    sched = SpeculativeToolScheduler().compare()
    assert sched["serial_ttfb_ms"] == pytest.approx(810.0)
    assert sched["speculative_first_audio_ms"] == pytest.approx(260.0)
    assert sched["perceived_ttfb_saved_ms"] == pytest.approx(550.0)


def test_ch28_transports_jitter_buffer_memory_and_orchestrator() -> None:
    transports = compare_transport_protocols()
    assert len(transports) == 3
    assert transports[0]["wire_kbps"] == pytest.approx(40.0)
    assert transports[0]["head_of_line_blocking"] is False
    assert transports[1]["head_of_line_blocking"] is True

    jb = AdaptiveJitterBuffer()
    jb.push(0, 0, 20)
    jb.push(1, 20, 45)
    jb.push(3, 60, 80)
    jb.push(2, 40, 85)
    assert [jb.pop_next()[0] for _ in range(4)] == [0, 1, 2, 3]
    assert jb.stats()["reordered_packets"] == 1
    assert jb.stats()["rfc3550_jitter_ms"] == pytest.approx(2.13, abs=0.01)
    assert jb.push(1, 20, 120) == "late_drop"
    assert jb.stats()["late_drops"] == 1

    # Missing packet yields PLC concealment
    jb_loss = AdaptiveJitterBuffer()
    jb_loss.push(0, 0, 20)
    jb_loss.push(2, 40, 60)
    assert jb_loss.pop_next() == (0, "audio", False)
    assert jb_loss.pop_next() == (1, "<PLC>", True)
    assert jb_loss.stats()["plc_concealments"] == 1

    mem = ConversationMemoryWindow("System prompt rules.", max_tokens=20)
    for i in range(10):
        mem.add_turn("user", f"msg {i} one two three four five six")
    assert mem.compacted_turns > 0
    assert mem.system_prompt == "System prompt rules."

    m2e = VoiceAgentLatencyBudget().breakdown()
    assert m2e["total_mouth_to_ear_ms"] == pytest.approx(825.0)

    call = VoiceAgentOrchestrator().simulate_demo_call()
    assert call["current_turn_id"] == 2
    assert call["stale_accepted"] is False
    assert call["dropped_stale_chunks"] == 1
