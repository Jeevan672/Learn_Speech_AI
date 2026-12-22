"""Part VIII: Real-Time Conversational Voice Agents, Turn-Taking & Transport (Chapters 27-28)."""

from speech_ai.phase8_agents.turn_taking import (
    AgentState,
    SpeculativeToolScheduler,
    TurnEvent,
    TurnTakingStateMachine,
    VoiceActivityProjector,
)
from speech_ai.phase8_agents.voice_agent import (
    AdaptiveJitterBuffer,
    ConversationMemoryWindow,
    TransportProfile,
    VoiceAgentLatencyBudget,
    VoiceAgentOrchestrator,
    compare_transport_protocols,
)

__all__ = [
    "AdaptiveJitterBuffer",
    "AgentState",
    "ConversationMemoryWindow",
    "SpeculativeToolScheduler",
    "TransportProfile",
    "TurnEvent",
    "TurnTakingStateMachine",
    "VoiceActivityProjector",
    "VoiceAgentLatencyBudget",
    "VoiceAgentOrchestrator",
    "compare_transport_protocols",
]
