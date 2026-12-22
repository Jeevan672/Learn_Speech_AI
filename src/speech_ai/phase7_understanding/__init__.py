"""Part VII: Speech Understanding, Audio-Language Models, S2ST & Voice Conversion (Chapters 24-26)."""

from speech_ai.phase7_understanding.audio_understanding import (
    AudioEventSpan,
    DualEncoderCLAP,
    EmotionParalinguisticHead,
    JointSLUHead,
    TinyAudioSpectrogramTransformer,
    clap_contrastive_loss,
    event_detection_f1,
    temporal_event_localization,
)
from speech_ai.phase7_understanding.s2st_vc import (
    CascadedS2STBudget,
    DiscreteUnitS2ST,
    compute_prosody_preservation,
    knn_voice_conversion,
)
from speech_ai.phase7_understanding.speech_llm import (
    AudioModalityProjector,
    TinyAudioLanguageModel,
    WindowedQFormerProjector,
    audio_llm_token_budget,
)

__all__ = [
    "AudioEventSpan",
    "AudioModalityProjector",
    "CascadedS2STBudget",
    "DiscreteUnitS2ST",
    "DualEncoderCLAP",
    "EmotionParalinguisticHead",
    "JointSLUHead",
    "TinyAudioLanguageModel",
    "TinyAudioSpectrogramTransformer",
    "WindowedQFormerProjector",
    "audio_llm_token_budget",
    "clap_contrastive_loss",
    "compute_prosody_preservation",
    "event_detection_f1",
    "knn_voice_conversion",
    "temporal_event_localization",
]
