"""Part VI (Chapters 21–23): Frontier Speech-LLMs, TDT Transducers & Full-Duplex Dialogue."""

from speech_ai.phase6_frontier.full_duplex import (
    DualStreamTemporalDepthLM,
    DuplexBudget,
    MimiStyleSplitRVQ,
    align_text_audio_delay,
)
from speech_ai.phase6_frontier.semantic_tts import (
    MaskedGenerativeCodecModel,
    SupervisedSemanticTokenizer,
    compute_code_phoneme_separability,
    cosine_mask_schedule,
)
from speech_ai.phase6_frontier.tdt import (
    TDTDecodeResult,
    TDTJointNetwork,
    tdt_greedy_decode,
    tdt_loss_from_scratch,
)

__all__ = [
    "DualStreamTemporalDepthLM",
    "DuplexBudget",
    "MaskedGenerativeCodecModel",
    "MimiStyleSplitRVQ",
    "SupervisedSemanticTokenizer",
    "TDTDecodeResult",
    "TDTJointNetwork",
    "align_text_audio_delay",
    "compute_code_phoneme_separability",
    "cosine_mask_schedule",
    "tdt_greedy_decode",
    "tdt_loss_from_scratch",
]
