"""Part V: Consolidated English (en), Hindi (hi), and Telugu (te) Speech AI track modules."""

from speech_ai.phase5_indic.code_switching import (
    TaggedWord,
    analyze_bilingual_utterance,
    tag_codeswitched_tokens,
)
from speech_ai.phase5_indic.datasets_catalog import (
    INDIC_DATASETS,
    SpeechDatasetSpec,
    build_fleurs_load_kwargs,
    try_stream_fleurs_sample,
)
from speech_ai.phase5_indic.language_registry import (
    INDIC_TRACK_LANGUAGES,
    LanguageProfile,
    audit_all_checkpoints,
    get_language_profile,
)
from speech_ai.phase5_indic.scripts_translit import (
    inspect_unicode_normalization,
    split_indic_aksharas,
    transliterate_with_backend,
)

__all__ = [
    "INDIC_DATASETS",
    "INDIC_TRACK_LANGUAGES",
    "LanguageProfile",
    "SpeechDatasetSpec",
    "TaggedWord",
    "analyze_bilingual_utterance",
    "audit_all_checkpoints",
    "build_fleurs_load_kwargs",
    "get_language_profile",
    "inspect_unicode_normalization",
    "split_indic_aksharas",
    "tag_codeswitched_tokens",
    "transliterate_with_backend",
    "try_stream_fleurs_sample",
]
