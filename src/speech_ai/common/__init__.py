"""Shared device, audio I/O, evaluation metrics, and citation helpers."""

from speech_ai.common.audio_io import (
    WaveformStats,
    add_awgn,
    generate_chirp,
    generate_formant_vowel,
    generate_multitone,
    generate_sine,
    inspect_waveform,
    load_audio,
    pcm_quantize,
    save_wav,
)
from speech_ai.common.citations import citations_for_chapter, format_citation, load_citations
from speech_ai.common.device import device_report, run_with_cpu_fallback, select_device
from speech_ai.common.metrics import (
    character_error_counts,
    character_error_rate,
    corpus_character_error_rate,
    corpus_word_error_rate,
    latency_percentiles,
    real_time_factor,
    signal_to_noise_ratio,
    word_error_counts,
    word_error_rate,
)

__all__ = [
    "WaveformStats",
    "add_awgn",
    "citations_for_chapter",
    "corpus_character_error_rate",
    "corpus_word_error_rate",
    "device_report",
    "format_citation",
    "generate_chirp",
    "generate_formant_vowel",
    "generate_multitone",
    "generate_sine",
    "inspect_waveform",
    "latency_percentiles",
    "load_audio",
    "load_citations",
    "pcm_quantize",
    "real_time_factor",
    "run_with_cpu_fallback",
    "save_wav",
    "select_device",
    "signal_to_noise_ratio",
    "word_error_counts",
    "word_error_rate",
    "character_error_counts",
    "character_error_rate",
]
