"""From-scratch speech evaluation metrics (WER, CER, RTF, SNR, latency percentiles)."""

from __future__ import annotations

import numpy as np


def _levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    """Compute exact edit distance between two token sequences."""
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def word_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return ``(edit_distance, ref_word_count)`` for one utterance."""
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    return _levenshtein_distance(ref_words, hyp_words), len(ref_words)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER = (S + D + I) / N_ref) for one utterance."""
    edits, n_ref = word_error_counts(reference, hypothesis)
    if n_ref == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / float(n_ref)


def corpus_word_error_rate(references: list[str], hypotheses: list[str]) -> float:
    """Compute true corpus-level WER: ``sum(S + D + I) / sum(N_ref)`` across utterances."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have matching length")
    if not references:
        return 0.0
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        edits, n_ref = word_error_counts(ref, hyp)
        total_edits += edits
        total_words += n_ref
    if total_words == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / float(total_words)


def character_error_counts(
    reference: str, hypothesis: str, ignore_spaces: bool = False
) -> tuple[int, int]:
    """Return ``(edit_distance, ref_char_count)`` for one utterance."""
    ref_str = reference.strip()
    hyp_str = hypothesis.strip()
    if ignore_spaces:
        ref_str = ref_str.replace(" ", "")
        hyp_str = hyp_str.replace(" ", "")
    ref_chars = list(ref_str)
    hyp_chars = list(hyp_str)
    return _levenshtein_distance(ref_chars, hyp_chars), len(ref_chars)


def character_error_rate(reference: str, hypothesis: str, ignore_spaces: bool = False) -> float:
    """Compute Character Error Rate (CER), critical for agglutinative scripts (ta, te)."""
    edits, n_ref = character_error_counts(reference, hypothesis, ignore_spaces=ignore_spaces)
    if n_ref == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / float(n_ref)


def corpus_character_error_rate(
    references: list[str], hypotheses: list[str], ignore_spaces: bool = False
) -> float:
    """Compute true corpus-level CER: ``sum(char_edits) / sum(ref_chars)`` across utterances."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have matching length")
    if not references:
        return 0.0
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        edits, n_ref = character_error_counts(ref, hyp, ignore_spaces=ignore_spaces)
        total_edits += edits
        total_chars += n_ref
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / float(total_chars)


def real_time_factor(processing_sec: float, audio_sec: float) -> float:
    """Compute Real-Time Factor (RTF = compute_time / audio_duration; < 1.0 is faster than real time)."""
    if audio_sec <= 0:
        raise ValueError("audio_sec must be positive")
    return float(processing_sec / audio_sec)


def signal_to_noise_ratio(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Compute SNR in dB between clean reference and noisy/reconstructed estimate."""
    c = np.asarray(clean, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    if c.shape != e.shape:
        raise ValueError(f"Shape mismatch: clean {c.shape} vs estimate {e.shape}")
    signal_power = float(np.mean(c**2))
    noise_power = float(np.mean((c - e) ** 2))
    return float(10.0 * np.log10(max(signal_power, 1e-16) / max(noise_power, 1e-16)))


def latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, p99, and mean latency in milliseconds."""
    if not latencies_ms:
        raise ValueError("latencies_ms must not be empty")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }
