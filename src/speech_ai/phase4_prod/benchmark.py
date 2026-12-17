"""Chapter 17: ASR & TTS benchmarking (MCD, paired bootstrap CI, RTF, latency percentiles, eval reports)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from speech_ai.common.metrics import (
    character_error_rate,
    latency_percentiles,
    real_time_factor,
    signal_to_noise_ratio,
    word_error_rate,
)
from speech_ai.phase1_dsp.spectral import mfcc_from_scratch


def _dtw_align_cost(seq_a: np.ndarray, seq_b: np.ndarray) -> tuple[float, int]:
    """Symmetric L2 DTW alignment between ``(T_a, K)`` and ``(T_b, K)`` cepstral frames."""
    ta, kb = seq_a.shape[0], seq_b.shape[0]
    if ta == 0 or kb == 0:
        return 0.0, 1
    diff = seq_a[:, None, :] - seq_b[None, :, :]
    frame_dist = np.sqrt(np.sum(diff**2, axis=-1))  # (T_a, T_b)

    dp = np.full((ta + 1, kb + 1), np.inf, dtype=np.float64)
    steps = np.zeros((ta + 1, kb + 1), dtype=np.int64)
    dp[0, 0] = 0.0

    for i in range(1, ta + 1):
        for j in range(1, kb + 1):
            candidates = (
                (dp[i - 1, j - 1], steps[i - 1, j - 1]),
                (dp[i - 1, j], steps[i - 1, j]),
                (dp[i, j - 1], steps[i, j - 1]),
            )
            best_cost, best_len = min(candidates, key=lambda pair: pair[0])
            dp[i, j] = best_cost + frame_dist[i - 1, j - 1]
            steps[i, j] = best_len + 1

    return float(dp[ta, kb]), int(max(steps[ta, kb], 1))


def mel_cepstral_distortion(
    ref_audio: np.ndarray,
    syn_audio: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 13,
    ignore_c0: bool = True,
    use_dtw: bool = True,
) -> float:
    """Compute Mel-Cepstral Distortion (MCD, dB) following Kubichek (1993).

    Converts ``mfcc_from_scratch`` (DCT of ``10*log10(power) = 20*log10(|S|)``) to
    natural-log magnitude cepstra before applying Kubichek's ``(10 * sqrt(2)) / ln(10)``
    scale factor, avoiding an artificial base-10 dB inflation.
    """
    ref_cep = mfcc_from_scratch(ref_audio, sample_rate=sample_rate, n_mfcc=n_mfcc).T
    syn_cep = mfcc_from_scratch(syn_audio, sample_rate=sample_rate, n_mfcc=n_mfcc).T
    start_dim = 1 if ignore_c0 and n_mfcc > 1 else 0
    # Convert 20*log10(|S|) cepstra -> ln(|S|) cepstra: ln(|S|) = (ln(10) / 20) * (20*log10(|S|))
    db_to_ln_mag = math.log(10.0) / 20.0
    ref_sub = ref_cep[:, start_dim:].astype(np.float64) * db_to_ln_mag
    syn_sub = syn_cep[:, start_dim:].astype(np.float64) * db_to_ln_mag

    factor = (10.0 * math.sqrt(2.0)) / math.log(10.0)
    if use_dtw:
        total_dist, path_len = _dtw_align_cost(ref_sub, syn_sub)
        return float(factor * (total_dist / float(path_len)))

    t_min = min(ref_sub.shape[0], syn_sub.shape[0])
    if t_min == 0:
        return 0.0
    frame_l2 = np.sqrt(np.sum((ref_sub[:t_min] - syn_sub[:t_min]) ** 2, axis=1))
    return float(factor * np.mean(frame_l2))


def paired_bootstrap_eval(
    references: list[str],
    hyps_baseline: list[str],
    hyps_candidate: list[str],
    metric: str = "wer",
    num_resamples: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """Bisani & Ney (2004) paired bootstrap significance test for ASR WER or CER comparison."""
    n = len(references)
    if n == 0 or len(hyps_baseline) != n or len(hyps_candidate) != n:
        raise ValueError("references, hyps_baseline, and hyps_candidate must share non-zero length")
    if metric not in {"wer", "cer"}:
        raise ValueError("metric must be 'wer' or 'cer'")

    metric_fn = word_error_rate if metric == "wer" else character_error_rate
    base_scores = np.array([metric_fn(r, a) for r, a in zip(references, hyps_baseline, strict=True)], dtype=np.float64)
    cand_scores = np.array([metric_fn(r, b) for r, b in zip(references, hyps_candidate, strict=True)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    deltas = np.empty(num_resamples, dtype=np.float64)
    for k in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        deltas[k] = float(np.mean(cand_scores[idx] - base_scores[idx]))

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return {
        "metric": metric,
        "baseline_mean": round(float(np.mean(base_scores)), 4),
        "candidate_mean": round(float(np.mean(cand_scores)), 4),
        "mean_delta": round(float(np.mean(deltas)), 4),
        "ci_95": (round(float(ci_low), 4), round(float(ci_high), 4)),
        "p_candidate_better": round(float(np.mean(deltas < 0.0)), 4),
    }


def compute_objective_quality_proxy(
    ref_audio: np.ndarray,
    syn_audio: np.ndarray,
    sample_rate: int = 16000,
) -> dict[str, float]:
    """Compute an educational objective audio quality bundle (MCD + SNR + heuristic proxy).

    Note: True perceptual MOS or UTMOS requires human MOS training labels (Saeki et al., 2022).
    This heuristic proxy score strictly tracks physical distortion for unit testing.
    """
    mcd = mel_cepstral_distortion(ref_audio, syn_audio, sample_rate=sample_rate)
    t_min = min(len(ref_audio), len(syn_audio))
    snr_db = signal_to_noise_ratio(ref_audio[:t_min], syn_audio[:t_min]) if t_min > 0 else 0.0
    proxy_score = float(np.clip(4.6 - 0.14 * mcd + 0.015 * min(max(snr_db, -10.0), 30.0), 1.0, 5.0))
    return {
        "mcd_db": round(mcd, 3),
        "snr_db": round(snr_db, 3),
        "heuristic_mos_proxy": round(proxy_score, 3),
    }


def benchmark_audio_pipeline(
    fn: Callable[[np.ndarray], Any],
    utterances: list[np.ndarray],
    sample_rate: int = 16000,
    warmup: int = 1,
) -> dict[str, float]:
    """Measure wall-clock latency percentiles (p50/p95/p99), RTF, and throughput across audio inputs."""
    if not utterances:
        raise ValueError("utterances must not be empty")

    for i in range(min(warmup, len(utterances))):
        fn(utterances[i])

    latencies_ms: list[float] = []
    total_audio_sec = 0.0
    total_compute_sec = 0.0

    for utt in utterances:
        audio_sec = max(len(utt) / float(sample_rate), 1e-6)
        t0 = time.perf_counter()
        fn(utt)
        elapsed_sec = time.perf_counter() - t0
        total_audio_sec += audio_sec
        total_compute_sec += elapsed_sec
        latencies_ms.append(elapsed_sec * 1000.0)

    stats = latency_percentiles(latencies_ms)
    rtf = real_time_factor(total_compute_sec, total_audio_sec)
    return {
        **{k: round(v, 3) for k, v in stats.items()},
        "total_audio_sec": round(total_audio_sec, 3),
        "total_compute_sec": round(total_compute_sec, 4),
        "rtf": round(rtf, 4),
        "throughput_x_realtime": round(1.0 / max(rtf, 1e-9), 2),
    }


def generate_benchmark_summary(
    asr_records: list[dict[str, str]],
    tts_metrics: dict[str, float] | None = None,
    system_perf: dict[str, float] | None = None,
) -> dict[str, object]:
    """Aggregate per-language WER/CER, TTS quality, and system throughput into an evaluation dashboard dict."""
    by_lang: dict[str, dict[str, float | int]] = {}
    langs = sorted({rec.get("lang", "en") for rec in asr_records})
    for lang in langs:
        sub = [r for r in asr_records if r.get("lang", "en") == lang]
        wers = [word_error_rate(r["ref"], r["hyp"]) for r in sub]
        cers = [character_error_rate(r["ref"], r["hyp"]) for r in sub]
        by_lang[lang] = {
            "count": len(sub),
            "wer": round(float(np.mean(wers)), 4) if wers else 0.0,
            "cer": round(float(np.mean(cers)), 4) if cers else 0.0,
        }

    overall_wer = round(float(np.mean([word_error_rate(r["ref"], r["hyp"]) for r in asr_records])), 4) if asr_records else 0.0
    overall_cer = round(float(np.mean([character_error_rate(r["ref"], r["hyp"]) for r in asr_records])), 4) if asr_records else 0.0

    return {
        "asr_overall": {"wer": overall_wer, "cer": overall_cer, "utterances": len(asr_records)},
        "asr_by_language": by_lang,
        "tts_quality": tts_metrics or {},
        "system_performance": system_perf or {},
    }
