"""Chapter 16: Speaker diarization (embeddings, spectral clustering, DER) and CTC forced alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from speech_ai.phase1_dsp.pipeline import vad_energy_zcr
from speech_ai.phase1_dsp.spectral import log_mel_spectrogram
from speech_ai.phase1_dsp.waveforms import autocorrelation_f0
from speech_ai.phase2_asr.streaming import AlignmentSegment, ctc_forced_align
from speech_ai.phase3_tts.multispeaker import SpeakerEncoder


@dataclass(frozen=True)
class DiarizationTurn:
    """Contiguous single-speaker time interval produced by diarization."""

    start_sec: float
    end_sec: float
    speaker_id: str
    confidence: float


@dataclass(frozen=True)
class AlignedWord:
    """Word-level forced alignment annotated with optional speaker attribution."""

    word: str
    start_sec: float
    end_sec: float
    speaker_id: str | None = None
    confidence: float = 1.0


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def extract_segment_speaker_embeddings(
    audio: np.ndarray,
    segments_sec: list[tuple[float, float]],
    sample_rate: int = 16000,
    speaker_encoder: SpeakerEncoder | None = None,
    use_acoustic_stats: bool = True,
) -> np.ndarray:
    """Compute unit-norm segment descriptors ``(K, D)`` for VAD speech segments.

    When ``use_acoustic_stats`` is True (default), extracts a **handcrafted acoustic-feature
    diarization baseline** (log-Mel mean/std + voiced F0 statistics). Note that acoustic
    statistics reflect pitch, microphone, and room acoustics as well as speaker identity and
    are NOT equivalent to pretrained neural embeddings (e.g., ECAPA-TDNN); single-label
    clustering also does not handle overlapping multi-speaker speech. Set
    ``use_acoustic_stats=False`` and pass a trained ``speaker_encoder`` for neural d-vectors.
    """
    if not segments_sec:
        dim = 83 if use_acoustic_stats else 64
        return np.zeros((0, dim), dtype=np.float32)

    x = np.asarray(audio, dtype=np.float32)
    encoder = speaker_encoder
    if not use_acoustic_stats and encoder is None:
        encoder = SpeakerEncoder(n_mels=80, channels=64, spk_dim=64)
        encoder.eval()

    embeddings: list[np.ndarray] = []
    for t0, t1 in segments_sec:
        i0 = max(0, int(round(t0 * sample_rate)))
        i1 = min(len(x), max(i0 + 400, int(round(t1 * sample_rate))))
        chunk = x[i0:i1]
        mel = log_mel_spectrogram(chunk, sample_rate=sample_rate, n_mels=40 if use_acoustic_stats else 80)
        if mel.shape[1] == 0:
            dim = 83 if use_acoustic_stats else 64
            embeddings.append(np.zeros(dim, dtype=np.float32))
            continue

        if use_acoustic_stats:
            mel_mean = mel.mean(axis=1)
            mel_std = mel.std(axis=1)
            f0 = autocorrelation_f0(chunk, sample_rate=sample_rate)
            voiced = f0[f0 > 0.0]
            f0_mean = float(np.mean(voiced)) / 250.0 if voiced.size else 0.0
            f0_std = float(np.std(voiced)) / 80.0 if voiced.size else 0.0
            voiced_frac = float(voiced.size) / max(float(f0.size), 1.0)
            # Concatenate emphasized formant/spectral statistics with normalized pitch stats
            feat = np.concatenate(
                [
                    mel_mean,
                    mel_std,
                    np.array([2.5 * f0_mean, f0_std, voiced_frac], dtype=np.float32),
                ]
            )
            embeddings.append(feat.astype(np.float32))
        else:
            assert encoder is not None
            with torch.no_grad():
                mel_t = torch.from_numpy(mel).unsqueeze(0)
                emb = encoder(mel_t).squeeze(0).cpu().numpy()
            embeddings.append(emb.astype(np.float32))

    return _l2_normalize_rows(np.stack(embeddings, axis=0)).astype(np.float32)


def _kmeans_lloyd(points: np.ndarray, k: int, max_iter: int = 30) -> list[int]:
    """Deterministic farthest-first initialization + k-means clustering."""
    n = points.shape[0]
    if k <= 1 or n <= 1:
        return [0] * n
    k = min(k, n)

    # Farthest-first seed selection for reproducible deterministic clustering
    centers = [points[0].copy()]
    chosen = {0}
    for _ in range(1, k):
        dists = np.min(
            np.stack([np.sum((points - c) ** 2, axis=1) for c in centers], axis=0),
            axis=0,
        )
        for idx in chosen:
            dists[idx] = -1.0
        next_idx = int(np.argmax(dists))
        chosen.add(next_idx)
        centers.append(points[next_idx].copy())
    centroids = np.stack(centers, axis=0)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        dist_mat = np.sum((points[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist_mat, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c_id in range(k):
            members = points[labels == c_id]
            if len(members) > 0:
                centroids[c_id] = members.mean(axis=0)
    return [int(x) for x in labels]


def spectral_diarization_cluster(
    embeddings: np.ndarray,
    num_speakers: int | None = None,
    max_speakers: int = 6,
    eigengap_min_sim: float = 0.992,
) -> list[int]:
    """Cluster speaker embeddings via normalized spectral affinity & eigengap estimation."""
    emb = np.asarray(embeddings, dtype=np.float64)
    n = emb.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    emb_norm = _l2_normalize_rows(emb)
    raw_sim = emb_norm @ emb_norm.T

    # Center-and-threshold cosine similarity matrix (standard diarization refinement)
    affinity = np.clip(raw_sim, 0.0, 1.0)
    np.fill_diagonal(affinity, 0.0)

    if num_speakers is None:
        # Normalized symmetric affinity Laplacian L_sym = I - D^{-1/2} A D^{-1/2}
        deg = np.maximum(affinity.sum(axis=1), 1e-12)
        d_inv_sqrt = 1.0 / np.sqrt(deg)
        l_sym = np.eye(n) - (d_inv_sqrt[:, None] * affinity * d_inv_sqrt[None, :])
        eigvals, eigvecs = np.linalg.eigh(l_sym)
        # First detect whether all segments actually share 1 speaker (very tight cosine block)
        min_pair_sim = float(np.min(raw_sim))
        if min_pair_sim >= eigengap_min_sim:
            k_est = 1
        else:
            upper_k = min(max_speakers, n)
            gaps = np.diff(eigvals[:upper_k])
            k_est = int(np.argmax(gaps)) + 1 if gaps.size > 0 else 1
            k_est = max(1, min(k_est, n))
    else:
        eigvals_unused, eigvecs = np.linalg.eigh(np.eye(n) - affinity / np.maximum(affinity.sum(axis=1, keepdims=True), 1e-12))
        del eigvals_unused
        k_est = max(1, min(int(num_speakers), n))

    if k_est == 1:
        return [0] * n

    # Check direct feature separation vs spectral subspace; spectral rows work best on unit sphere
    spectral_feats = _l2_normalize_rows(eigvecs[:, :k_est])
    labels = _kmeans_lloyd(spectral_feats, k=k_est)

    # Relabel clusters cleanly in chronological order of first appearance (SPK_00, SPK_01, ...)
    remap: dict[int, int] = {}
    ordered: list[int] = []
    for lbl in labels:
        if lbl not in remap:
            remap[lbl] = len(remap)
        ordered.append(remap[lbl])
    return ordered


def diarize_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    num_speakers: int | None = None,
    energy_threshold_db: float = -32.0,
    min_segment_sec: float = 0.15,
    merge_gap_sec: float = 0.25,
    use_acoustic_stats: bool = True,
    speaker_encoder: SpeakerEncoder | None = None,
) -> list[DiarizationTurn]:
    """Run end-to-end VAD -> embedding extraction -> spectral clustering -> turn merging."""
    _, raw_segments = vad_energy_zcr(
        audio,
        sample_rate=sample_rate,
        energy_threshold_db=energy_threshold_db,
    )
    segments = [(t0, t1) for t0, t1 in raw_segments if (t1 - t0) >= min_segment_sec]
    if not segments:
        return []

    embs = extract_segment_speaker_embeddings(
        audio,
        segments_sec=segments,
        sample_rate=sample_rate,
        speaker_encoder=speaker_encoder,
        use_acoustic_stats=use_acoustic_stats,
    )
    cluster_ids = spectral_diarization_cluster(embs, num_speakers=num_speakers)

    turns: list[DiarizationTurn] = []
    for (t0, t1), cid in zip(segments, cluster_ids, strict=True):
        spk = f"SPEAKER_{cid:02d}"
        if turns and turns[-1].speaker_id == spk and (t0 - turns[-1].end_sec) <= merge_gap_sec:
            prev = turns[-1]
            turns[-1] = DiarizationTurn(
                start_sec=round(prev.start_sec, 4),
                end_sec=round(t1, 4),
                speaker_id=spk,
                confidence=round((prev.confidence + 1.0) / 2.0, 4),
            )
        else:
            turns.append(
                DiarizationTurn(
                    start_sec=round(t0, 4),
                    end_sec=round(t1, 4),
                    speaker_id=spk,
                    confidence=1.0,
                )
            )
    return turns


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    merged: list[tuple[float, float]] = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return float(sum(max(0.0, e - s) for s, e in merged))


def compute_der(
    reference_turns: list[DiarizationTurn],
    hypothesis_turns: list[DiarizationTurn],
    step_sec: float = 0.01,
) -> dict[str, object]:
    """Compute Diarization Error Rate (DER = (MISS + FA + SC) / Total_Ref_Speech) with optimal Hungarian speaker mapping."""
    if not reference_turns:
        fa_total = sum(max(0.0, h.end_sec - h.start_sec) for h in hypothesis_turns)
        return {
            "der": 0.0 if fa_total == 0.0 else 1.0,
            "miss_rate": 0.0,
            "false_alarm_rate": 0.0 if fa_total == 0.0 else 1.0,
            "confusion_rate": 0.0,
            "total_ref_sec": 0.0,
            "speaker_mapping": {},
        }

    ref_spks = sorted({t.speaker_id for t in reference_turns})
    hyp_spks = sorted({t.speaker_id for t in hypothesis_turns})

    # Compute exact overlap matrix between every (ref_spk, hyp_spk) pair for Hungarian 1-to-1 matching
    overlap_mat = np.zeros((len(ref_spks), len(hyp_spks)), dtype=np.float64)
    for i, r_id in enumerate(ref_spks):
        r_turns = [t for t in reference_turns if t.speaker_id == r_id]
        for j, h_id in enumerate(hyp_spks):
            h_turns = [t for t in hypothesis_turns if t.speaker_id == h_id]
            ov = sum(
                _interval_overlap(rt.start_sec, rt.end_sec, ht.start_sec, ht.end_sec)
                for rt in r_turns
                for ht in h_turns
            )
            overlap_mat[i, j] = ov

    row_ind, col_ind = linear_sum_assignment(-overlap_mat)
    speaker_mapping = {
        hyp_spks[j]: ref_spks[i]
        for i, j in zip(row_ind, col_ind, strict=True)
        if overlap_mat[i, j] > 0.0
    }

    max_time = max(
        max((t.end_sec for t in reference_turns), default=0.0),
        max((t.end_sec for t in hypothesis_turns), default=0.0),
    )
    n_steps = max(1, int(np.ceil(max_time / step_sec)))

    miss_sec = 0.0
    fa_sec = 0.0
    sc_sec = 0.0
    total_ref_sec = 0.0

    for idx in range(n_steps):
        mid = (idx + 0.5) * step_sec
        r_active = {t.speaker_id for t in reference_turns if t.start_sec <= mid < t.end_sec}
        h_raw = {t.speaker_id for t in hypothesis_turns if t.start_sec <= mid < t.end_sec}
        h_mapped = {speaker_mapping.get(h, f"__UNMAPPED__{h}") for h in h_raw}

        n_r = len(r_active)
        n_h = len(h_mapped)
        total_ref_sec += n_r * step_sec

        if n_r > n_h:
            miss_sec += (n_r - n_h) * step_sec
        elif n_h > n_r:
            fa_sec += (n_h - n_r) * step_sec

        matched = len(r_active & h_mapped)
        sc_sec += max(0, min(n_r, n_h) - matched) * step_sec

    denom = max(total_ref_sec, 1e-9)
    der = (miss_sec + fa_sec + sc_sec) / denom
    return {
        "der": round(float(der), 4),
        "miss_rate": round(float(miss_sec / denom), 4),
        "false_alarm_rate": round(float(fa_sec / denom), 4),
        "confusion_rate": round(float(sc_sec / denom), 4),
        "total_ref_sec": round(float(total_ref_sec), 4),
        "speaker_mapping": speaker_mapping,
    }


def forced_align_words(
    log_probs: torch.Tensor,
    transcript: str,
    vocab: dict[str, int],
    diarization_turns: list[DiarizationTurn] | None = None,
    blank_id: int = 0,
    frame_duration_sec: float = 0.02,
) -> list[AlignedWord]:
    """Align characters via Part II CTC Viterbi backtracking, group into words, and attribute speakers."""
    clean_words = [w for w in transcript.strip().split() if w]
    if not clean_words:
        return []

    char_targets: list[int] = []
    word_char_spans: list[tuple[str, int, int]] = []
    for w in clean_words:
        start_pos = len(char_targets)
        for ch in w:
            tok_id = vocab.get(ch)
            if tok_id is None:
                raise KeyError(f"Character '{ch}' missing from CTC vocab")
            char_targets.append(tok_id)
        word_char_spans.append((w, start_pos, len(char_targets)))

    char_segs: list[AlignmentSegment] = ctc_forced_align(
        log_probs=log_probs,
        targets=char_targets,
        blank_id=blank_id,
        frame_duration_sec=frame_duration_sec,
    )
    if len(char_segs) != len(char_targets):
        raise ValueError(f"Expected {len(char_targets)} aligned segments, got {len(char_segs)}")

    aligned_words: list[AlignedWord] = []
    for w, s_idx, e_idx in word_char_spans:
        sub = char_segs[s_idx:e_idx]
        w_start = min(seg.start_sec for seg in sub)
        w_end = max(seg.end_sec for seg in sub)
        w_conf = float(np.mean([seg.confidence for seg in sub]))
        best_spk: str | None = None
        if diarization_turns:
            best_ov = 0.0
            for turn in diarization_turns:
                ov = _interval_overlap(w_start, w_end, turn.start_sec, turn.end_sec)
                if ov > best_ov:
                    best_ov = ov
                    best_spk = turn.speaker_id
        aligned_words.append(
            AlignedWord(
                word=w,
                start_sec=round(w_start, 4),
                end_sec=round(w_end, 4),
                speaker_id=best_spk,
                confidence=round(w_conf, 4),
            )
        )
    return aligned_words
