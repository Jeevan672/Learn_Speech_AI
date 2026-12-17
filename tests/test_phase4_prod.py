"""Tests for Part IV: Diarization, Forced Alignment, Benchmarks, Quantization, Serving, Reproducibility, and Capstone."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from speech_ai.common.audio_io import add_awgn, generate_formant_vowel
from speech_ai.phase4_prod import (
    AblationRun,
    DiarizationTurn,
    DynamicBatchQueue,
    EndToEndVoiceCapstone,
    ExperimentConfig,
    Int8QuantizedLinear,
    ProductionInferenceMetrics,
    SpeechServiceRouter,
    benchmark_audio_pipeline,
    check_quantization_backends,
    compare_ablation_runs,
    compute_der,
    compute_objective_quality_proxy,
    diarize_audio,
    forced_align_words,
    format_ablation_markdown_table,
    generate_benchmark_summary,
    mel_cepstral_distortion,
    paired_bootstrap_eval,
    quantize_model_int8,
    spectral_diarization_cluster,
    verify_reproducibility,
)


def _two_speaker_conversation(sr: int = 16000) -> np.ndarray:
    """Create a clean 2-speaker conversation: SPK_A (115 Hz), silence, SPK_B (235 Hz), silence, SPK_A."""
    spk_a1 = generate_formant_vowel(115.0, formants_hz=(700.0, 1100.0, 2400.0), duration_sec=0.45, sample_rate=sr)
    sil = np.zeros(int(0.35 * sr), dtype=np.float32)
    spk_b = generate_formant_vowel(235.0, formants_hz=(360.0, 2250.0, 2950.0), duration_sec=0.45, sample_rate=sr)
    spk_a2 = generate_formant_vowel(115.0, formants_hz=(700.0, 1100.0, 2400.0), duration_sec=0.45, sample_rate=sr)
    return np.concatenate([spk_a1, sil, spk_b, sil, spk_a2]).astype(np.float32)


def test_diarization_separates_two_speakers_and_merges_turns() -> None:
    audio = _two_speaker_conversation()
    turns = diarize_audio(audio, sample_rate=16000, num_speakers=2)
    assert len(turns) == 3
    assert len({t.speaker_id for t in turns}) == 2
    assert turns[0].speaker_id == turns[2].speaker_id
    assert turns[1].speaker_id != turns[0].speaker_id


def test_spectral_clustering_single_vs_two_clusters() -> None:
    single = np.array([[1.0, 0.0, 0.0], [0.999, 0.02, 0.0], [0.999, -0.02, 0.0]], dtype=np.float32)
    assert spectral_diarization_cluster(single) == [0, 0, 0]

    two = np.array([[1.0, 0.0], [0.99, 0.05], [0.0, 1.0], [0.05, 0.99]], dtype=np.float32)
    labels = spectral_diarization_cluster(two, num_speakers=2)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_compute_der_permutation_invariant_and_error_components() -> None:
    ref = [DiarizationTurn(0.0, 1.0, "Alice", 1.0), DiarizationTurn(1.5, 2.5, "Bob", 1.0)]
    hyp_permuted = [DiarizationTurn(0.0, 1.0, "SPEAKER_01", 1.0), DiarizationTurn(1.5, 2.5, "SPEAKER_00", 1.0)]
    perfect = compute_der(ref, hyp_permuted, step_sec=0.01)
    assert perfect["der"] == pytest.approx(0.0, abs=1e-4)
    assert perfect["speaker_mapping"] == {"SPEAKER_01": "Alice", "SPEAKER_00": "Bob"}

    # Missing second speaker produces exact ~0.50 miss rate
    hyp_missing = [DiarizationTurn(0.0, 1.0, "SPEAKER_01", 1.0)]
    half_miss = compute_der(ref, hyp_missing, step_sec=0.01)
    assert half_miss["miss_rate"] == pytest.approx(0.5, abs=0.02)
    assert half_miss["der"] == pytest.approx(0.5, abs=0.02)


def test_forced_align_words_assigns_timestamps_and_speakers() -> None:
    # Transcript "hi ai": chars h(1), i(2), a(3), i(2), blank=0 across 10 frames
    probs = torch.full((10, 4), 1e-4, dtype=torch.float32)
    targets_seq = [0, 1, 1, 2, 0, 3, 2, 2, 0, 0]
    for t, tok in enumerate(targets_seq):
        probs[t, tok] = 0.99
    log_probs = torch.log(probs / probs.sum(dim=-1, keepdim=True))

    turns = [
        DiarizationTurn(0.0, 0.10, "SPEAKER_00", 1.0),
        DiarizationTurn(0.10, 0.25, "SPEAKER_01", 1.0),
    ]
    words = forced_align_words(
        log_probs=log_probs,
        transcript="hi ai",
        vocab={"h": 1, "i": 2, "a": 3},
        diarization_turns=turns,
        frame_duration_sec=0.02,
    )
    assert [w.word for w in words] == ["hi", "ai"]
    assert words[0].speaker_id == "SPEAKER_00"
    assert words[1].speaker_id == "SPEAKER_01"
    assert words[0].end_sec <= words[1].start_sec + 1e-6


def test_benchmarks_mcd_bootstrap_and_throughput() -> None:
    clean = generate_formant_vowel(140.0, duration_sec=0.4, sample_rate=16000)
    noisy = add_awgn(clean, snr_db=12.0, rng=np.random.default_rng(11))

    mcd_self = mel_cepstral_distortion(clean, clean, sample_rate=16000)
    mcd_noisy = mel_cepstral_distortion(clean, noisy, sample_rate=16000)
    assert mcd_self < 1e-4
    assert mcd_noisy > 1.0

    quality = compute_objective_quality_proxy(clean, noisy, sample_rate=16000)
    assert 1.0 <= quality["heuristic_mos_proxy"] <= 5.0
    assert quality["mcd_db"] > 1.0

    refs = ["one two three", "four five six", "seven eight nine", "ten eleven twelve"]
    hyps_base = ["one won three", "four five six", "seven ate nine", "ten twelve twelve"]
    hyps_cand = ["one two three", "four five six", "seven eight nine", "ten eleven twelve"]
    boot = paired_bootstrap_eval(refs, hyps_base, hyps_cand, metric="wer", num_resamples=200, seed=7)
    assert boot["mean_delta"] < 0.0
    assert boot["p_candidate_better"] > 0.9

    perf = benchmark_audio_pipeline(lambda x: x.mean(), [clean, noisy], sample_rate=16000, warmup=1)
    assert perf["rtf"] < 0.1
    assert perf["p95_ms"] >= perf["p50_ms"]

    summary = generate_benchmark_summary(
        [{"lang": "en", "ref": "speech ai", "hyp": "speech ai"}, {"lang": "te", "ref": "తెలుగు", "hyp": "తెలుగు"}],
        tts_metrics=quality,
        system_perf=perf,
    )
    assert summary["asr_overall"]["wer"] == 0.0
    assert set(summary["asr_by_language"].keys()) == {"en", "te"}

    # Corpus WER vs unweighted utterance-mean WER: 1-word error (100%) + 99-word clean (0%) = 1% corpus WER
    skewed_summary = generate_benchmark_summary(
        [
            {"lang": "en", "ref": "hello", "hyp": "wrong"},
            {"lang": "en", "ref": " ".join(["ok"] * 99), "hyp": " ".join(["ok"] * 99)},
        ]
    )
    assert skewed_summary["asr_overall"]["wer"] == pytest.approx(0.01, abs=1e-4)
    assert skewed_summary["asr_overall"]["utterance_mean_wer"] == pytest.approx(0.5, abs=1e-4)

    # Empty audio must raise ValueError instead of returning a high quality score
    empty = np.zeros(0, dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        mel_cepstral_distortion(empty, clean)
    with pytest.raises(ValueError, match="non-empty"):
        mel_cepstral_distortion(clean, empty)
    with pytest.raises(ValueError, match="non-empty"):
        compute_objective_quality_proxy(empty, empty)


def test_quantization_batching_metrics_and_router() -> None:
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))
    q_model, stats = quantize_model_int8(model)
    assert isinstance(q_model[0], Int8QuantizedLinear)
    assert stats["layers_quantized"] == 2.0
    assert stats["compression_ratio"] > 2.0

    x = torch.randn(4, 32)
    with torch.no_grad():
        fp32_out = model(x)
        int8_out = q_model(x)
    assert torch.allclose(fp32_out, int8_out, atol=0.08)

    backends = check_quantization_backends()
    assert backends["portable_int8_weight_only"] is True

    queue = DynamicBatchQueue(max_batch_size=3)
    queue.enqueue("req-long", torch.ones(9, 4))
    queue.enqueue("req-short", torch.ones(3, 4) * 2.0)
    queue.enqueue("req-mid", torch.ones(6, 4) * 3.0)
    ids, batch, lengths = queue.pop_batch()  # type: ignore[misc]
    assert ids == ["req-short", "req-mid", "req-long"]
    assert batch.shape == (3, 9, 4)
    assert lengths.tolist() == [3, 6, 9]

    metrics = ProductionInferenceMetrics(max_latency_history=5)
    for _ in range(25):
        metrics.record_success(audio_sec=0.1, latency_ms=2.0)
    assert len(metrics.latencies_ms) == 5

    router = SpeechServiceRouter(metrics=metrics)
    assert router.health()["status"] == "ok"
    assert router.health()["mode"] == "scaffold"
    resp = router.transcribe_waveform(num_samples=16000, sample_rate=16000)
    assert resp["mode"] == "scaffold"
    assert resp["duration_sec"] == 1.0
    assert "speech_requests_total 26" in metrics.to_prometheus_text()

    asr_router = SpeechServiceRouter(transcribe_fn=lambda wav, sr: f"len={len(wav)}@{sr}")
    asr_resp = asr_router.transcribe_waveform(waveform=[0.1, -0.1, 0.2], sample_rate=16000)
    assert asr_resp["mode"] == "asr"
    assert asr_resp["transcript"] == "len=3@16000"


def test_optional_fastapi_app() -> None:
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from speech_ai.phase4_prod.serving import create_fastapi_app

    assert fastapi is not None
    client = TestClient(create_fastapi_app())
    assert client.get("/health").status_code == 200


def test_optional_onnxruntime_available() -> None:
    ort = pytest.importorskip("onnxruntime")
    assert ort.__version__


def test_reproducibility_and_capstone() -> None:
    cfg = ExperimentConfig(experiment_name="te_en_lora_ablation", seed=7, lora_rank=8)
    cfg2 = ExperimentConfig.from_json(cfg.to_json())
    assert cfg.config_hash() == cfg2.config_hash()

    r0 = AblationRun("baseline", cfg.config_hash(), wer=0.22, cer=0.09, mcd_db=5.8, rtf=0.25, trainable_params=0)
    r1 = AblationRun("lora-r8", cfg.config_hash(), wer=0.14, cer=0.05, mcd_db=4.9, rtf=0.27, trainable_params=120_000)
    cmp_stats = compare_ablation_runs(r0, r1)
    assert cmp_stats["wer_delta"] < 0.0
    table_md = format_ablation_markdown_table([r0, r1])
    assert "| baseline |" in table_md
    assert "| lora-r8 |" in table_md

    assert verify_reproducibility(lambda: torch.randn(4, 4).numpy(), seed=123)

    capstone = EndToEndVoiceCapstone()
    convo = _two_speaker_conversation()
    trace = capstone.process_turn(convo, response_text="speech ai namaste నమస్కారం")
    assert len(trace.diarization_turns) >= 2
    assert len(trace.response_phonemes) > 5
    assert trace.synthesized_waveform.ndim == 1
    assert trace.synthesized_waveform.size > 0
    assert np.all(np.isfinite(trace.synthesized_waveform))
    assert trace.quantization_stats["compression_ratio"] > 1.0
