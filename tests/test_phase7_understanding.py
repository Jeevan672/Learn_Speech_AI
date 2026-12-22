"""Tests for Part VII (Chapters 24-26): Speech Understanding, Speech-LLMs, S2ST & kNN-VC."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from speech_ai.phase7_understanding import (
    AudioEventSpan,
    AudioModalityProjector,
    CascadedS2STBudget,
    DiscreteUnitS2ST,
    DualEncoderCLAP,
    EmotionParalinguisticHead,
    JointSLUHead,
    TinyAudioLanguageModel,
    TinyAudioSpectrogramTransformer,
    WindowedQFormerProjector,
    audio_llm_token_budget,
    clap_contrastive_loss,
    compute_prosody_preservation,
    event_detection_f1,
    knn_voice_conversion,
    temporal_event_localization,
)


def test_ch24_ast_clap_slu_emotion_and_event_localization() -> None:
    torch.manual_seed(24)
    ast = TinyAudioSpectrogramTransformer(n_mels=64, patch_f=16, patch_t=10, d_model=32, num_classes=6)
    ast_out = ast(torch.randn(2, 64, 100))
    assert ast_out["logits"].shape == (2, 6)
    assert ast_out["patch_tokens"].shape == (2, 40, 32)

    a = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
    t = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    loss, sim = clap_contrastive_loss(a, t, logit_scale=2.0)
    assert sim.shape == (2, 2)
    assert loss.item() == pytest.approx(0.2987, abs=1e-3)

    clap = DualEncoderCLAP(audio_dim=16, text_vocab_size=32, embed_dim=8)
    c_out = clap(torch.randn(3, 5, 16), torch.randint(1, 32, (3, 4)))
    assert c_out["audio_emb"].shape == (3, 8)
    assert torch.isfinite(c_out["loss"])

    slu = JointSLUHead(d_model=16, num_intents=4, num_slots=7)
    s_out = slu(torch.randn(2, 9, 16))
    assert s_out["intent_logits"].shape == (2, 4)
    assert s_out["slot_logits"].shape == (2, 9, 7)
    assert torch.allclose(s_out["attn_weights"].sum(dim=-1), torch.ones(2), atol=1e-5)

    emo = EmotionParalinguisticHead(d_model=16, num_emotions=4)
    e_out = emo(torch.randn(2, 9, 16))
    assert e_out["vad_scores"].shape == (2, 3)
    assert torch.all(e_out["vad_scores"].abs() <= 1.0)

    probs = np.array(
        [
            [0.10, 0.05],
            [0.55, 0.10],
            [0.80, 0.20],
            [0.40, 0.60],
            [0.42, 0.85],
            [0.20, 0.70],
            [0.10, 0.25],
            [0.60, 0.10],
        ]
    )
    spans = temporal_event_localization(
        probs, ["siren", "speech"], frame_step_ms=20.0, on_threshold=0.5, off_threshold=0.35, min_duration_ms=40.0
    )
    assert [(s.label, s.start_sec, s.end_sec) for s in spans] == [
        ("siren", 0.02, 0.10),
        ("speech", 0.06, 0.12),
    ]
    ref = [
        AudioEventSpan("siren", 0.02, 0.10, 0.9),
        AudioEventSpan("speech", 0.06, 0.12, 0.9),
        AudioEventSpan("dog", 0.20, 0.30, 0.8),
    ]
    f1 = event_detection_f1(ref, spans, min_iou=0.5)
    assert f1["precision"] == pytest.approx(1.0)
    assert f1["recall"] == pytest.approx(0.6667, abs=1e-3)
    assert f1["f1"] == pytest.approx(0.8, abs=1e-3)


def test_ch25_projectors_qformer_and_masked_audio_llm() -> None:
    torch.manual_seed(25)
    x = torch.randn(2, 43, 32)
    p_conv = AudioModalityProjector(32, 32, adapter_type="conv_subsample", stride=4)
    p_mlp = AudioModalityProjector(32, 16, adapter_type="mlp")
    assert p_conv(x).shape == (2, 11, 32)
    assert p_mlp(x).shape == (2, 43, 16)

    qf = WindowedQFormerProjector(d_audio=32, d_llm=24, window_frames=10, num_queries=2, n_heads=4)
    assert qf(x).shape == (2, 10, 24)

    lm = TinyAudioLanguageModel(d_audio=32, d_llm=32, vocab_size=64, adapter_type="conv_subsample", stride=4)
    out = lm(x, torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 5)))
    assert int(out["valid_target_tokens"].item()) == 10
    assert out["logits"].shape == (2, 11 + 6 + 5, 64)
    out["loss"].backward()

    b4 = audio_llm_token_budget(30.0, raw_frame_hz=50.0, subsample_factor=4, text_prompt_tokens=24)
    assert b4["subsampled_audio_tokens"] == 375.0
    assert b4["attention_cost_ratio"] == pytest.approx(14.59, abs=0.05)


def test_ch26_s2st_budget_discrete_units_knn_vc_and_prosody() -> None:
    torch.manual_seed(26)
    budget = CascadedS2STBudget()
    assert budget.cascaded_latency_ms == pytest.approx(470.0)
    assert budget.cascaded_compounded_error_rate == pytest.approx(0.2051, abs=1e-4)

    model = DiscreteUnitS2ST(in_dim=16, d_model=16, target_unit_vocab=32, n_heads=2, num_layers=1)
    out = model(torch.randn(2, 10, 16), torch.randint(2, 32, (2, 6)))
    assert out["logits"].shape == (2, 6, 32)
    gen = model.greedy_translate(torch.randn(1, 10, 16), max_units=5)
    assert gen.shape == (1, 5)

    src = np.array([[1.0, 0.0], [0.0, 1.0]])
    pool = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.0, 1.0]])
    res = knn_voice_conversion(src, pool, k=2)
    assert np.allclose(res["converted"], [[0.85, 0.15], [0.05, 0.95]], atol=1e-5)
    assert res["mean_cosine_sim"] == pytest.approx(0.9895, abs=1e-3)

    with pytest.raises(ValueError, match="non-empty"):
        knn_voice_conversion(np.zeros((0, 2)), pool, k=1)

    pros = compute_prosody_preservation(np.array([100.0, 150.0, 200.0, 0.0]), np.array([200.0, 300.0, 400.0, 0.0]))
    assert pros["voiced_frames"] == 3.0
    assert pros["log_f0_pearson_r"] == pytest.approx(1.0, abs=1e-4)
    assert pros["semitone_rmse"] == pytest.approx(12.0, abs=1e-4)
