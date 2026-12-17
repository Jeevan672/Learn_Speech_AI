"""Tests for Part III (Chapters 10–15): Pure-Python/PyTorch TTS modules & optional extras."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from speech_ai.phase1_dsp.spectral import stft_from_scratch
from speech_ai.phase3_tts import (
    AffineCouplingFlow,
    CodecLanguageModel,
    ConditionalFlowMatcher,
    GlobalStyleTokens,
    MultiPeriodDiscriminator,
    PhonemeVocabulary,
    ResidualVectorQuantizer,
    SpeakerConditionedDecoder,
    SpeakerEncoder,
    TinyFastSpeech2,
    TinyHiFiGANGenerator,
    TinyNeuralCodec,
    TinyTacotron2,
    TinyVITS,
    TinyVocosHead,
    TinyWaveNet,
    cosine_speaker_similarity,
    english_text_to_phonemes,
    griffin_lim_vocoder,
    hindi_text_to_ipa,
    hindi_word_to_phonemes,
    length_regulate,
    mel_to_linear_stft_approx,
    monotonic_alignment_search,
    multi_resolution_stft_loss,
    multilingual_text_to_phonemes,
    normalize_english_text,
    telugu_text_to_ipa,
    telugu_word_to_phonemes,
    verify_voice_cloning_consent,
)


def test_ch10_normalization_and_english_hindi_telugu_g2p() -> None:
    norm = normalize_english_text("Dr. Rao paid $25 at 98.5% in 16 kHz.")
    assert norm == "doctor rao paid twenty five dollars at ninety eight point five percent in sixteen kilohertz."

    en_p = english_text_to_phonemes("Speech AI model")
    assert "S" in en_p and "IY1" in en_p and len(en_p) >= 6

    # Hindi schwa deletion: 'कमल' drops word-final schwa, 'कमरा' deletes medial open schwa too
    assert hindi_word_to_phonemes("कमल") == ["k", "ə", "m", "ə", "l"]
    assert hindi_word_to_phonemes("कमरा") == ["k", "ə", "m", "r", "ɑː"]
    assert hindi_word_to_phonemes("कमल", apply_schwa_deletion=False)[-1] == "ə"

    # Telugu keeps final short vowels and contrasts short vs long quantities (పలు vs పాలు)
    assert telugu_word_to_phonemes("పలు") == ["p", "a", "l", "u"]
    assert telugu_word_to_phonemes("పాలు") == ["p", "aː", "l", "u"]
    assert telugu_word_to_phonemes("అక్క") == ["a", "k", "k", "a"]

    assert "<sp>" in hindi_text_to_ipa("नमस्ते भारत")
    assert "<sp>" in telugu_text_to_ipa("నమస్కారం తెలుగు")
    mixed = multilingual_text_to_phonemes("meeting అయింది कल")
    assert "<sp>" in mixed and "d̪" in mixed or "dʒ" in mixed or "n" in mixed

    vocab = PhonemeVocabulary()
    ids = vocab.encode(mixed, add_eos=True)
    assert vocab.decode(ids)[-1] == "<eos>"


def test_ch11_tacotron2_location_attention_and_fastspeech2_variance() -> None:
    torch.manual_seed(0)
    tokens = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    target_mel = torch.randn(1, 16, 18)

    taco = TinyTacotron2(vocab_size=24, n_mels=16, d_model=32, prenet_dim=16)
    mel_pre, mel_post, stop_logits, align = taco(tokens, target_mel)
    assert mel_pre.shape == target_mel.shape and mel_post.shape == target_mel.shape
    assert stop_logits.shape == (1, 18)
    assert align.shape == (1, 18, 5)
    # Attention probabilities sum strictly to 1 over text encoder positions
    assert torch.allclose(align.sum(dim=-1), torch.ones(1, 18), atol=1e-5)

    mel_inf, align_inf, stop_probs = taco.infer(tokens, max_steps=12, stop_threshold=0.99)
    assert mel_inf.shape[:2] == (1, 16) and mel_inf.shape[2] <= 12
    assert align_inf.shape[1] == mel_inf.shape[2]
    assert stop_probs.shape == (1, mel_inf.shape[2])

    # FastSpeech 2 length regulator & parallel synthesis
    durs = torch.tensor([[2, 3, 2, 4, 3]])
    reg = length_regulate(torch.randn(1, 5, 16), durs)
    assert reg.shape == (1, int(durs.sum()), 16)

    fs2 = TinyFastSpeech2(vocab_size=24, n_mels=16, d_model=32, n_heads=4)
    out_fast = fs2(tokens, duration_target=durs, duration_control=1.0)
    out_slow = fs2(tokens, duration_control=1.4, pitch_control=1.1, energy_control=0.9)
    assert out_fast["mel"].shape == (1, 16, int(durs.sum()))
    assert out_fast["log_duration"].shape == (1, 5)
    assert out_slow["mel"].shape[:2] == (1, 16)


def test_ch12_griffin_lim_wavenet_hifigan_mpd_and_vocos() -> None:
    sr = 16_000
    t = np.arange(sr // 5, dtype=np.float32) / sr
    wav = 0.4 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    spec = stft_from_scratch(wav, n_fft=256, hop_length=64)
    mag = np.abs(spec)

    wav_gl, hist = griffin_lim_vocoder(mag, n_iter=15, hop_length=64, n_fft=256, return_history=True)
    assert len(hist) == 15 and hist[-1] < hist[0]
    assert wav_gl.ndim == 1 and wav_gl.shape[0] > 0

    mel_approx = mel_to_linear_stft_approx(np.zeros((80, 12), dtype=np.float32), is_log_mel=True)
    assert mel_approx.shape == (257, 12) and float(mel_approx.min()) >= 0.0

    mel = torch.randn(1, 16, 12)
    hifi = TinyHiFiGANGenerator(n_mels=16, upsample_rates=(4, 4, 5), upsample_initial_channel=32)
    fake_wav = hifi(mel)
    assert fake_wav.shape == (1, 1, 12 * 80)

    real_wav = torch.randn_like(fake_wav)
    mpd = MultiPeriodDiscriminator(periods=(2, 3, 5))
    sr_scores, sf_scores = mpd(real_wav, fake_wav)
    assert len(sr_scores) == 3 and len(sf_scores) == 3
    mr_loss = multi_resolution_stft_loss(fake_wav, real_wav, fft_sizes=(64, 128), hop_sizes=(16, 32))
    assert float(mr_loss.detach()) > 0.0 and torch.isfinite(mr_loss)

    wn = TinyWaveNet(n_mels=16, channels=16, n_blocks=3)
    assert wn(real_wav[:, :, :160], mel.repeat_interleave(14, dim=2)[:, :, :160]).shape == (1, 1, 160)

    vocos = TinyVocosHead(n_mels=16, n_fft=160, hop_length=40, channels=24)
    vocos_wav = vocos(mel)
    assert vocos_wav.shape[0] == 1 and vocos_wav.shape[1] == 1 and vocos_wav.shape[2] > 200


def test_ch13_affine_flow_invertibility_mas_monotonicity_and_vits() -> None:
    torch.manual_seed(1)
    flow = AffineCouplingFlow(channels=16, hidden_channels=24)
    with torch.no_grad():
        # Perturb zero-init last conv so flow applies a genuine non-identity transform
        flow.net[-1].weight.normal_(0.0, 0.25)
        flow.net[-1].bias.normal_(0.0, 0.1)
    x = torch.randn(2, 16, 14)
    y, log_det = flow(x, reverse=False)
    x_rec, inv_det = flow(y, reverse=True)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(log_det, -inv_det, atol=1e-5)

    # Diagonal cost clearly prefers phoneme i around its frame band
    log_p = np.full((4, 10), -5.0, dtype=np.float64)
    log_p[0, 0:2] = 0.0
    log_p[1, 2:5] = 0.0
    log_p[2, 5:8] = 0.0
    log_p[3, 8:10] = 0.0
    align = monotonic_alignment_search(log_p)
    assert align.shape == (4, 10)
    assert np.allclose(align.sum(axis=0), np.ones(10))
    assert list(align.sum(axis=1)) == [2.0, 3.0, 3.0, 2.0]

    vits = TinyVITS(vocab_size=20, n_mels=16, latent_channels=16, upsample_rates=(4, 4, 5))
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mel = torch.randn(1, 16, 12)
    out = vits(tokens, mel)
    assert out["alignment"].shape == (1, 4, 12)
    assert torch.allclose(out["durations"].sum(dim=1), torch.tensor([12.0]))
    assert torch.isfinite(out["kl_loss"]) and torch.isfinite(out["dur_loss"])
    wav_inf = vits.infer(tokens, length_scale=1.2)
    assert wav_inf.shape[0] == 1 and wav_inf.shape[2] >= 320


def test_ch14_rvq_codec_lm_and_optimal_transport_flow_matching() -> None:
    torch.manual_seed(2)
    rvq = ResidualVectorQuantizer(n_quantizers=4, codebook_size=32, dim=16)
    assert rvq.bitrate_bps(75.0) == pytest.approx(75.0 * 4.0 * 5.0)

    codec = TinyNeuralCodec(n_quantizers=4, codebook_size=32, dim=16, stride=40)
    wav = torch.randn(2, 1, 320)
    wav_hat, codes, commit_loss = codec(wav)
    assert wav_hat.shape == wav.shape
    assert codes.shape == (2, 4, 8)
    assert commit_loss.requires_grad
    wav_hat.abs().mean().backward()

    lm = CodecLanguageModel(text_vocab=20, code_vocab=32, n_quantizers=4, d_model=32)
    ar_logits = lm.forward_ar(torch.tensor([[1, 2, 3], [4, 5, 6]]), codes[:, 0, :-1])
    assert ar_logits.shape == (2, 7, 32)
    nar_logits = lm.forward_nar_stage(torch.tensor([[1, 2, 3], [4, 5, 6]]), codes, target_stage=2)
    assert nar_logits.shape == (2, 8, 32)

    cfm = ConditionalFlowMatcher(mel_dim=16, cond_dim=32)
    x1 = torch.randn(2, 16, 10)
    cond = torch.randn(2, 32, 10)
    loss = cfm.compute_loss(x1, cond)
    assert torch.isfinite(loss)
    sampled = cfm.sample_ode(cond, n_steps=4, seed=42)
    assert sampled.shape == (2, 16, 10)


def test_ch15_multispeaker_gst_zeroshot_and_consent() -> None:
    with pytest.raises(PermissionError):
        verify_voice_cloning_consent("spk_01", consent_verified=False)
    safe = verify_voice_cloning_consent("spk_01", consent_verified=True, source_language="en", target_language="te")
    assert safe.consent_verified and safe.watermark_enabled

    spk_enc = SpeakerEncoder(n_mels=16, channels=24, spk_dim=32).eval()
    gst = GlobalStyleTokens(n_mels=16, d_style=32, n_tokens=6, n_heads=4).eval()
    dec = SpeakerConditionedDecoder(vocab_size=24, d_model=32, n_mels=16).eval()

    mel_a = torch.randn(1, 16, 20)
    with torch.no_grad():
        emb_a = spk_enc(mel_a)
        assert torch.allclose(torch.linalg.norm(emb_a, dim=-1), torch.ones(1), atol=1e-5)
        assert float(cosine_speaker_similarity(emb_a, emb_a)) == pytest.approx(1.0, abs=1e-5)

        style_emb, weights = gst(mel_a)
        assert style_emb.shape == (1, 32)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(1), atol=1e-5)
        mixed_style = gst.mix_styles(torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
        assert mixed_style.shape == (1, 32)

        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        mel_out = dec(tokens, emb_a, style_emb)
        assert mel_out.shape == (1, 16, 5)


def test_optional_tts_extras_if_installed() -> None:
    einops = pytest.importorskip("einops")
    x = torch.randn(2, 8, 4)
    y = einops.rearrange(x, "b c t -> b t c")
    assert y.shape == (2, 4, 8)
