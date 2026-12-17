"""Tests for Part II (Chapters 4–9): HMM/CTC, Whisper AED, SSL, Beam Search/LoRA, Indic/LID, Conformer/RNN-T."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchaudio

from speech_ai.phase2_asr import (
    BigramCharLM,
    BytePairEncoder,
    CharacterTokenizer,
    ChunkedStreamingASR,
    ConformerBlock,
    ConvFeatureEncoder,
    CosinePrototypeLID,
    DiagonalGMM,
    LoRALinear,
    RNNTJointNetwork,
    RNNTPredictor,
    TinyCTCEncoder,
    TinySSLEncoder,
    TinyWhisperTransformer,
    compute_code_switch_metrics,
    compute_mask_indices,
    count_trainable_parameters,
    ctc_collapse,
    ctc_forced_align,
    ctc_greedy_decode,
    ctc_loss_from_scratch,
    ctc_prefix_beam_search,
    detect_script_segments,
    fit_kmeans_units,
    gumbel_vector_quantizer,
    hubert_masked_ce_loss,
    infonce_contrastive_loss,
    inject_lora,
    injected_lora_modules,
    mixed_script_cer,
    rnnt_greedy_decode,
    rnnt_loss_from_scratch,
    romanize_indic_text,
    verify_checkpoint_languages,
    viterbi_hmm_decode,
)


def test_ch4_gmm_viterbi_and_ctc_parity_with_pytorch() -> None:
    # 1. GMM-HMM Viterbi alignment separates 3 distinct acoustic states
    means = np.array([[[0.0, 0.0]], [[3.0, 0.0]], [[0.0, 4.0]]], dtype=np.float64)
    vars_ = np.full((3, 1, 2), 0.25, dtype=np.float64)
    weights = np.ones((3, 1), dtype=np.float64)
    gmm = DiagonalGMM(means=means, vars_=vars_, weights=weights)
    feats = np.vstack([
        np.tile([0.0, 0.0], (4, 1)),
        np.tile([3.0, 0.0], (5, 1)),
        np.tile([0.0, 4.0], (4, 1)),
    ])
    log_emit = gmm.log_emission(feats)
    log_trans = np.log(
        np.array([[0.7, 0.3, 1e-6], [1e-6, 0.7, 0.3], [1e-6, 1e-6, 1.0]], dtype=np.float64)
    )
    log_init = np.log(np.array([0.98, 0.01, 0.01], dtype=np.float64))
    path, score = viterbi_hmm_decode(log_emit, log_trans, log_init)
    assert path == [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]
    assert np.isfinite(score)

    # 2. CTC collapse rules including blank separation for doubled letters
    assert ctc_collapse([0, 2, 2, 0, 1, 0, 1, 1, 0], blank_id=0) == [2, 1, 1]

    # 3. Exact parity between ctc_loss_from_scratch and torch.nn.functional.ctc_loss
    torch.manual_seed(7)
    raw = torch.randn(14, 3, 6, requires_grad=True)
    raw_ref = raw.detach().clone().requires_grad_(True)

    lp = F.log_softmax(raw, dim=-1)
    lp_ref = F.log_softmax(raw_ref, dim=-1)
    targets = torch.tensor([[1, 2, 2, 4], [3, 1, 5, 0], [2, 4, 0, 0]], dtype=torch.long)
    in_lens = torch.tensor([14, 12, 10], dtype=torch.long)
    tgt_lens = torch.tensor([4, 3, 2], dtype=torch.long)

    loss_ours = ctc_loss_from_scratch(lp, targets, in_lens, tgt_lens, blank_id=0, reduction="mean")
    loss_ref = F.ctc_loss(lp_ref, targets, in_lens, tgt_lens, blank=0, reduction="mean", zero_infinity=True)
    assert torch.allclose(loss_ours, loss_ref, atol=1e-5, rtol=1e-5)

    loss_ours.backward()
    loss_ref.backward()
    assert raw.grad is not None and raw_ref.grad is not None
    assert torch.allclose(raw.grad, raw_ref.grad, atol=1e-5, rtol=1e-5)

    model = TinyCTCEncoder(n_mels=16, hidden_dim=32, vocab_size=8)
    out = model(torch.randn(2, 16, 40))
    assert out.shape == (20, 2, 8)
    assert isinstance(ctc_greedy_decode(out[:, 0, :], blank_id=0), list)


def test_ch5_attention_and_tiny_whisper_transformer() -> None:
    torch.manual_seed(0)
    model = TinyWhisperTransformer(n_mels=80, d_model=64, n_heads=4, num_layers=2, vocab_size=32)
    mel = torch.randn(2, 80, 100)
    dec_ids = torch.tensor([[1, 5, 8, 9], [1, 4, 7, 2]], dtype=torch.long)
    logits, cross_w = model(mel, dec_ids)
    assert logits.shape == (2, 4, 32)
    assert cross_w.shape == (2, 4, 4, 50)
    # Cross-attention weights over acoustic frames must form proper distributions
    assert torch.allclose(cross_w.sum(dim=-1), torch.ones(2, 4, 4), atol=1e-5)

    gen, gen_attn = model.greedy_generate(mel[:1], bos_id=1, eos_id=2, max_steps=6)
    assert gen[0] == 1 and 2 <= len(gen) <= 7
    assert gen_attn.shape[-1] == 50


def test_ch6_ssl_conv_quantizer_infonce_and_hubert_kmeans() -> None:
    torch.manual_seed(11)
    # 1. Exact 320x stride downsample matching 50 Hz @ 16 kHz
    conv = ConvFeatureEncoder(hidden_dim=32)
    assert conv.total_stride == 320
    wav = torch.randn(2, 16000)  # 1.0 sec
    feats = conv(wav)
    # 16000 through strides (5,2,2,2,2,2,2) valid conv yields ~49 frames
    assert feats.shape[0] == 2 and feats.shape[2] == 32 and 45 <= feats.shape[1] <= 50

    # 2. Gumbel product quantizer & diversity loss bounds
    q_one_hot, q_soft, div_loss = gumbel_vector_quantizer(torch.randn(16, 2 * 16), num_groups=2, num_vars=16)
    assert q_one_hot.shape == (16, 2, 16)
    assert torch.allclose(q_soft.sum(dim=-1), torch.ones(16, 2), atol=1e-5)
    assert 0.0 <= float(div_loss.item()) <= 1.0

    # 3. InfoNCE loss cleanly rewards matching targets over random distractors
    pos = torch.randn(8, 32)
    neg = torch.randn(8, 5, 32)
    loss_match = infonce_contrastive_loss(pos, pos, neg, temperature=0.1)
    loss_rand = infonce_contrastive_loss(torch.randn(8, 32), pos, neg, temperature=0.1)
    assert loss_match < loss_rand

    # 4. HuBERT k-means + masked-only CE
    rng = np.random.default_rng(42)
    cluster_pts = np.vstack([
        rng.normal(-2.0, 0.1, (20, 8)),
        rng.normal(2.0, 0.1, (20, 8)),
    ]).astype(np.float32)
    centroids, labels = fit_kmeans_units(cluster_pts, num_clusters=2, n_iters=10, seed=0)
    assert centroids.shape == (2, 8)
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1 and labels[0] != labels[20]

    ssl = TinySSLEncoder(hidden_dim=32, n_heads=4, num_layers=2, num_units=8)
    mask = compute_mask_indices(2, 49, mask_prob=0.15, mask_length=5, rng=rng)
    out = ssl(wav, mask_indices=mask, return_all_layers=True)
    assert len(out["layer_states"]) == 2
    ce = hubert_masked_ce_loss(out["unit_logits"], torch.zeros(2, 49, dtype=torch.long), mask)
    assert float(ce.item()) > 0.0


def test_ch7_tokenizers_beam_search_and_lora() -> None:
    # 1. Unicode CharacterTokenizer preserves Indic scripts cleanly
    tok = CharacterTokenizer("cat नमस्ते வணக்கம் తెలుగు")
    ids = tok.encode("cat नमस्ते")
    assert tok.decode(ids) == "cat नमस्ते"

    # 2. From-scratch BPE learns merges and roundtrips text
    bpe = BytePairEncoder()
    bpe.train(["low lower lowest", "newer wider lower", "low low lower"] * 3, target_vocab_size=36)
    assert len(bpe.merges) > 0
    assert bpe.decode(bpe.encode("low lower")) == "low lower"

    # 3. Exact CTC prefix beam search + LM shallow fusion picks correct sequence
    chars = "ab"
    ctok = CharacterTokenizer(chars)
    a_id, b_id = ctok.token_to_id["a"], ctok.token_to_id["b"]
    # Log-probs ambiguous between "ab" and "ba", while LM favors "ab"
    probs = np.full((3, ctok.vocab_size), 1e-4, dtype=np.float64)
    probs[0, a_id] = 0.45
    probs[0, b_id] = 0.45
    probs[1, ctok.blank_id] = 0.80
    probs[2, a_id] = 0.40
    probs[2, b_id] = 0.50
    probs /= probs.sum(axis=-1, keepdims=True)
    lp = np.log(probs)

    lm = BigramCharLM(["ab ab ab ab"] * 10, tokenizer=ctok)
    hyps = ctc_prefix_beam_search(lp, beam_width=6, blank_id=ctok.blank_id, lm_scorer=lm, lm_weight=1.0)
    assert ctok.decode(list(hyps[0].tokens)) == "ab"

    # 4. LoRA freezes pretrained weights and trains tiny low-rank A/B factors
    whisper_tiny = TinyWhisperTransformer(n_mels=80, d_model=32, n_heads=4, num_layers=1, vocab_size=16)
    replaced = inject_lora(whisper_tiny, target_names=("q_proj", "v_proj"), rank=2, alpha=4.0)
    assert replaced > 0
    stats = count_trainable_parameters(whisper_tiny)
    assert stats["trainable"] > 0 and stats["trainable_pct"] < 15.0
    assert any(isinstance(m, LoRALinear) for m in whisper_tiny.modules())
    assert len(injected_lora_modules(whisper_tiny)) == replaced

    # Reject unmatched target names without freezing parameters, and validate rank > 0
    plain_mlp = torch.nn.Sequential(torch.nn.Linear(8, 8))
    with pytest.raises(ValueError, match="target_names"):
        inject_lora(plain_mlp, target_names=("nonexistent_proj",), rank=2)
    assert all(p.requires_grad for p in plain_mlp.parameters())
    with pytest.raises(ValueError, match="rank"):
        inject_lora(plain_mlp, target_names=("0",), rank=0)

    # CharacterTokenizer normalizes NFC/NFD equivalents consistently (Hindi U+0958, Telugu U+0C48)
    indic_tok = CharacterTokenizer("क़कై ")
    assert indic_tok.encode("\u0958") == indic_tok.encode("\u0915\u093c")
    assert indic_tok.encode("\u0c15\u0c48") == indic_tok.encode("\u0c15\u0c46\u0c56")


def test_ch8_multilingual_checkpoint_audit_lid_and_codeswitch() -> None:
    audit_qwen = verify_checkpoint_languages("Qwen/Qwen3-ASR-example", ("en", "hi", "te"))
    assert audit_qwen["covered"] == ["en", "hi"]
    assert audit_qwen["missing"] == ["te"]
    assert audit_qwen["all_covered"] is False

    audit_whisper = verify_checkpoint_languages("openai/whisper-large-v3", ("en", "hi", "te"))
    assert audit_whisper["all_covered"] is True

    rng = np.random.default_rng(3)
    embs = np.vstack([
        rng.normal([3, 0, 0], 0.1, (5, 3)),
        rng.normal([0, 3, 0], 0.1, (5, 3)),
        rng.normal([0, 0, 3], 0.1, (5, 3)),
    ])
    lid = CosinePrototypeLID()
    lid.fit(embs, ["en"] * 5 + ["hi"] * 5 + ["te"] * 5)
    preds = lid.predict(np.eye(3) * 3.0)
    assert preds == ["en", "hi", "te"]

    mixed = "meeting start అయింది let us go"
    spans = detect_script_segments(mixed)
    assert [s.script for s in spans] == ["latin", "telugu", "latin"]
    cs = compute_code_switch_metrics(mixed)
    assert cs["switch_points"] == 2 and cs["cmi"] > 0.0
    assert romanize_indic_text("नमस्ते తెలుగు") == "nmste telugu"
    cer = mixed_script_cer("नमस्ते", "नमस्ते")
    assert cer["native_cer"] == 0.0 and cer["romanized_cer"] == 0.0


def test_ch9_conformer_rnnt_parity_streaming_and_forced_alignment() -> None:
    # 1. Causal Conformer guarantees zero future-frame leakage!
    causal_block = ConformerBlock(d_model=32, n_heads=4, kernel_size=7, causal=True).eval()
    x1 = torch.randn(1, 20, 32)
    x2 = x1.clone()
    x2[:, 12:, :] = torch.randn(1, 8, 32) * 10.0  # Perturb strictly future frames >= 12 with non-constant noise
    with torch.no_grad():
        y1 = causal_block(x1)
        y2 = causal_block(x2)
    assert torch.allclose(y1[:, :12, :], y2[:, :12, :], atol=1e-5)

    # 2. Exact parity between rnnt_loss_from_scratch and torchaudio.functional.rnnt_loss
    torch.manual_seed(9)
    logits = torch.randn(2, 6, 4, 7, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    targets = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int32)
    logit_lens = torch.tensor([6, 5], dtype=torch.int32)
    tgt_lens = torch.tensor([3, 2], dtype=torch.int32)

    loss_ours = rnnt_loss_from_scratch(logits, targets, logit_lens, tgt_lens, blank_id=0, reduction="mean")
    loss_ref = torchaudio.functional.rnnt_loss(
        logits_ref, targets, logit_lens, tgt_lens, blank=0, reduction="mean"
    )
    assert torch.allclose(loss_ours, loss_ref, atol=1e-5, rtol=1e-5)
    loss_ours.backward()
    loss_ref.backward()
    assert logits.grad is not None and logits_ref.grad is not None
    assert torch.allclose(logits.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)

    # 3. RNN-T Predictor + Joint + Greedy Decode
    pred = RNNTPredictor(vocab_size=7, emb_dim=16, hidden_dim=32)
    joint = RNNTJointNetwork(enc_dim=32, pred_dim=32, joint_dim=16, vocab_size=7)
    p_out, _ = pred(targets.long(), blank_id=0)
    j_out = joint(y1[:, :6, :], p_out)
    assert j_out.shape == (1, 6, 4, 7) or j_out.shape == (2, 6, 4, 7)
    decoded = rnnt_greedy_decode(y1[:, :6, :], pred, joint, blank_id=0)
    assert isinstance(decoded, list)

    # 4. Chunked streaming & CTC forced alignment timestamps
    proj = torch.nn.Linear(32, 7)
    streamer = ChunkedStreamingASR(chunk_frames=5, left_context_frames=10, frame_step_ms=20.0)
    emits = streamer.stream_features(causal_block, proj, x1)
    assert len(emits) == 4 and emits[-1]["chunk_end_frame"] == 20

    # Synthetic sharp CTC posteriors aligned to [1, 2] over 8 frames
    align_probs = torch.full((8, 4), 1e-4, dtype=torch.float32)
    align_probs[0:2, 0] = 0.95  # blank
    align_probs[2:4, 1] = 0.95  # tok 1
    align_probs[4:5, 0] = 0.95  # blank
    align_probs[5:8, 2] = 0.95  # tok 2
    align_lp = torch.log(align_probs / align_probs.sum(dim=-1, keepdim=True))
    segs = ctc_forced_align(align_lp, [1, 2], blank_id=0, frame_duration_sec=0.02)
    assert [s.token_id for s in segs] == [1, 2]
    assert segs[0].start_frame == 2 and segs[0].end_frame == 3
    assert segs[1].start_frame == 5 and segs[1].end_frame == 7
    assert segs[0].confidence > 0.9 and segs[1].end_sec == pytest.approx(0.16)


def test_optional_transformers_whisper_integration_if_installed() -> None:
    transformers = pytest.importorskip("transformers")
    assert hasattr(transformers, "WhisperForConditionalGeneration")
