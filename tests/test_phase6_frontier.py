"""Part VI (Chapters 21–23): Frontier Speech-LLMs, TDT, CosyVoice/MaskGCT, & Moshi/Mimi tests."""

from __future__ import annotations

import math

import pytest
import torch

from speech_ai.phase2_asr.streaming import RNNTPredictor, rnnt_loss_from_scratch
from speech_ai.phase6_frontier import (
    DualStreamTemporalDepthLM,
    DuplexBudget,
    MaskedGenerativeCodecModel,
    MimiStyleSplitRVQ,
    SupervisedSemanticTokenizer,
    TDTJointNetwork,
    align_text_audio_delay,
    compute_code_phoneme_separability,
    cosine_mask_schedule,
    tdt_greedy_decode,
    tdt_loss_from_scratch,
)


def test_ch21_tdt_reduces_to_rnnt_when_dmax_zero_and_hand_trace() -> None:
    torch.manual_seed(21)
    tok_logits = torch.randn(2, 5, 4, 6, requires_grad=True)
    tok_ref = tok_logits.detach().clone().requires_grad_(True)
    dur_zero = torch.zeros(2, 5, 4, 1, requires_grad=True)
    targets = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long)
    logit_lens = torch.tensor([5, 4], dtype=torch.long)
    tgt_lens = torch.tensor([3, 2], dtype=torch.long)

    loss_tdt0 = tdt_loss_from_scratch(tok_logits, dur_zero, targets, logit_lens, tgt_lens, blank_id=0, sigma=0.0)
    loss_rnnt = rnnt_loss_from_scratch(tok_ref, targets, logit_lens, tgt_lens, blank_id=0)
    assert torch.allclose(loss_tdt0, loss_rnnt, atol=1e-5, rtol=1e-5)

    loss_tdt0.backward()
    loss_rnnt.backward()
    assert tok_logits.grad is not None and tok_ref.grad is not None
    assert torch.allclose(tok_logits.grad, tok_ref.grad, atol=1e-5, rtol=1e-5)

    # Worked 3x3 lattice trace check matching Chapter 21 Section 2 (-ln(0.4725) = 0.7498)
    tok_raw = torch.zeros(1, 3, 3, 3)
    dur_raw = torch.zeros(1, 3, 3, 3)
    tok_raw[0, 0, 0] = torch.log(torch.tensor([0.1, 0.8, 0.1]))
    dur_raw[0, 0, 0] = torch.log(torch.tensor([0.1, 0.2, 0.7]))
    tok_raw[0, 0, 1] = torch.log(torch.tensor([0.5, 0.1, 0.4]))
    dur_raw[0, 0, 1] = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    tok_raw[0, 2, 1] = torch.log(torch.tensor([0.1, 0.1, 0.8]))
    dur_raw[0, 2, 1] = torch.log(torch.tensor([0.2, 0.6, 0.2]))
    for t in range(3):
        for u in range(3):
            if (t, u) not in {(0, 0), (0, 1), (2, 1)}:
                tok_raw[0, t, u] = torch.log(torch.tensor([0.5, 0.25, 0.25]))
                dur_raw[0, t, u] = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    loss_3x3 = tdt_loss_from_scratch(tok_raw, dur_raw, torch.tensor([[1, 2]]), torch.tensor([3]), torch.tensor([2]))
    assert float(loss_3x3.item()) == pytest.approx(0.7498, abs=5e-4)

    # Joint network shapes & greedy frame skipping speedup
    pred = RNNTPredictor(vocab_size=8, emb_dim=16, hidden_dim=32)
    joint = TDTJointNetwork(enc_dim=32, pred_dim=32, joint_dim=16, vocab_size=8, d_max=3)
    enc = torch.randn(1, 16, 32)
    p_out, _ = pred(torch.tensor([[1, 2, 3]]), blank_id=0)
    t_log, d_log = joint(enc, p_out)
    assert t_log.shape == (1, 16, 4, 8)
    assert d_log.shape == (1, 16, 4, 4)

    with torch.no_grad():
        joint.duration_head.bias.copy_(torch.tensor([-3.0, -1.0, 2.0, 1.0]))
    res = tdt_greedy_decode(enc, pred, joint, blank_id=0)
    assert res.frames_skipped > 0
    assert res.speedup_ratio > 1.0


def test_ch22_supervised_semantic_purity_and_maskgct_unmasking() -> None:
    torch.manual_seed(22)
    s3 = SupervisedSemanticTokenizer(n_mels=80, d_model=32, codebook_size=64, text_vocab_size=12)
    mel = torch.randn(2, 80, 20)
    out = s3.compute_supervised_loss(
        mel,
        text_targets=torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        mel_lengths=torch.tensor([20, 18], dtype=torch.long),
        target_lengths=torch.tensor([3, 2], dtype=torch.long),
    )
    assert out["semantic_codes"].shape == (2, 10)
    assert float(out["loss"].item()) > 0.0
    out["loss"].backward()

    phones = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    sem_sep = compute_code_phoneme_separability(torch.tensor([10, 10, 22, 22, 31, 31, 10, 22]), phones)
    ac_sep = compute_code_phoneme_separability(torch.tensor([1, 2, 1, 2, 1, 2, 1, 2]), phones)
    assert sem_sep["phoneme_purity"] > ac_sep["phoneme_purity"]
    assert sem_sep["conditional_entropy_bits"] < ac_sep["conditional_entropy_bits"]

    # MaskGCT cosine schedule & convergence to 0 remaining [MASK] tokens
    assert cosine_mask_schedule(0.0) == pytest.approx(1.0)
    assert cosine_mask_schedule(1.0) == pytest.approx(0.0, abs=1e-7)
    assert cosine_mask_schedule(2.0 / 3.0) == pytest.approx(0.5, abs=1e-6)

    mgm = MaskedGenerativeCodecModel(cond_vocab_size=32, code_vocab_size=32, d_model=32, num_layers=1)
    cond = torch.tensor([[1, 2, 3, 4]])
    tgt = torch.randint(0, 32, (1, 12))
    opt = torch.optim.AdamW(mgm.parameters(), lr=5e-3)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        loss_m = mgm.compute_loss(cond, tgt)
        loss_m.backward()
        opt.step()
        losses.append(float(loss_m.item()))
    assert all(math.isfinite(x) for x in losses)

    prompt = torch.tensor([[5, 6, 7]])
    codes, hist = mgm.generate(cond, target_len=12, n_steps=4, prompt_codes=prompt, temperature=0.8, seed=22)
    assert codes.shape == (1, 12)
    assert torch.equal(codes[:, :3], prompt)
    assert int((codes == mgm.mask_token_id).sum().item()) == 0
    assert hist[0]["masked_count"] == 9.0
    assert hist[-1]["masked_count"] == 0.0


def test_ch23_mimi_split_rvq_bitrates_and_dual_stream_causality() -> None:
    torch.manual_seed(23)
    budget = DuplexBudget()
    assert budget.frame_step_ms == pytest.approx(80.0)
    assert budget.semantic_bps == pytest.approx(137.5)
    assert budget.acoustic_bps == pytest.approx(962.5)
    assert budget.total_kbps == pytest.approx(1.1)
    assert budget.theoretical_duplex_latency_ms == pytest.approx(160.0)

    mimi = MimiStyleSplitRVQ(in_dim=32, latent_dim=32, codebook_size=2048, n_acoustic_q=7, frame_rate_hz=12.5)
    bd = mimi.bitrate_breakdown()
    assert bd["total_bps"] == pytest.approx(1100.0)
    assert bd["total_kbps"] == pytest.approx(1.1)

    z = torch.randn(2, 32, 10)
    teacher = torch.randn(2, 10, 32)
    q_out = mimi(z, ssl_teacher=teacher)
    assert q_out["z_q"].shape == (2, 32, 10)
    assert q_out["semantic_codes"].shape == (2, 1, 10)
    assert q_out["acoustic_codes"].shape == (2, 7, 10)
    assert q_out["all_codes"].shape == (2, 8, 10)

    delayed = align_text_audio_delay(q_out["all_codes"], delay_frames=1, pad_id=99)
    assert torch.equal(delayed[:, 0, :], q_out["all_codes"][:, 0, :])
    assert torch.all(delayed[:, 1:, 0] == 99)

    lm = DualStreamTemporalDepthLM(
        text_vocab_size=32,
        audio_vocab_size=64,
        n_codebooks=4,
        d_temporal=32,
        d_depth=16,
        n_heads=4,
    ).eval()
    sys_txt = torch.randint(0, 32, (1, 10))
    sys_aud = torch.randint(0, 64, (1, 4, 10))
    usr_clean = torch.randint(0, 64, (1, 4, 10))
    usr_barge = usr_clean.clone()
    usr_barge[:, :, 6:] = (usr_barge[:, :, 6:] + 11) % 64

    with torch.no_grad():
        o1 = lm(sys_txt, sys_aud, usr_clean)
        o2 = lm(sys_txt, sys_aud, usr_barge)
    assert o1["h_temporal"].shape == (1, 10, 32)
    assert o1["text_logits"].shape == (1, 10, 32)
    assert o1["audio_logits"].shape == (1, 4, 10, 64)
    assert torch.allclose(o1["text_logits"][:, :6, :], o2["text_logits"][:, :6, :], atol=1e-6)
    assert torch.allclose(o1["audio_logits"][:, :, :6, :], o2["audio_logits"][:, :, :6, :], atol=1e-6)

    # Zero same-frame target leakage: changing target text/audio at t=4 must NOT alter logits predicting t=4
    sys_txt_alt = sys_txt.clone()
    sys_txt_alt[:, 4] = (sys_txt_alt[:, 4] + 3) % 32
    sys_aud_alt = sys_aud.clone()
    sys_aud_alt[:, :, 4] = (sys_aud_alt[:, :, 4] + 7) % 64
    with torch.no_grad():
        o_txt_alt = lm(sys_txt_alt, sys_aud_alt, usr_clean)
    assert torch.allclose(o1["text_logits"][:, 4, :], o_txt_alt["text_logits"][:, 4, :], atol=1e-6)

    # Changing system audio codebook q=1..K-1 at t=4 must NOT alter audio_logits predicting q<=1 at t=4
    sys_aud_q1_alt = sys_aud.clone()
    sys_aud_q1_alt[:, 1:, 4] = (sys_aud_q1_alt[:, 1:, 4] + 5) % 64
    with torch.no_grad():
        o_q1_alt = lm(sys_txt, sys_aud_q1_alt, usr_clean)
    assert torch.allclose(o1["audio_logits"][:, :2, 4, :], o_q1_alt["audio_logits"][:, :2, 4, :], atol=1e-6)


def test_ch21_tdt_blank_never_picks_d0_over_valid_positive_duration() -> None:
    # Make blank + d=0 have the highest duration score, while d=2 beats d=1 among valid positive durations
    class _FixedBlankJoint(TDTJointNetwork):
        def forward(self, enc_out: torch.Tensor, pred_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, t, d_e = enc_out.shape
            u1 = pred_out.shape[1]
            tok = torch.tensor([-0.1, -5.0, -5.0], dtype=torch.float32).view(1, 1, 1, 3).expand(b, t, u1, 3)
            dur = torch.tensor([10.0, 0.5, 4.0], dtype=torch.float32).view(1, 1, 1, 3).expand(b, t, u1, 3)
            return tok, dur

    joint = _FixedBlankJoint(enc_dim=8, pred_dim=8, joint_dim=8, vocab_size=3, d_max=2)
    pred = RNNTPredictor(vocab_size=3, emb_dim=4, hidden_dim=8)
    enc = torch.zeros(1, 4, 8)
    res = tdt_greedy_decode(enc, pred, joint, blank_id=0)
    # Blank must choose d=2 (strictly excluding d=0, NOT clamping d=0 -> 1!)
    assert res.tokens == []
    assert res.durations == [2, 2]
    assert res.steps_taken == 2
