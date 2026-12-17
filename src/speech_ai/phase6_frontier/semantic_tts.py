"""Chapter 22: Decoupled Semantic/Acoustic Zero-Shot TTS (CosyVoice S^3 & MaskGCT)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.common.device import run_with_cpu_fallback
from speech_ai.phase2_asr.whisper_runner import sinusoidal_positional_encoding


def cosine_mask_schedule(t: float | torch.Tensor) -> float | torch.Tensor:
    """MaskGCT cosine mask schedule ``gamma(t) = cos(pi * t / 2)`` over ``t in [0, 1]``."""
    if isinstance(t, torch.Tensor):
        t_clamped = torch.clamp(t, 0.0, 1.0)
        return torch.clamp(torch.cos(0.5 * math.pi * t_clamped), 0.0, 1.0)
    t_clamped = max(0.0, min(1.0, float(t)))
    return max(0.0, min(1.0, math.cos(0.5 * math.pi * t_clamped)))


def compute_code_phoneme_separability(
    codes: torch.Tensor,
    phoneme_labels: torch.Tensor,
) -> dict[str, float]:
    """Measure conditional purity and entropy ``H(phoneme | code)`` for discrete speech tokens.

    Higher ``phoneme_purity`` (up to ``1.0``) and lower ``conditional_entropy_bits`` indicate that
    each codebook cluster isolates text-aligned phonetic identity rather than conflating distinct
    phonemes inside speaker/channel-dominated acoustic buckets.
    """
    c_flat = codes.detach().reshape(-1).cpu().tolist()
    p_flat = phoneme_labels.detach().reshape(-1).cpu().tolist()
    if len(c_flat) != len(p_flat):
        raise ValueError(f"Shape mismatch: codes len {len(c_flat)} vs phonemes len {len(p_flat)}")
    total = len(c_flat)
    if total == 0:
        return {"phoneme_purity": 0.0, "conditional_entropy_bits": 0.0, "unique_codes": 0}

    counts_by_code: dict[int, dict[int, int]] = {}
    for code_val, ph_val in zip(c_flat, p_flat, strict=True):
        bucket = counts_by_code.setdefault(int(code_val), {})
        bucket[int(ph_val)] = bucket.get(int(ph_val), 0) + 1

    majority_hits = 0
    cond_entropy = 0.0
    for bucket in counts_by_code.values():
        n_c = sum(bucket.values())
        majority_hits += max(bucket.values())
        h_c = 0.0
        for cnt in bucket.values():
            p_cond = cnt / n_c
            if p_cond > 0.0:
                h_c -= p_cond * math.log2(p_cond)
        cond_entropy += (n_c / total) * h_c

    return {
        "phoneme_purity": round(majority_hits / total, 4),
        "conditional_entropy_bits": round(cond_entropy, 4),
        "unique_codes": float(len(counts_by_code)),
    }


class SupervisedSemanticTokenizer(nn.Module):
    """CosyVoice-style ``S^3`` Supervised Semantic Speech Tokenizer (Du et al., 2024).

    Inserts a discrete Vector Quantizer (with Straight-Through Estimator) in the middle of an
    ASR Transformer encoder stack so quantized tokens remain tightly aligned with phoneme/text
    supervision while stripping redundant speaker-specific acoustic variance.
    """

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 64,
        codebook_size: int = 128,
        text_vocab_size: int = 32,
        n_heads: int = 4,
        commit_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.codebook_size = codebook_size
        self.text_vocab_size = text_vocab_size
        self.commit_weight = commit_weight

        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.encoder_bottom = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.vq = nn.Embedding(codebook_size, d_model)
        nn.init.uniform_(self.vq.weight, -0.5 / d_model, 0.5 / d_model)
        self.encoder_top = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.ctc_head = nn.Linear(d_model, text_vocab_size)

    def output_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        """Exact downsampled frame count after stride-2 convolution."""
        return torch.div(mel_lengths - 1, 2, rounding_mode="floor") + 1

    def forward(self, mel: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode Mel ``[B, n_mels, T]`` through bottom encoder -> STE VQ -> top encoder + ASR head."""
        h = self.stem(mel).transpose(1, 2)  # [B, T', D]
        pos = sinusoidal_positional_encoding(h.shape[1], self.d_model).to(device=h.device, dtype=h.dtype)
        h_mid = self.encoder_bottom(h + pos)

        flat = h_mid.reshape(-1, self.d_model)
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + self.vq.weight.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * (flat @ self.vq.weight.t())
        )
        codes = dist.argmin(dim=1).view(h_mid.shape[0], h_mid.shape[1])
        q = self.vq(codes)
        commit_loss = self.commit_weight * F.mse_loss(h_mid, q.detach()) + F.mse_loss(h_mid.detach(), q)
        z_q = h_mid + (q - h_mid).detach()

        h_top = self.encoder_top(z_q)
        asr_logits = self.ctc_head(h_top)
        return {
            "h_mid": h_mid,
            "semantic_codes": codes,
            "z_q": z_q,
            "commit_loss": commit_loss,
            "asr_logits": asr_logits,
        }

    def compute_supervised_loss(
        self,
        mel: torch.Tensor,
        text_targets: torch.Tensor,
        mel_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        blank_id: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Compute supervised ASR CTC + VQ commitment loss."""
        out = self.forward(mel)
        log_probs = F.log_softmax(out["asr_logits"], dim=-1).transpose(0, 1)  # [T', B, V]
        in_lens = self.output_lengths(mel_lengths)
        ctc_loss = run_with_cpu_fallback(
            F.ctc_loss,
            log_probs,
            text_targets,
            in_lens,
            target_lengths,
            blank=blank_id,
            zero_infinity=True,
        )
        total = ctc_loss + out["commit_loss"]
        return {
            "loss": total,
            "ctc_loss": ctc_loss,
            "commit_loss": out["commit_loss"],
            "semantic_codes": out["semantic_codes"],
        }


class MaskedGenerativeCodecModel(nn.Module):
    """MaskGCT parallel non-autoregressive codec transformer (Wang et al., 2024).

    Trains with Bernoulli random masking under cosine schedule ``gamma(t) = cos(pi * t / 2)``
    and generates full target code sequences via multi-step confidence-based iterative unmasking.
    """

    def __init__(
        self,
        cond_vocab_size: int = 64,
        code_vocab_size: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.cond_vocab_size = cond_vocab_size
        self.code_vocab_size = code_vocab_size
        self.mask_token_id = code_vocab_size
        self.d_model = d_model

        self.cond_emb = nn.Embedding(cond_vocab_size, d_model)
        self.code_emb = nn.Embedding(code_vocab_size + 1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.backbone = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_head = nn.Linear(d_model, code_vocab_size)

    def forward(self, cond_ids: torch.Tensor, codec_input: torch.Tensor) -> torch.Tensor:
        """Predict codec logits ``[B, L_t, code_vocab_size]`` conditioned on ``cond_ids [B, L_c]``."""
        c_vec = self.cond_emb(cond_ids)
        t_vec = self.code_emb(codec_input)
        seq = torch.cat([c_vec, t_vec], dim=1)
        pos = sinusoidal_positional_encoding(seq.shape[1], self.d_model).to(device=seq.device, dtype=seq.dtype)
        h = self.backbone(seq + pos)
        target_h = h[:, cond_ids.shape[1] :, :]
        return self.out_head(target_h)

    def mask_for_training(
        self,
        target_codes: torch.Tensor,
        t: torch.Tensor | None = None,
        prompt_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply MaskGCT cosine Bernoulli masking to ``target_codes`` keeping prefix prompts intact."""
        bsz, t_len = target_codes.shape
        if t is None:
            t = torch.rand(bsz, device=target_codes.device)
        gamma = cosine_mask_schedule(t)
        assert isinstance(gamma, torch.Tensor)
        probs = gamma.view(bsz, 1).expand(bsz, t_len)
        mask = torch.bernoulli(probs).bool()
        if prompt_len > 0:
            mask[:, :prompt_len] = False
        if t_len > prompt_len:
            for b in range(bsz):
                if not bool(mask[b, prompt_len:].any().item()):
                    mask[b, prompt_len] = True
        masked_input = torch.where(mask, torch.full_like(target_codes, self.mask_token_id), target_codes)
        return masked_input, mask, t

    def compute_loss(
        self,
        cond_ids: torch.Tensor,
        target_codes: torch.Tensor,
        t: torch.Tensor | None = None,
        prompt_len: int = 0,
    ) -> torch.Tensor:
        """Cross-entropy loss evaluated strictly over ``[MASK]`` target positions."""
        masked_input, mask, _ = self.mask_for_training(target_codes, t=t, prompt_len=prompt_len)
        logits = self.forward(cond_ids, masked_input)
        return F.cross_entropy(logits[mask], target_codes[mask])

    @torch.no_grad()
    def generate(
        self,
        cond_ids: torch.Tensor,
        target_len: int,
        n_steps: int = 4,
        prompt_codes: torch.Tensor | None = None,
        temperature: float = 1.0,
        seed: int = 42,
    ) -> tuple[torch.Tensor, list[dict[str, float]]]:
        """Iteratively unmask discrete audio codes by confidence under ``gamma(s / n_steps)``."""
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        bsz = cond_ids.shape[0]
        device = cond_ids.device
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        prompt_len = 0 if prompt_codes is None else int(prompt_codes.shape[1])
        if prompt_len >= target_len:
            raise ValueError(f"prompt_len ({prompt_len}) must be < target_len ({target_len})")

        codes = torch.full((bsz, target_len), self.mask_token_id, dtype=torch.long, device=device)
        fixed_mask = torch.zeros((bsz, target_len), dtype=torch.bool, device=device)
        if prompt_codes is not None:
            codes[:, :prompt_len] = prompt_codes
            fixed_mask[:, :prompt_len] = True

        n_gen = target_len - prompt_len
        history: list[dict[str, float]] = [
            {
                "step": 0.0,
                "gamma": 1.0,
                "masked_count": float((codes == self.mask_token_id).sum().item()) / bsz,
                "mean_confidence": 0.0,
            }
        ]

        for step in range(1, n_steps + 1):
            logits = self.forward(cond_ids, codes)
            currently_masked = codes == self.mask_token_id

            if temperature <= 0.0:
                probs = F.softmax(logits, dim=-1)
                pred_ids = torch.argmax(probs, dim=-1)
            else:
                probs = F.softmax(logits / float(temperature), dim=-1)
                flat_probs = probs.reshape(-1, self.code_vocab_size)
                pred_ids = torch.multinomial(flat_probs, num_samples=1, generator=gen).view(bsz, target_len)

            pred_conf = probs.gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
            candidate_codes = torch.where(currently_masked, pred_ids, codes)
            # Keep already-unmasked or prompt positions locked while ranking newly predicted tokens
            ranking_conf = torch.where(currently_masked, pred_conf, torch.full_like(pred_conf, float("inf")))
            if prompt_len > 0:
                ranking_conf[:, :prompt_len] = float("inf")

            frac_masked = float(cosine_mask_schedule(step / float(n_steps)))
            n_remask = int(math.floor(n_gen * frac_masked)) if step < n_steps else 0
            n_remask = max(0, min(n_remask, n_gen))

            if n_remask > 0:
                new_codes = candidate_codes.clone()
                for b in range(bsz):
                    # Rank unfixed region strictly to re-mask lowest-confidence predictions
                    unfixed_conf = ranking_conf[b, prompt_len:]
                    low_idx = torch.topk(unfixed_conf, k=n_remask, largest=False).indices + prompt_len
                    new_codes[b, low_idx] = self.mask_token_id
                codes = new_codes
            else:
                codes = candidate_codes

            remaining_masked = (codes == self.mask_token_id).sum().item() / float(bsz)
            unmasked_scores = pred_conf[currently_masked]
            mean_conf = float(unmasked_scores.mean().item()) if unmasked_scores.numel() > 0 else 1.0
            history.append(
                {
                    "step": float(step),
                    "gamma": round(frac_masked, 4),
                    "masked_count": round(float(remaining_masked), 2),
                    "mean_confidence": round(mean_conf, 4),
                }
            )

        return codes, history
