"""Chapter 25: Audio-Language Models, Modality Projectors, Q-Former & Prompt-Masked Instruction Tuning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase2_asr.whisper_runner import sinusoidal_positional_encoding


class AudioModalityProjector(nn.Module):
    """Aligns continuous audio encoder frames ``[B, T, D_a]`` into LLM space ``[B, T', D_llm]``.

    Supports three architectures used across Qwen2-Audio, LLaMA-Omni, and Speech-LLMs:
      - ``"linear"``: framewise linear projection (no temporal compression).
      - ``"mlp"``: 2-layer GELU adapter (no temporal compression).
      - ``"conv_subsample"``: strided ``Conv1d`` compressing frame rate (e.g., 50 Hz -> 12.5 Hz at stride=4).
    """

    def __init__(
        self,
        d_audio: int = 64,
        d_llm: int = 64,
        adapter_type: str = "conv_subsample",
        stride: int = 4,
    ) -> None:
        super().__init__()
        if adapter_type not in {"linear", "mlp", "conv_subsample"}:
            raise ValueError(f"Unknown adapter_type '{adapter_type}'")
        self.adapter_type = adapter_type
        self.stride = stride if adapter_type == "conv_subsample" else 1

        if adapter_type == "linear":
            self.net: nn.Module = nn.Linear(d_audio, d_llm)
        elif adapter_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(d_audio, d_llm),
                nn.GELU(),
                nn.Linear(d_llm, d_llm),
            )
        else:
            if stride < 1:
                raise ValueError(f"stride must be >= 1, got {stride}")
            self.net = nn.Conv1d(
                in_channels=d_audio,
                out_channels=d_llm,
                kernel_size=stride,
                stride=stride,
            )
        self.norm = nn.LayerNorm(d_llm)

    def forward(self, audio_hidden: torch.Tensor) -> torch.Tensor:
        """Project ``[B, T, D_a]`` -> ``[B, T', D_llm]``."""
        if self.adapter_type == "conv_subsample":
            x = audio_hidden.transpose(1, 2)  # [B, D_a, T]
            rem = x.shape[-1] % self.stride
            if rem != 0:
                x = F.pad(x, (0, self.stride - rem))
            y = self.net(x).transpose(1, 2)  # [B, ceil(T / stride), D_llm]
        else:
            y = self.net(audio_hidden)
        return self.norm(y)


class WindowedQFormerProjector(nn.Module):
    """Window-level Q-Former style cross-attention compressor (SALMONN paradigm, Tang et al., 2023).

    Splits an audio sequence ``[B, T, D_a]`` into non-overlapping chunks of ``window_frames``
    and uses ``num_queries`` learnable queries per window to extract fixed-length acoustic tokens
    projected to ``d_llm``.
    """

    def __init__(
        self,
        d_audio: int = 64,
        d_llm: int = 64,
        window_frames: int = 10,
        num_queries: int = 2,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if window_frames < 1 or num_queries < 1:
            raise ValueError("window_frames and num_queries must be >= 1")
        self.window_frames = window_frames
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_audio) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_audio, n_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(d_audio)
        self.proj = nn.Linear(d_audio, d_llm)

    def forward(self, audio_hidden: torch.Tensor) -> torch.Tensor:
        """Compress ``[B, T, D_a]`` -> ``[B, ceil(T / window_frames) * num_queries, D_llm]``."""
        bsz, t_len, d_a = audio_hidden.shape
        rem = t_len % self.window_frames
        if rem != 0:
            audio_hidden = F.pad(audio_hidden, (0, 0, 0, self.window_frames - rem))
        n_win = audio_hidden.shape[1] // self.window_frames
        windows = audio_hidden.view(bsz * n_win, self.window_frames, d_a)
        q = self.queries.expand(bsz * n_win, -1, -1)
        attn_out, _ = self.cross_attn(q, windows, windows)
        res = self.norm(q + attn_out).view(bsz, n_win * self.num_queries, d_a)
        return self.proj(res)


class TinyAudioLanguageModel(nn.Module):
    """Unified Speech-LLM prefix-tuning prototype interleaving ``[sys, audio, prompt, response]``.

    During instruction tuning, cross-entropy loss uses ``ignore_index = -100`` on every prefix
    position (system tokens, projected audio tokens, and user prompt tokens) so gradients update
    strictly on assistant response tokens!
    """

    def __init__(
        self,
        d_audio: int = 64,
        d_llm: int = 64,
        vocab_size: int = 128,
        n_heads: int = 4,
        num_layers: int = 2,
        adapter_type: str = "conv_subsample",
        stride: int = 4,
    ) -> None:
        super().__init__()
        self.d_llm = d_llm
        self.vocab_size = vocab_size
        self.projector = AudioModalityProjector(d_audio, d_llm, adapter_type=adapter_type, stride=stride)
        self.tok_emb = nn.Embedding(vocab_size, d_llm)
        layer = nn.TransformerEncoderLayer(
            d_model=d_llm,
            nhead=n_heads,
            dim_feedforward=2 * d_llm,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.llm = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_llm)
        self.lm_head = nn.Linear(d_llm, vocab_size)

    def forward(
        self,
        audio_hidden: torch.Tensor,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run causal multimodal forward pass and return prompt-masked response CE loss."""
        bsz = audio_hidden.shape[0]
        audio_embs = self.projector(audio_hidden)  # [B, T_a, D]
        prompt_embs = self.tok_emb(prompt_ids)  # [B, L_p, D]
        resp_embs = self.tok_emb(response_ids)  # [B, L_r, D]

        full_seq = torch.cat([audio_embs, prompt_embs, resp_embs], dim=1)
        total_len = full_seq.shape[1]
        pos = sinusoidal_positional_encoding(total_len, self.d_llm).to(device=full_seq.device, dtype=full_seq.dtype)
        causal_mask = torch.triu(torch.full((total_len, total_len), float("-inf"), device=full_seq.device), diagonal=1)
        hidden = self.norm(self.llm(full_seq + pos, mask=causal_mask))
        logits = self.lm_head(hidden)  # [B, T_a + L_p + L_r, V]

        # Next-token shift: logit at position k predicts token at position k + 1.
        t_a = audio_embs.shape[1]
        l_p = prompt_ids.shape[1]
        l_r = response_ids.shape[1]
        labels = torch.full((bsz, total_len), -100, dtype=torch.long, device=logits.device)
        labels[:, t_a + l_p : t_a + l_p + l_r] = response_ids

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, self.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        valid_target_tokens = int((shift_labels != -100).sum().item())
        return {
            "logits": logits,
            "audio_tokens": torch.tensor(t_a, device=logits.device),
            "valid_target_tokens": torch.tensor(valid_target_tokens, device=logits.device),
            "loss": loss,
        }


def audio_llm_token_budget(
    audio_sec: float,
    raw_frame_hz: float = 50.0,
    subsample_factor: int = 4,
    text_prompt_tokens: int = 24,
) -> dict[str, float]:
    """Compare raw vs. subsampled audio token counts and relative self-attention O(N^2) cost."""
    if audio_sec <= 0 or raw_frame_hz <= 0 or subsample_factor < 1:
        raise ValueError("audio_sec, raw_frame_hz must be > 0 and subsample_factor >= 1")
    raw_audio_toks = int(round(audio_sec * raw_frame_hz))
    sub_audio_toks = (raw_audio_toks + subsample_factor - 1) // subsample_factor
    total_raw = raw_audio_toks + text_prompt_tokens
    total_sub = sub_audio_toks + text_prompt_tokens
    attn_reduction = (total_raw**2) / float(max(total_sub**2, 1))
    return {
        "raw_audio_tokens": float(raw_audio_toks),
        "subsampled_audio_tokens": float(sub_audio_toks),
        "effective_hz": round(raw_frame_hz / float(subsample_factor), 2),
        "total_prefill_raw": float(total_raw),
        "total_prefill_subsampled": float(total_sub),
        "attention_cost_ratio": round(attn_reduction, 2),
    }
