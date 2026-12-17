"""Chapter 5: Attention, Encoder–Decoder Speech Transformers, and Whisper Architecture."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WHISPER_SPECIAL_TOKENS: dict[str, int] = {
    "<|endoftext|>": 50257,
    "<|startoftranscript|>": 50258,
    "<|en|>": 50259,
    "<|hi|>": 50276,
    "<|ta|>": 50287,
    "<|te|>": 50303,
    "<|translate|>": 50358,
    "<|transcribe|>": 50359,
    "<|startoflm|>": 50360,
    "<|startofprev|>": 50361,
    "<|nospeech|>": 50362,
    "<|notimestamps|>": 50363,
}


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Compute standard Vaswani et al. (2017) fixed sinusoidal positional embeddings."""
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for sinusoidal PE, got {d_model}")
    pos = torch.arange(seq_len, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention returning both context and attention weights."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must divide evenly by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention output ``(B, Tq, D)`` and weights ``(B, H, Tq, Tk)``."""
        bsz, t_q, _ = query.shape
        t_k = key.shape[1]

        q = self.q_proj(query).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        context = (weights @ v).transpose(1, 2).contiguous().view(bsz, t_q, self.d_model)
        return self.out_proj(context), weights


class SpeechEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer as used in Whisper audio encoders."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, ffn_dim: int = 256) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.ln1(x)
        attn_out, attn_w = self.self_attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_w


class SpeechDecoderLayer(nn.Module):
    """Pre-LN Transformer decoder block with causal self-attention and audio cross-attention."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, ffn_dim: int = 256) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_tgt = self.ln1(tgt)
        sa_out, _ = self.self_attn(norm_tgt, norm_tgt, norm_tgt, attn_mask=causal_mask)
        tgt = tgt + sa_out
        ca_out, cross_weights = self.cross_attn(self.ln2(tgt), memory, memory)
        tgt = tgt + ca_out
        tgt = tgt + self.ffn(self.ln3(tgt))
        return tgt, cross_weights


class TinyWhisperTransformer(nn.Module):
    """Pedagogical encoder–decoder Whisper mirror: 2x Conv1d stem + Transformer AED.

    Downsamples input log-Mel frames by stride 2 (mimicking Whisper's 3000 -> 1500 frames),
    injects fixed sinusoidal positional encodings in the encoder and learned embeddings
    in the autoregressive decoder, and exposes cross-attention alignment matrices.
    """

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 2,
        vocab_size: int = 64,
        max_text_len: int = 128,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.enc_layers = nn.ModuleList(
            [SpeechEncoderLayer(d_model, n_heads, 2 * d_model) for _ in range(num_layers)]
        )
        self.enc_ln = nn.LayerNorm(d_model)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.dec_pos = nn.Parameter(torch.randn(1, max_text_len, d_model) * 0.02)
        self.dec_layers = nn.ModuleList(
            [SpeechDecoderLayer(d_model, n_heads, 2 * d_model) for _ in range(num_layers)]
        )
        self.dec_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def encode(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, n_mels, T)`` log-Mel features to ``(B, T//2, d_model)`` states."""
        x = F.gelu(self.conv1(log_mel))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        pe = sinusoidal_positional_encoding(x.shape[1], x.shape[2]).to(x.device)
        x = x + pe[None, :, :]
        for layer in self.enc_layers:
            x, _ = layer(x)
        return self.enc_ln(x)

    def decode(
        self,
        token_ids: torch.Tensor,
        enc_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode causal token sequence returning logits ``(B, U, V)`` and last cross-attn."""
        u_len = token_ids.shape[1]
        x = self.tok_emb(token_ids) + self.dec_pos[:, :u_len, :]
        mask = torch.triu(
            torch.ones(u_len, u_len, dtype=torch.bool, device=token_ids.device),
            diagonal=1,
        )[None, None, :, :]
        cross_w = torch.empty(0)
        for layer in self.dec_layers:
            x, cross_w = layer(x, enc_hidden, causal_mask=mask)
        logits = self.lm_head(self.dec_ln(x))
        return logits, cross_w

    def forward(
        self,
        log_mel: torch.Tensor,
        decoder_input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc_hidden = self.encode(log_mel)
        return self.decode(decoder_input_ids, enc_hidden)

    @torch.no_grad()
    def greedy_generate(
        self,
        log_mel: torch.Tensor,
        bos_id: int = 1,
        eos_id: int = 2,
        max_steps: int = 20,
    ) -> tuple[list[int], torch.Tensor]:
        """Autoregressively decode a single utterance via greedy search."""
        enc_hidden = self.encode(log_mel[:1])
        tokens = torch.tensor([[bos_id]], dtype=torch.long, device=log_mel.device)
        cross_w = torch.empty(0)
        for _ in range(max_steps):
            logits, cross_w = self.decode(tokens, enc_hidden)
            next_tok = int(torch.argmax(logits[0, -1], dim=-1).item())
            tokens = torch.cat(
                [tokens, torch.tensor([[next_tok]], dtype=torch.long, device=log_mel.device)],
                dim=1,
            )
            if next_tok == eos_id:
                break
        return tokens[0].tolist(), cross_w


def transcribe_with_whisper(
    audio: np.ndarray,
    sample_rate: int = 16000,
    model_id: str = "openai/whisper-tiny",
    language: str | None = None,
    task: str = "transcribe",
) -> dict[str, Any]:
    """Optional production Hugging Face Whisper transcription (requires ``uv sync --extra asr``)."""
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "transcribe_with_whisper requires the optional 'asr' extra. "
            "Install it with: uv sync --extra asr"
        ) from exc

    processor = transformers.WhisperProcessor.from_pretrained(model_id)
    model = transformers.WhisperForConditionalGeneration.from_pretrained(model_id)
    inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
    gen_kwargs: dict[str, Any] = {"task": task}
    if language is not None:
        gen_kwargs["language"] = language
    predicted_ids = model.generate(inputs.input_features, **gen_kwargs)
    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return {"model_id": model_id, "language": language, "task": task, "text": text}
