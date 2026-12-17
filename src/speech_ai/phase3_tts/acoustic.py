"""Chapter 11: Acoustic TTS models from scratch (Tacotron 2 with Location-Sensitive Attention & FastSpeech 2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocationSensitiveAttention(nn.Module):
    """Tacotron 2 Location-Sensitive Attention combining query/key content with cumulative alignment filters."""

    def __init__(self, query_dim: int, memory_dim: int, attn_dim: int = 64, filters: int = 16, kernel: int = 15) -> None:
        super().__init__()
        self.query_proj = nn.Linear(query_dim, attn_dim, bias=False)
        self.memory_proj = nn.Linear(memory_dim, attn_dim, bias=False)
        self.location_conv = nn.Conv1d(2, filters, kernel_size=kernel, padding=(kernel - 1) // 2, bias=False)
        self.location_proj = nn.Linear(filters, attn_dim, bias=False)
        self.score_vec = nn.Linear(attn_dim, 1, bias=True)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        attn_prev: torch.Tensor,
        attn_cum: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one decoder step context vector ``(B, D)`` and weights ``(B, N_text)``."""
        loc_cat = torch.stack([attn_prev, attn_cum], dim=1)  # (B, 2, N_text)
        loc_feats = self.location_conv(loc_cat).transpose(1, 2)  # (B, N_text, filters)
        energies = self.score_vec(
            torch.tanh(self.query_proj(query).unsqueeze(1) + self.memory_proj(memory) + self.location_proj(loc_feats))
        ).squeeze(-1)  # (B, N_text)
        weights = F.softmax(energies, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class TinyTacotron2(nn.Module):
    """Pedagogical Tacotron 2 implementing Prenet, Location-Sensitive Attention, Decoder LSTM, and Stop Gate."""

    def __init__(self, vocab_size: int, n_mels: int = 80, d_model: int = 64, prenet_dim: int = 32) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.enc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.enc_lstm = nn.LSTM(d_model, d_model // 2, batch_first=True, bidirectional=True)

        # Tacotron 2 keeps prenet dropout active even during eval() for autoregressive robustness
        self.prenet_l1 = nn.Linear(n_mels, prenet_dim)
        self.prenet_l2 = nn.Linear(prenet_dim, prenet_dim)

        self.attn = LocationSensitiveAttention(query_dim=d_model, memory_dim=d_model, attn_dim=d_model)
        self.attn_lstm = nn.LSTMCell(prenet_dim + d_model, d_model)
        self.dec_lstm = nn.LSTMCell(d_model * 2, d_model)
        self.mel_proj = nn.Linear(d_model * 2, n_mels)
        self.stop_proj = nn.Linear(d_model * 2, 1)
        self.postnet = nn.Sequential(
            nn.Conv1d(n_mels, d_model, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Conv1d(d_model, n_mels, kernel_size=5, padding=2),
        )

    def _prenet(self, mel_frame: torch.Tensor) -> torch.Tensor:
        h = F.dropout(F.relu(self.prenet_l1(mel_frame)), p=0.5, training=True)
        return F.dropout(F.relu(self.prenet_l2(h)), p=0.5, training=True)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens).transpose(1, 2)  # (B, D, N)
        x = self.enc_conv(x).transpose(1, 2)
        out, _ = self.enc_lstm(x)
        return out

    def forward(
        self,
        tokens: torch.Tensor,
        target_mels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced training pass. ``target_mels`` shape ``(B, n_mels, T)``."""
        memory = self.encode_text(tokens)
        batch, _, t_steps = target_mels.shape
        n_text = memory.shape[1]
        device = memory.device

        attn_h = torch.zeros(batch, self.d_model, device=device)
        attn_c = torch.zeros(batch, self.d_model, device=device)
        dec_h = torch.zeros(batch, self.d_model, device=device)
        dec_c = torch.zeros(batch, self.d_model, device=device)
        context = torch.zeros(batch, self.d_model, device=device)
        attn_w = torch.zeros(batch, n_text, device=device)
        attn_cum = torch.zeros(batch, n_text, device=device)

        prev_frame = torch.zeros(batch, self.n_mels, device=device)
        mels_pre, stops, align_hist = [], [], []
        for t in range(t_steps):
            pn = self._prenet(prev_frame)
            attn_h, attn_c = self.attn_lstm(torch.cat([pn, context], dim=-1), (attn_h, attn_c))
            context, attn_w = self.attn(attn_h, memory, attn_w, attn_cum)
            attn_cum = attn_cum + attn_w
            dec_h, dec_c = self.dec_lstm(torch.cat([attn_h, context], dim=-1), (dec_h, dec_c))
            proj_in = torch.cat([dec_h, context], dim=-1)
            mels_pre.append(self.mel_proj(proj_in))
            stops.append(self.stop_proj(proj_in).squeeze(-1))
            align_hist.append(attn_w)
            prev_frame = target_mels[:, :, t]

        mel_before = torch.stack(mels_pre, dim=2)  # (B, n_mels, T)
        mel_after = mel_before + self.postnet(mel_before)
        stop_logits = torch.stack(stops, dim=1)  # (B, T)
        alignments = torch.stack(align_hist, dim=1)  # (B, T, N_text)
        return mel_before, mel_after, stop_logits, alignments

    @torch.no_grad()
    def infer(
        self,
        tokens: torch.Tensor,
        max_steps: int = 80,
        stop_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive inference halting once stop-gate exceeds ``stop_threshold`` or ``max_steps``."""
        memory = self.encode_text(tokens)
        batch, n_text, _ = memory.shape
        device = memory.device
        attn_h = torch.zeros(batch, self.d_model, device=device)
        attn_c = torch.zeros(batch, self.d_model, device=device)
        dec_h = torch.zeros(batch, self.d_model, device=device)
        dec_c = torch.zeros(batch, self.d_model, device=device)
        context = torch.zeros(batch, self.d_model, device=device)
        attn_w = torch.zeros(batch, n_text, device=device)
        attn_cum = torch.zeros(batch, n_text, device=device)
        prev_frame = torch.zeros(batch, self.n_mels, device=device)

        frames, stops, alignments = [], [], []
        for _ in range(max_steps):
            pn = self._prenet(prev_frame)
            attn_h, attn_c = self.attn_lstm(torch.cat([pn, context], dim=-1), (attn_h, attn_c))
            context, attn_w = self.attn(attn_h, memory, attn_w, attn_cum)
            attn_cum = attn_cum + attn_w
            dec_h, dec_c = self.dec_lstm(torch.cat([attn_h, context], dim=-1), (dec_h, dec_c))
            proj_in = torch.cat([dec_h, context], dim=-1)
            mel_t = self.mel_proj(proj_in)
            stop_prob = torch.sigmoid(self.stop_proj(proj_in).squeeze(-1))
            frames.append(mel_t)
            stops.append(stop_prob)
            alignments.append(attn_w)
            prev_frame = mel_t
            if bool((stop_prob >= stop_threshold).all()):
                break

        mel_before = torch.stack(frames, dim=2)
        mel_after = mel_before + self.postnet(mel_before)
        return mel_after, torch.stack(alignments, dim=1), torch.stack(stops, dim=1)


def length_regulate(
    encoder_out: torch.Tensor,
    durations: torch.Tensor,
    max_len: int | None = None,
) -> torch.Tensor:
    """Expand phoneme states ``(B, N, D)`` by integer frame counts ``durations`` ``(B, N)`` -> ``(B, T, D)``."""
    batch, _, dim = encoder_out.shape
    expanded: list[torch.Tensor] = []
    longest = 0
    for b in range(batch):
        d_b = durations[b].long().clamp(min=0)
        rep = torch.repeat_interleave(encoder_out[b], d_b, dim=0)
        expanded.append(rep)
        longest = max(longest, rep.shape[0])

    target_t = max_len if max_len is not None else max(longest, 1)
    out = encoder_out.new_zeros((batch, target_t, dim))
    for b, rep in enumerate(expanded):
        length = min(rep.shape[0], target_t)
        if length > 0:
            out[b, :length] = rep[:length]
    return out


class VariancePredictor(nn.Module):
    """FastSpeech 2 2-layer 1D Conv + LayerNorm scalar predictor for log-duration, F0 pitch, or energy."""

    def __init__(self, d_model: int, filter_size: int = 64, kernel_size: int = 3) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, filter_size, kernel_size, padding=pad)
        self.norm1 = nn.LayerNorm(filter_size)
        self.conv2 = nn.Conv1d(filter_size, filter_size, kernel_size, padding=pad)
        self.norm2 = nn.LayerNorm(filter_size)
        self.proj = nn.Linear(filter_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        h = self.norm1(h)
        h = F.relu(self.conv2(h.transpose(1, 2))).transpose(1, 2)
        h = self.norm2(h)
        return self.proj(h).squeeze(-1)  # (B, L)


class VarianceAdaptor(nn.Module):
    """FastSpeech 2 parallel Duration, Pitch (F0), and Energy Variance Adaptor."""

    def __init__(self, d_model: int, n_bins: int = 64) -> None:
        super().__init__()
        self.duration_predictor = VariancePredictor(d_model, d_model)
        self.pitch_predictor = VariancePredictor(d_model, d_model)
        self.energy_predictor = VariancePredictor(d_model, d_model)
        self.pitch_bins = nn.Parameter(torch.linspace(-2.0, 2.0, n_bins - 1), requires_grad=False)
        self.energy_bins = nn.Parameter(torch.linspace(-2.0, 2.0, n_bins - 1), requires_grad=False)
        self.pitch_emb = nn.Embedding(n_bins, d_model)
        self.energy_emb = nn.Embedding(n_bins, d_model)

    def forward(
        self,
        x: torch.Tensor,
        duration_target: torch.Tensor | None = None,
        pitch_target: torch.Tensor | None = None,
        energy_target: torch.Tensor | None = None,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_dur_pred = self.duration_predictor(x)
        if duration_target is not None:
            dur_rounded = duration_target.long().clamp(min=1)
        else:
            dur_rounded = torch.round((torch.exp(log_dur_pred) - 1.0).clamp(min=0.0) * duration_control).long().clamp(min=1)

        # Predict pitch/energy at expanded frame level (FastSpeech 2 §2.2 alignment with audio)
        x_exp = length_regulate(x, dur_rounded)
        pitch_pred = self.pitch_predictor(x_exp) * pitch_control
        pitch_used = pitch_target if pitch_target is not None else pitch_pred
        pitch_ids = torch.bucketize(pitch_used, self.pitch_bins)
        x_exp = x_exp + self.pitch_emb(pitch_ids)

        energy_pred = self.energy_predictor(x_exp) * energy_control
        energy_used = energy_target if energy_target is not None else energy_pred
        energy_ids = torch.bucketize(energy_used, self.energy_bins)
        x_exp = x_exp + self.energy_emb(energy_ids)

        return x_exp, log_dur_pred, pitch_pred, energy_pred


class TinyFastSpeech2(nn.Module):
    """Non-autoregressive Feed-Forward Transformer + VarianceAdaptor producing Mel frames in parallel."""

    def __init__(self, vocab_size: int, n_mels: int = 80, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True)
        dec_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.variance_adaptor = VarianceAdaptor(d_model)
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=2)
        self.mel_linear = nn.Linear(d_model, n_mels)

    def forward(
        self,
        tokens: torch.Tensor,
        duration_target: torch.Tensor | None = None,
        pitch_target: torch.Tensor | None = None,
        energy_target: torch.Tensor | None = None,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder(self.embedding(tokens))
        adapted, log_dur, pitch_pred, energy_pred = self.variance_adaptor(
            enc,
            duration_target=duration_target,
            pitch_target=pitch_target,
            energy_target=energy_target,
            duration_control=duration_control,
            pitch_control=pitch_control,
            energy_control=energy_control,
        )
        mel = self.mel_linear(self.decoder(adapted)).transpose(1, 2)  # (B, n_mels, T)
        return {
            "mel": mel,
            "log_duration": log_dur,
            "pitch": pitch_pred,
            "energy": energy_pred,
        }
