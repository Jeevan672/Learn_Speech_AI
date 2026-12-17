"""Chapter 7: ASR Fine-Tuning, Character & BPE Tokenizers, CTC Prefix Beam Search, and LoRA."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class CharacterTokenizer:
    """Unicode code-point character & space tokenizer for multilingual CTC ASR.

    Normalizes inputs to Unicode ``NFC`` by default so canonically equivalent sequences
    (e.g., Devanagari ``U+0958`` vs. ``U+0915 + U+093C``, or Telugu ``U+0C15 + U+0C48``
    vs. ``U+0C15 + U+0C46 + U+0C56``) tokenize identically. Note that this operates over
    Unicode code points rather than multi-codepoint Indic akshara / grapheme clusters
    (see ``speech_ai.phase5_indic.segment_aksharas``).
    """

    def __init__(
        self,
        vocab_chars: str | list[str],
        normalize_nfc: bool = True,
        strip_whitespace: bool = True,
    ) -> None:
        self.blank_token = "<blank>"
        self.unk_token = "<unk>"
        self.space_token = "|"
        self.normalize_nfc = normalize_nfc
        self.strip_whitespace = strip_whitespace
        raw_vocab = (
            unicodedata.normalize("NFC", vocab_chars)
            if isinstance(vocab_chars, str) and normalize_nfc
            else vocab_chars
        )
        base = [self.blank_token, self.unk_token, self.space_token]
        seen = set(base)
        for ch in raw_vocab:
            norm_ch = unicodedata.normalize("NFC", ch) if normalize_nfc else ch
            for sub_ch in norm_ch:
                c = self.space_token if sub_ch == " " else sub_ch
                if c not in seen:
                    base.append(c)
                    seen.add(c)
        self.id_to_token: list[str] = base
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(base)}
        self.blank_id = 0
        self.unk_id = 1
        self.space_id = 2

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str) -> list[int]:
        clean = unicodedata.normalize("NFC", text) if self.normalize_nfc else text
        if self.strip_whitespace:
            clean = clean.strip()
        ids: list[int] = []
        for ch in clean:
            tok = self.space_token if ch == " " else ch
            ids.append(self.token_to_id.get(tok, self.unk_id))
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        chars: list[str] = []
        for idx in ids:
            if not (0 <= idx < len(self.id_to_token)):
                continue
            tok = self.id_to_token[idx]
            if skip_special and tok == self.blank_token:
                continue
            if skip_special and tok == self.unk_token:
                continue
            chars.append(" " if tok == self.space_token else tok)
        out = "".join(chars)
        return out.strip() if self.strip_whitespace else out


class BytePairEncoder:
    """From-scratch BPE subword learner and tokenizer (Sennrich et al., 2016)."""

    def __init__(self) -> None:
        self.merges: list[tuple[str, str]] = []
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []

    def train(self, corpus: list[str], target_vocab_size: int = 80) -> None:
        """Learn greedy most-frequent adjacent pair merges over whitespace words."""
        word_freqs: Counter[tuple[str, ...]] = Counter()
        alphabet: set[str] = set()
        for line in corpus:
            for word in line.strip().split():
                symbols = tuple(list(word) + ["</w>"])
                word_freqs[symbols] += 1
                alphabet.update(symbols)

        vocab = ["<unk>", "<pad>"] + sorted(alphabet)
        self.merges = []

        while len(vocab) < target_vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word_syms, freq in word_freqs.items():
                for i in range(len(word_syms) - 1):
                    pair_counts[(word_syms[i], word_syms[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            self.merges.append(best_pair)
            merged_tok = "".join(best_pair)
            if merged_tok not in vocab:
                vocab.append(merged_tok)

            new_freqs: Counter[tuple[str, ...]] = Counter()
            for word_syms, freq in word_freqs.items():
                merged_word: list[str] = []
                i = 0
                while i < len(word_syms):
                    if i + 1 < len(word_syms) and (word_syms[i], word_syms[i + 1]) == best_pair:
                        merged_word.append(merged_tok)
                        i += 2
                    else:
                        merged_word.append(word_syms[i])
                        i += 1
                new_freqs[tuple(merged_word)] += freq
            word_freqs = new_freqs

        self.id_to_token = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}

    def encode_pieces(self, text: str) -> list[str]:
        pieces: list[str] = []
        for word in text.strip().split():
            syms = list(word) + ["</w>"]
            for left, right in self.merges:
                merged: list[str] = []
                i = 0
                while i < len(syms):
                    if i + 1 < len(syms) and syms[i] == left and syms[i + 1] == right:
                        merged.append(left + right)
                        i += 2
                    else:
                        merged.append(syms[i])
                        i += 1
                syms = merged
            pieces.extend(syms)
        return pieces

    def encode(self, text: str) -> list[int]:
        unk_id = self.token_to_id.get("<unk>", 0)
        return [self.token_to_id.get(p, unk_id) for p in self.encode_pieces(text)]

    def decode(self, ids: list[int]) -> str:
        raw = "".join(
            self.id_to_token[i]
            for i in ids
            if 0 <= i < len(self.id_to_token) and self.id_to_token[i] not in ("<unk>", "<pad>")
        )
        return raw.replace("</w>", " ").strip()


class BigramCharLM:
    """Smoothed character bigram language model for shallow-fusion CTC beam rescoring."""

    def __init__(self, texts: list[str], tokenizer: CharacterTokenizer, smoothing: float = 0.25) -> None:
        self.tokenizer = tokenizer
        v_size = tokenizer.vocab_size
        counts = np.full((v_size, v_size), smoothing, dtype=np.float64)
        bos_idx = tokenizer.space_id
        for text in texts:
            prev = bos_idx
            for tok in tokenizer.encode(text):
                counts[prev, tok] += 1.0
                prev = tok
        row_sums = counts.sum(axis=1, keepdims=True)
        self.log_probs = np.log(counts / row_sums)

    def transition_log_prob(self, prefix: tuple[int, ...], next_tok: int) -> float:
        prev = prefix[-1] if prefix else self.tokenizer.space_id
        return float(self.log_probs[prev, next_tok])


def _logsumexp2(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


@dataclass(frozen=True)
class BeamHypothesis:
    tokens: tuple[int, ...]
    score: float
    p_blank: float
    p_nonblank: float


def _accumulate_beam(
    next_beams: dict[tuple[int, ...], list[float]],
    pref: tuple[int, ...],
    pb_add: float,
    pnb_add: float,
) -> None:
    if pref not in next_beams:
        next_beams[pref] = [-math.inf, -math.inf]
    cur_pb, cur_pnb = next_beams[pref]
    if pb_add > -math.inf:
        cur_pb = _logsumexp2(cur_pb, pb_add)
    if pnb_add > -math.inf:
        cur_pnb = _logsumexp2(cur_pnb, pnb_add)
    next_beams[pref] = [cur_pb, cur_pnb]


def ctc_prefix_beam_search(
    log_probs: np.ndarray | torch.Tensor,
    beam_width: int = 8,
    blank_id: int = 0,
    lm_scorer: BigramCharLM | None = None,
    lm_weight: float = 0.3,
    length_bonus: float = 0.0,
) -> list[BeamHypothesis]:
    """Exact log-domain CTC prefix beam search tracking (p_blank, p_nonblank) cleanly."""
    lp = (
        log_probs.detach().cpu().numpy()
        if isinstance(log_probs, torch.Tensor)
        else np.asarray(log_probs, dtype=np.float64)
    )
    t_steps, vocab_size = lp.shape
    # Map prefix -> [p_blank, p_nonblank]
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(t_steps):
        next_beams: dict[tuple[int, ...], list[float]] = {}

        for prefix, (p_b, p_nb) in beams.items():
            p_total = _logsumexp2(p_b, p_nb)
            # 1. Extend with blank -> same prefix, moves mass into p_blank
            _accumulate_beam(next_beams, prefix, p_total + float(lp[t, blank_id]), -math.inf)

            # 2. Extend with non-blank token c
            end_tok = prefix[-1] if prefix else None
            for c in range(vocab_size):
                if c == blank_id:
                    continue
                p_c = float(lp[t, c])
                if c == end_tok:
                    # Repeat without blank stays on same prefix using previous blank mass
                    _accumulate_beam(next_beams, prefix, -math.inf, p_nb + p_c)
                    # Extending prefix with a repeated character requires coming from blank!
                    new_pref = prefix + (c,)
                    lm_add = (
                        lm_weight * lm_scorer.transition_log_prob(prefix, c) + length_bonus
                        if lm_scorer
                        else 0.0
                    )
                    _accumulate_beam(next_beams, new_pref, -math.inf, p_b + p_c + lm_add)
                else:
                    new_pref = prefix + (c,)
                    lm_add = (
                        lm_weight * lm_scorer.transition_log_prob(prefix, c) + length_bonus
                        if lm_scorer
                        else 0.0
                    )
                    _accumulate_beam(next_beams, new_pref, -math.inf, p_total + p_c + lm_add)

        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1]) for k, v in ranked}

    results = [
        BeamHypothesis(
            tokens=k,
            score=_logsumexp2(pb, pnb),
            p_blank=pb,
            p_nonblank=pnb,
        )
        for k, (pb, pnb) in beams.items()
    ]
    results.sort(key=lambda h: h.score, reverse=True)
    return results


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper freezing pretrained Linear weights (Hu et al., 2021)."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be strictly positive (> 0), got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(
            torch.randn(base.in_features, rank, device=base.weight.device, dtype=base.weight.dtype)
            * (1.0 / math.sqrt(rank))
        )
        self.lora_b = nn.Parameter(
            torch.zeros(rank, base.out_features, device=base.weight.device, dtype=base.weight.dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (x @ self.lora_a) @ self.lora_b
        return base_out + delta * self.scaling


def inject_lora(
    model: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "v_proj"),
    rank: int = 4,
    alpha: float = 8.0,
) -> int:
    """Validate targets and freeze model weights before injecting LoRA A/B adapters.

    Raises ``ValueError`` before mutating any parameter if ``rank <= 0`` or if zero
    ``nn.Linear`` submodules match ``target_names``. Records matched module names on
    ``model._lora_injected_modules`` (inspectable via ``injected_lora_modules(model)``)
    and returns the number of adapted layers.
    """
    if rank <= 0:
        raise ValueError(f"LoRA rank must be strictly positive (> 0), got {rank}")

    matches: list[tuple[str, nn.Linear]] = [
        (name, module)
        for name, module in list(model.named_modules())
        if isinstance(module, nn.Linear) and any(name.endswith(t) for t in target_names)
    ]
    if not matches:
        raise ValueError(
            f"No nn.Linear layers matched target_names={target_names}; model parameters left unchanged."
        )

    for p in model.parameters():
        p.requires_grad_(False)

    injected_names: list[str] = []
    for name, module in matches:
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, LoRALinear(module, rank=rank, alpha=alpha))
        injected_names.append(name)

    model._lora_injected_modules = tuple(injected_names)  # type: ignore[attr-defined]
    return len(injected_names)


def injected_lora_modules(model: nn.Module) -> list[str]:
    """Return the module names wrapped by ``LoRALinear`` adapters."""
    return [name for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]


def count_trainable_parameters(model: nn.Module) -> dict[str, float | int]:
    """Return total parameters, trainable parameters, and trainable percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(total, 1)
    return {"total": total, "trainable": trainable, "trainable_pct": round(pct, 3)}
