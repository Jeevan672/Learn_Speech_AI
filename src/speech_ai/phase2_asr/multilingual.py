"""Chapter 8 & Part V: Multilingual ASR, LID, code-switching (en/hi/te), and checkpoint audits."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np

from speech_ai.common.metrics import character_error_rate

CHECKPOINT_LANGUAGE_SUPPORT: dict[str, dict[str, object]] = {
    "openai/whisper-small": {
        "family": "Whisper AED (244M)",
        "supported": {"en", "hi", "te"},
        "notes": "99-language multilingual Whisper compact checkpoint suited for single-GPU LoRA fine-tuning on hi/te.",
    },
    "openai/whisper-large-v3": {
        "family": "Whisper AED",
        "supported": {"en", "hi", "te"},
        "notes": "99+ languages trained with weak supervision; verify quality per Indic domain (WER differs by script).",
    },
    "facebook/mms-1b-all": {
        "family": "MMS Adapter CTC (Pratap et al., 2023)",
        "supported": {"en", "hi", "te"},
        "notes": "Explicit per-language adapter heads (eng, hin, tel) across 1,100+ languages.",
    },
    "facebook/wav2vec2-xls-r-300m": {
        "family": "XLS-R Pretrained SSL Backbone",
        "supported": {"en", "hi", "te"},
        "notes": "Requires task fine-tuning (CTC/Transducer head) in target scripts; no out-of-the-box ASR head.",
    },
    "Qwen/Qwen3-ASR-example": {
        "family": "Multilingual LLM-ASR",
        "supported": {"en", "hi"},
        "notes": "Published language list includes English and Hindi but NOT Telugu—illustrates why checkpoint audits are mandatory.",
    },
    "Qwen/Qwen3-TTS-example": {
        "family": "Multilingual Neural TTS",
        "supported": {"en"},
        "notes": "Published 10-language list excludes Indian languages (hi, te)—do not infer Indic coverage from 'multilingual'.",
    },
}


def verify_checkpoint_languages(
    checkpoint_id: str,
    required_languages: tuple[str, ...] = ("en", "hi", "te"),
) -> dict[str, object]:
    """Validate target languages against the static local checkpoint catalog.

    Note: Checks ``CHECKPOINT_LANGUAGE_SUPPORT`` locally rather than querying live Hugging Face
    Hub model cards or checkpoint tokenizer configs. For production verification, pin the model
    revision and inspect the actual checkpoint config/tokenizer directly.
    """
    if checkpoint_id not in CHECKPOINT_LANGUAGE_SUPPORT:
        raise KeyError(f"Unknown checkpoint '{checkpoint_id}' in local audit catalog")
    entry = CHECKPOINT_LANGUAGE_SUPPORT[checkpoint_id]
    supported = set(entry["supported"])  # type: ignore[arg-type]
    missing = [lang for lang in required_languages if lang not in supported]
    return {
        "checkpoint": checkpoint_id,
        "family": entry["family"],
        "required": list(required_languages),
        "covered": [lang for lang in required_languages if lang in supported],
        "missing": missing,
        "all_covered": len(missing) == 0,
        "notes": entry["notes"],
    }


class CosinePrototypeLID:
    """Acoustic Language Identification via unit-normalized embedding centroids per language."""

    def __init__(self) -> None:
        self.centroids: dict[str, np.ndarray] = {}

    def fit(self, embeddings: np.ndarray, labels: list[str]) -> None:
        """Fit L2-normalized class prototypes from frame/utterance embeddings ``(N, D)``."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != len(labels):
            raise ValueError("embeddings must match labels count")
        norms = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
        x_norm = x / norms

        self.centroids = {}
        for lang in sorted(set(labels)):
            cls_vecs = x_norm[[i for i, y in enumerate(labels) if y == lang]]
            mean_vec = cls_vecs.mean(axis=0)
            self.centroids[lang] = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-12)

    def predict_proba(self, embeddings: np.ndarray, temperature: float = 0.15) -> list[dict[str, float]]:
        """Return softmax probabilities over languages for each utterance embedding."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        x_norm = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
        langs = sorted(self.centroids.keys())
        mat = np.stack([self.centroids[k] for k in langs], axis=0)  # (L, D)
        sims = (x_norm @ mat.T) / max(temperature, 1e-6)
        sims -= sims.max(axis=1, keepdims=True)
        exps = np.exp(sims)
        probs = exps / exps.sum(axis=1, keepdims=True)
        return [{lang: float(probs[row, j]) for j, lang in enumerate(langs)} for row in range(len(x))]

    def predict(self, embeddings: np.ndarray) -> list[str]:
        probs = self.predict_proba(embeddings)
        return [max(p.items(), key=lambda kv: kv[1])[0] for p in probs]


def classify_char_script(ch: str) -> str:
    """Classify a single Unicode character into Latin, Devanagari, Telugu, or Other."""
    code = ord(ch)
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
        return "latin"
    if 0x0900 <= code <= 0x097F:
        return "devanagari"
    if 0x0C00 <= code <= 0x0C7F:
        return "telugu"
    return "other"


@dataclass(frozen=True)
class ScriptSpan:
    script: str
    text: str


def detect_script_segments(text: str) -> list[ScriptSpan]:
    """Segment mixed-script text (e.g., te-en, hi-en) into contiguous script runs."""
    spans: list[ScriptSpan] = []
    cur_script: str | None = None
    buf: list[str] = []

    for ch in text:
        sc = classify_char_script(ch)
        if sc == "other":
            if buf:
                buf.append(ch)
            continue
        if cur_script is None:
            cur_script = sc
            buf.append(ch)
        elif sc == cur_script:
            buf.append(ch)
        else:
            spans.append(ScriptSpan(script=cur_script, text="".join(buf).strip()))
            cur_script = sc
            buf = [ch]
    if cur_script is not None and buf:
        spans.append(ScriptSpan(script=cur_script, text="".join(buf).strip()))
    return [s for s in spans if s.text]


def compute_code_switch_metrics(text: str) -> dict[str, object]:
    """Compute word-level script distribution, switch-point count, and Code-Mixing Index (CMI)."""
    words = text.strip().split()
    if not words:
        return {"token_count": 0, "switch_points": 0, "cmi": 0.0, "script_counts": {}}

    word_scripts: list[str] = []
    counts: dict[str, int] = {}
    for w in words:
        sc_votes: dict[str, int] = {}
        for ch in w:
            sc = classify_char_script(ch)
            if sc != "other":
                sc_votes[sc] = sc_votes.get(sc, 0) + 1
        dom = max(sc_votes.items(), key=lambda kv: kv[1])[0] if sc_votes else "other"
        if dom != "other":
            word_scripts.append(dom)
            counts[dom] = counts.get(dom, 0) + 1

    total = len(word_scripts)
    if total == 0:
        return {"token_count": len(words), "switch_points": 0, "cmi": 0.0, "script_counts": {}}

    switches = sum(1 for i in range(1, total) if word_scripts[i] != word_scripts[i - 1])
    max_lang = max(counts.values())
    cmi = 100.0 * (1.0 - max_lang / float(total))
    return {
        "token_count": total,
        "switch_points": switches,
        "cmi": round(cmi, 2),
        "script_counts": counts,
    }


_INDIC_ROMAN_MAP: dict[str, str] = {
    # Devanagari core consonants, vowels & matras for diagnostic transliteration
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "्": "",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ट": "T", "ठ": "Th", "ड": "D", "ण": "N",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b",
    "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "Sh", "स": "s", "ह": "h",
    # Telugu core consonants, vowels & matras
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ii", "ఉ": "u", "ఊ": "uu", "ఎ": "e", "ఏ": "ee", "ఒ": "o", "ఓ": "oo",
    "ా": "aa", "ి": "i", "ీ": "ii", "ు": "u", "ూ": "uu", "ె": "e", "ే": "ee", "ొ": "o", "ో": "oo", "ం": "m", "్": "",
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "చ": "ch", "జ": "j", "ట": "T", "ఠ": "Th", "డ": "D", "ణ": "N",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n", "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh",
    "మ": "m", "య": "y", "ర": "r", "ల": "l", "ళ": "L", "వ": "v", "శ": "sh", "ష": "Sh", "స": "s", "హ": "h",
}


def romanize_indic_text(text: str) -> str:
    """Lightweight character transliteration preview mapping Hindi (hi) and Telugu (te) codepoints to ASCII/ITRANS."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        out.append(_INDIC_ROMAN_MAP.get(ch, ch))
    return "".join(out)


def mixed_script_cer(reference: str, hypothesis: str) -> dict[str, float]:
    """Evaluate native-script CER cleanly with NFC Unicode normalization."""
    ref_nfc = unicodedata.normalize("NFC", reference.strip())
    hyp_nfc = unicodedata.normalize("NFC", hypothesis.strip())
    return {
        "native_cer": character_error_rate(ref_nfc, hyp_nfc),
        "romanized_cer": character_error_rate(
            romanize_indic_text(ref_nfc).lower(),
            romanize_indic_text(hyp_nfc).lower(),
        ),
    }
