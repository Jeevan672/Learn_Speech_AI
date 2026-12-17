"""Part V (Indic Track): Native & Romanized te-en / hi-en code-switching analysis and bilingual TTS routing."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from speech_ai.phase2_asr.multilingual import (
    classify_char_script,
    compute_code_switch_metrics,
    detect_script_segments,
    mixed_script_cer,
)
from speech_ai.phase3_tts.text_frontend import multilingual_text_to_phonemes

_COMMON_ROMANIZED_HI = {
    "aaj", "achha", "acha", "aur", "baat", "bahut", "bhai", "bhi", "chal", "chalo",
    "dekho", "hai", "haan", "hum", "kaam", "kab", "kal", "kar", "karo", "kya",
    "kyunki", "lekin", "mein", "mera", "mere", "nahi", "namaste", "par", "raha",
    "sab", "se", "theek", "tum", "yaar", "yeh",
}

_COMMON_ROMANIZED_TE = {
    "amma", "andaru", "annaya", "avunu", "bagundi", "baagundi", "cheppu", "chestunnanu",
    "cheyyi", "chala", "choodu", "ela", "emi", "entha", "ikkada", "inka", "kaadu",
    "kavali", "ledu", "manam", "manchi", "meeku", "miru", "namaskaram", "nenu",
    "nuvvu", "oka", "padandi", "randi", "sari", "telugu", "undi", "vachanu", "vellu",
}


@dataclass(frozen=True)
class TaggedWord:
    token: str
    tag: str  # en | hi | te | other
    source: str  # native-script | romanized-lexicon | latin-default


def tag_codeswitched_tokens(text: str) -> list[TaggedWord]:
    """Tag words across native scripts (en/hi/te) plus Romanized Hinglish/Tenglish markers."""
    tagged: list[TaggedWord] = []
    for raw in unicodedata.normalize("NFC", text).split():
        cleaned = raw.strip(".,!?;:\"'()[]{}")
        scripts = {classify_char_script(c) for c in cleaned if classify_char_script(c) != "other"}
        if "telugu" in scripts:
            tagged.append(TaggedWord(token=raw, tag="te", source="native-script"))
        elif "devanagari" in scripts:
            tagged.append(TaggedWord(token=raw, tag="hi", source="native-script"))
        elif "latin" in scripts:
            low = cleaned.lower()
            if low in _COMMON_ROMANIZED_TE:
                tagged.append(TaggedWord(token=raw, tag="te", source="romanized-lexicon"))
            elif low in _COMMON_ROMANIZED_HI:
                tagged.append(TaggedWord(token=raw, tag="hi", source="romanized-lexicon"))
            else:
                tagged.append(TaggedWord(token=raw, tag="en", source="latin-default"))
        else:
            tagged.append(TaggedWord(token=raw, tag="other", source="punctuation-or-number"))
    return tagged


def analyze_bilingual_utterance(text: str, reference: str | None = None) -> dict[str, object]:
    """Analyze script spans, CMI, word-level language tags, multilingual phonemes, and optional mixed CER."""
    spans = detect_script_segments(text)
    native_cmi = compute_code_switch_metrics(text)
    tagged = tag_codeswitched_tokens(text)
    lang_counts: dict[str, int] = {}
    for item in tagged:
        if item.tag != "other":
            lang_counts[item.tag] = lang_counts.get(item.tag, 0) + 1

    total_tagged = sum(lang_counts.values())
    word_cmi = (
        round(100.0 * (1.0 - max(lang_counts.values()) / float(total_tagged)), 2)
        if total_tagged > 0
        else 0.0
    )
    switches = 0
    seq = [t.tag for t in tagged if t.tag != "other"]
    for i in range(1, len(seq)):
        if seq[i] != seq[i - 1]:
            switches += 1

    out: dict[str, object] = {
        "script_spans": [(s.script, s.text) for s in spans],
        "native_script_metrics": native_cmi,
        "word_tags": [(t.token, t.tag, t.source) for t in tagged],
        "word_cmi_including_romanized": word_cmi,
        "word_switch_points": switches,
        "tts_phonemes": multilingual_text_to_phonemes(text),
    }
    if reference is not None:
        out["cer"] = mixed_script_cer(reference, text)
    return out
