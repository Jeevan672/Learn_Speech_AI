"""Part V (Indic Track): Unicode NFC/NFD normalization inspection, akṣara segmentation, and transliteration."""

from __future__ import annotations

import importlib
import unicodedata

from speech_ai.phase2_asr.multilingual import romanize_indic_text
from speech_ai.phase3_tts.text_frontend import hindi_word_to_phonemes, telugu_word_to_phonemes


def inspect_unicode_normalization(text: str) -> dict[str, object]:
    """Compare raw, NFC, and NFD codepoint sequences to expose canonical equivalence traps."""
    nfc = unicodedata.normalize("NFC", text)
    nfd = unicodedata.normalize("NFD", text)
    return {
        "input": text,
        "nfc": nfc,
        "nfd": nfd,
        "nfc_codepoints": [f"U+{ord(c):04X}" for c in nfc],
        "nfd_codepoints": [f"U+{ord(c):04X}" for c in nfd],
        "differs_nfc_nfd": nfc != nfd,
        "raw_matches_nfc": text == nfc,
    }


def split_indic_aksharas(word: str) -> list[str]:
    """Group Devanagari or Telugu Unicode characters into visual akṣara (orthographic syllable) clusters."""
    nfc = unicodedata.normalize("NFC", word.strip())
    if not nfc:
        return []

    aksharas: list[str] = []
    viramas = {"्", "్"}
    combining_marks = {"ँ", "ं", "ः", "़", "ం", "ః"}
    current = ""
    i = 0

    while i < len(nfc):
        ch = nfc[i]
        cat = unicodedata.category(ch)
        is_virama_join = len(current) > 0 and current[-1] in viramas
        is_mark = cat.startswith("M") or ch in combining_marks

        if not current:
            current = ch
        elif is_virama_join or is_mark:
            current += ch
        else:
            aksharas.append(current)
            current = ch
        i += 1

    if current:
        aksharas.append(current)
    return aksharas


def transliterate_with_backend(text: str, lang: str = "te") -> dict[str, object]:
    """Transliterate Hindi/Telugu text using optional ``indicnlp`` if installed, with verified pure-Python fallback."""
    nfc = unicodedata.normalize("NFC", text)
    try:
        translit = importlib.import_module("indicnlp.transliterate.unicode_transliterate")
        itrans = translit.UnicodeIndicTransliterator.transliterate(nfc, lang, "en")
        backend = "indic-nlp-library"
    except ImportError:
        itrans = romanize_indic_text(nfc)
        backend = "built-in-fallback"

    if lang == "hi":
        ipa_words = [hindi_word_to_phonemes(w) for w in nfc.split()]
    elif lang == "te":
        ipa_words = [telugu_word_to_phonemes(w) for w in nfc.split()]
    else:
        ipa_words = []

    return {
        "backend": backend,
        "nfc_text": nfc,
        "romanized": itrans,
        "aksharas": [split_indic_aksharas(w) for w in nfc.split()],
        "ipa_by_word": ipa_words,
    }
