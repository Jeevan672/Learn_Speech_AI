"""Chapter 10: Text normalization, English ARPAbet/CMUdict fallback, Hindi schwa deletion, and Telugu akṣara G2P.

Pure-Python by default; optional ``espnet-g2p-en``, ``phonemizer``/``espeak-ng``, and ``indic-nlp-library``
remain strictly lazy-imported so all core textbook labs and tests work offline.
"""

from __future__ import annotations

import importlib
import re
import unicodedata

from speech_ai.phase2_asr.multilingual import classify_char_script

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_ABBREVIATIONS: dict[str, str] = {
    "dr.": "doctor",
    "mr.": "mister",
    "mrs.": "missus",
    "ms.": "miz",
    "prof.": "professor",
    "st.": "saint",
    "etc.": "et cetera",
    "e.g.": "for example",
    "i.e.": "that is",
    "khz": "kilohertz",
    "hz": "hertz",
    "ms": "milliseconds",
}

# Core North American English ARPAbet lexicon matching CMUdict stress conventions (0/1/2)
ENGLISH_CORE_LEXICON: dict[str, list[str]] = {
    "speech": ["S", "P", "IY1", "CH"],
    "ai": ["EY1", "AY1"],
    "learn": ["L", "ER1", "N"],
    "from": ["F", "R", "AH1", "M"],
    "scratch": ["S", "K", "R", "AE1", "CH"],
    "hello": ["HH", "AH0", "L", "OW1"],
    "world": ["W", "ER1", "L", "D"],
    "sound": ["S", "AW1", "N", "D"],
    "voice": ["V", "OY1", "S"],
    "text": ["T", "EH1", "K", "S", "T"],
    "to": ["T", "UW1"],
    "synthesis": ["S", "IH1", "N", "TH", "AH0", "S", "AH0", "S"],
    "the": ["DH", "AH0"],
    "a": ["AH0"],
    "an": ["AE1", "N"],
    "and": ["AE1", "N", "D"],
    "is": ["IH1", "Z"],
    "in": ["IH1", "N"],
    "of": ["AH1", "V"],
    "for": ["F", "AO1", "R"],
    "with": ["W", "IH1", "DH"],
    "model": ["M", "AA1", "D", "AH0", "L"],
    "neural": ["N", "UH1", "R", "AH0", "L"],
    "mel": ["M", "EH1", "L"],
    "wave": ["W", "EY1", "V"],
    "doctor": ["D", "AA1", "K", "T", "ER0"],
    "mister": ["M", "IH1", "S", "T", "ER0"],
    "dollars": ["D", "AA1", "L", "ER0", "Z"],
    "dollar": ["D", "AA1", "L", "ER0"],
    "rupees": ["R", "UW1", "P", "IY0", "Z"],
    "rupee": ["R", "UW1", "P", "IY0"],
    "percent": ["P", "ER0", "S", "EH1", "N", "T"],
    "point": ["P", "OY1", "N", "T"],
    "zero": ["Z", "IY1", "R", "OW0"],
    "one": ["W", "AH1", "N"],
    "two": ["T", "UW1"],
    "three": ["TH", "R", "IY1"],
    "four": ["F", "AO1", "R"],
    "five": ["F", "AY1", "V"],
    "six": ["S", "IH1", "K", "S"],
    "seven": ["S", "EH1", "V", "AH0", "N"],
    "eight": ["EY1", "T"],
    "nine": ["N", "AY1", "N"],
    "ten": ["T", "EH1", "N"],
    "eleven": ["IH0", "L", "EH1", "V", "AH0", "N"],
    "twelve": ["T", "W", "EH1", "L", "V"],
    "thirteen": ["TH", "ER1", "T", "IY1", "N"],
    "fourteen": ["F", "AO1", "R", "T", "IY1", "N"],
    "fifteen": ["F", "IH1", "F", "T", "IY1", "N"],
    "sixteen": ["S", "IH1", "K", "S", "T", "IY1", "N"],
    "seventeen": ["S", "EH1", "V", "AH0", "N", "T", "IY1", "N"],
    "eighteen": ["EY1", "T", "IY1", "N"],
    "nineteen": ["N", "AY1", "N", "T", "IY1", "N"],
    "twenty": ["T", "W", "EH1", "N", "T", "IY0"],
    "thirty": ["TH", "ER1", "T", "IY0"],
    "forty": ["F", "AO1", "R", "T", "IY0"],
    "fifty": ["F", "IH1", "F", "T", "IY0"],
    "sixty": ["S", "IH1", "K", "S", "T", "IY0"],
    "seventy": ["S", "EH1", "V", "AH0", "N", "T", "IY0"],
    "eighty": ["EY1", "T", "IY0"],
    "ninety": ["N", "AY1", "N", "T", "IY0"],
    "hundred": ["HH", "AH1", "N", "D", "R", "AH0", "D"],
    "thousand": ["TH", "AW1", "Z", "AH0", "N", "D"],
    "meeting": ["M", "IY1", "T", "IH0", "NG"],
    "start": ["S", "T", "AA1", "R", "T"],
    "let": ["L", "EH1", "T"],
    "us": ["AH1", "S"],
    "go": ["G", "OW1"],
    "hertz": ["HH", "ER1", "T", "S"],
    "kilohertz": ["K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"],
    "milliseconds": ["M", "IH1", "L", "AH0", "S", "EH2", "K", "AH0", "N", "D", "Z"],
    "read": ["R", "IY1", "D"],
    "live": ["L", "AY1", "V"],
    "cat": ["K", "AE1", "T"],
    "dog": ["D", "AO1", "G"],
    "apple": ["AE1", "P", "AH0", "L"],
    "pitch": ["P", "IH1", "CH"],
    "duration": ["D", "Y", "UH0", "R", "EY1", "SH", "AH0", "N"],
    "vowel": ["V", "AW1", "AH0", "L"],
    "consonant": ["K", "AA1", "N", "S", "AH0", "N", "AH0", "N", "T"],
    "spectrogram": ["S", "P", "EH1", "K", "T", "R", "AH0", "G", "R", "AE2", "M"],
    "phoneme": ["F", "OW1", "N", "IY2", "M"],
    "telugu": ["T", "EH1", "L", "AH0", "G", "UW0"],
    "hindi": ["HH", "IH1", "N", "D", "IY0"],
    "time": ["T", "AY1", "M"],
    "good": ["G", "UH1", "D"],
    "morning": ["M", "AO1", "R", "N", "IH0", "NG"],
}


def int_to_english_words(n: int) -> str:
    """Convert non-negative integer ``0 <= n <= 999999`` into normalized English words."""
    if n < 0 or n > 999_999:
        return " ".join(_ONES[int(ch)] if ch.isdigit() else ch for ch in str(n))
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" if rem == 0 else f"{_ONES[hundreds]} hundred {int_to_english_words(rem)}"
    thousands, rem = divmod(n, 1000)
    prefix = f"{int_to_english_words(thousands)} thousand"
    return prefix if rem == 0 else f"{prefix} {int_to_english_words(rem)}"


def normalize_english_text(text: str) -> str:
    """Normalize abbreviations, currency, percentages, decimals, and integers for TTS."""
    s = unicodedata.normalize("NFC", text).strip()

    def _repl_currency(m: re.Match[str]) -> str:
        sym, num_str = m.group(1), m.group(2)
        unit = "dollars" if sym == "$" else "rupees"
        if "." in num_str:
            whole, frac = num_str.split(".", 1)
            frac_words = " ".join(_ONES[int(d)] for d in frac)
            return f"{int_to_english_words(int(whole))} point {frac_words} {unit}"
        val = int(num_str)
        if val == 1:
            unit = unit[:-1]
        return f"{int_to_english_words(val)} {unit}"

    s = re.sub(r"([\$₹])(\d+(?:\.\d+)?)", _repl_currency, s)
    s = re.sub(r"(\d+(?:\.\d+)?)%", lambda m: f"{m.group(1)} percent", s)

    tokens = s.split()
    norm_tokens: list[str] = []
    for tok in tokens:
        m_punct = re.match(r"^([\"'\(\[]*)([A-Za-z0-9\.-]+)([\"'\)\],!?;:]*)$", tok)
        if not m_punct:
            norm_tokens.append(tok)
            continue
        lead, core, trail = m_punct.groups()
        core_l = core.lower()
        if core_l in _ABBREVIATIONS:
            replaced = _ABBREVIATIONS[core_l]
        elif core_l.endswith(".") and core_l[:-1] in _ABBREVIATIONS:
            replaced = f"{_ABBREVIATIONS[core_l[:-1]]}."
        elif core_l.endswith(".") and re.fullmatch(r"\d+\.\d+", core_l[:-1]):
            whole, frac = core_l[:-1].split(".", 1)
            replaced = f"{int_to_english_words(int(whole))} point " + " ".join(_ONES[int(d)] for d in frac) + "."
        elif core_l.endswith(".") and re.fullmatch(r"\d+", core_l[:-1]):
            replaced = f"{int_to_english_words(int(core_l[:-1]))}."
        elif re.fullmatch(r"\d+\.\d+", core):
            whole, frac = core.split(".", 1)
            replaced = f"{int_to_english_words(int(whole))} point " + " ".join(_ONES[int(d)] for d in frac)
        elif re.fullmatch(r"\d+", core):
            replaced = int_to_english_words(int(core))
        else:
            replaced = core_l
        norm_tokens.append(f"{lead}{replaced}{trail}")
    return re.sub(r"\s+", " ", " ".join(norm_tokens)).strip()


def _rule_based_oov_g2p(word: str) -> list[str]:
    """Deterministic orthographic-to-ARPAbet fallback for unseen English words (no external tagger)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    digraphs = {
        "ch": "CH", "sh": "SH", "th": "TH", "ph": "F", "ng": "NG",
        "qu": "K", "ck": "K", "ee": "IY1", "oo": "UW1", "ea": "IY1",
        "ai": "EY1", "oa": "OW1", "ou": "AW1", "oi": "OY1", "er": "ER0",
    }
    singles = {
        "a": "AE1", "b": "B", "c": "K", "d": "D", "e": "EH1", "f": "F",
        "g": "G", "h": "HH", "i": "IH1", "j": "JH", "k": "K", "l": "L",
        "m": "M", "n": "N", "o": "AA1", "p": "P", "q": "K", "r": "R",
        "s": "S", "t": "T", "u": "AH1", "v": "V", "w": "W", "x": "K",
        "y": "Y", "z": "Z",
    }
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]
    out: list[str] = []
    i = 0
    while i < len(w):
        if i + 1 < len(w) and w[i : i + 2] in digraphs:
            out.append(digraphs[w[i : i + 2]])
            i += 2
        else:
            out.append(singles[w[i]])
            i += 1
    return out


def try_espnet_g2p(text: str) -> list[str] | None:
    """Optionally call ``espnet_g2p_en`` if installed; return ``None`` cleanly otherwise."""
    if importlib.util.find_spec("espnet_g2p_en") is None:
        return None
    mod = importlib.import_module("espnet_g2p_en")
    g2p_cls = getattr(mod, "EnglishG2P", None)
    if g2p_cls is None:
        return None
    return list(g2p_cls()(text))


def english_text_to_phonemes(text: str, use_optional_espnet: bool = False) -> list[str]:
    """Normalize English text and map words to ARPAbet tokens using lexicon + rule fallback."""
    normalized = normalize_english_text(text)
    if use_optional_espnet:
        ext = try_espnet_g2p(normalized)
        if ext is not None:
            return ext

    phonemes: list[str] = []
    for tok in normalized.split():
        clean = re.sub(r"[^a-zA-Z]", "", tok).lower()
        if not clean:
            continue
        phonemes.extend(ENGLISH_CORE_LEXICON.get(clean) or _rule_based_oov_g2p(clean))
        if tok.endswith((",", ".", "!", "?")):
            phonemes.append("<pau>")
    return phonemes


# ---------------------------------------------------------------------------
# Hindi (Devanagari) G2P with Narasimhan-style Schwa Deletion
# ---------------------------------------------------------------------------

_HI_VOWELS: dict[str, str] = {
    "अ": "ə", "आ": "ɑː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ऋ": "r̩", "ए": "eː", "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː",
}
_HI_MATRAS: dict[str, str] = {
    "ा": "ɑː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː",
    "ृ": "r̩", "े": "eː", "ै": "ɛː", "ो": "oː", "ौ": "ɔː",
}
_HI_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "r", "ल": "l", "व": "ʋ", "श": "ʃ", "ष": "ʂ", "स": "s", "ह": "ɦ",
    "ड़": "ɽ", "ढ़": "ɽʱ",
}
_HI_NUKTA_BASE: dict[str, str] = {"क": "q", "ख": "x", "ग": "ɣ", "ज": "z", "ड": "ɽ", "ढ": "ɽʱ", "फ": "f"}
_HI_HALANT = "्"
_HI_NUKTA = "़"


def hindi_word_to_phonemes(word: str, apply_schwa_deletion: bool = True) -> list[str]:
    """Convert one Devanagari word to IPA phonemes, modeling Hindi schwa deletion.

    Follows Unicode NFC normalization (canonicalizing precomposed ``U+0958..U+095F`` cleanly)
    and standard Hindi rules (Narasimhan et al., 2004):
    - Word-final inherent schwa ``ə`` is deleted after consonants in polysyllabic / VC stems.
    - Word-medial inherent schwa is deleted in open ``VC_əCV`` contexts (where the preceding slot
      ends in a vowel and the following slot starts with a simple CV rather than a consonant cluster).
    """
    w = unicodedata.normalize("NFC", word.strip())
    if not w:
        return []

    # Step 1: parse into phonological slots: (phone, is_consonant, inherent_or_explicit_vowel, had_halant)
    slots: list[dict[str, object]] = []
    i = 0
    while i < len(w):
        ch = w[i]
        if ch in _HI_VOWELS:
            slots.append({"phone": _HI_VOWELS[ch], "kind": "vowel", "vowel": _HI_VOWELS[ch], "halant": False})
            i += 1
        elif ch in _HI_CONSONANTS:
            c_ipa = _HI_CONSONANTS[ch]
            if i + 1 < len(w) and w[i + 1] == _HI_NUKTA and ch in _HI_NUKTA_BASE:
                c_ipa = _HI_NUKTA_BASE[ch]
                i += 1
            vowel: str | None = "ə"
            halant = False
            if i + 1 < len(w):
                nxt = w[i + 1]
                if nxt == _HI_HALANT:
                    vowel = None
                    halant = True
                    i += 1
                elif nxt in _HI_MATRAS:
                    vowel = _HI_MATRAS[nxt]
                    i += 1
            slots.append({"phone": c_ipa, "kind": "cons", "vowel": vowel, "halant": halant})
            i += 1
        elif ch in ("ं", "ँ"):
            slots.append({"phone": "̃", "kind": "nasal", "vowel": None, "halant": False})
            i += 1
        else:
            i += 1

    if apply_schwa_deletion:
        n_slots = len(slots)
        # Pass 1: Delete word-final inherent schwa on polysyllabic / non-cluster words first
        if n_slots >= 2 and slots[-1]["kind"] == "cons" and slots[-1]["vowel"] == "ə":
            if not bool(slots[-2]["halant"]):
                slots[-1]["vowel"] = None

        # Pass 2: Delete medial inherent schwa strictly in VC_əCV context (after Pass 1!)
        # Preserves 'म' schwa in 'कमल' (/kəməl/, final 'ल' already lost vowel) while
        # deleting it cleanly in 'कमला' (/kəmlɑː/) and 'कमरा' (/kəmrɑː/).
        for idx in range(1, n_slots - 1):
            slot = slots[idx]
            if slot["kind"] != "cons" or slot["vowel"] != "ə":
                continue
            if bool(slots[idx - 1]["halant"]):
                continue
            prev_has_vowel = slots[idx - 1]["vowel"] is not None
            nxt = slots[idx + 1]
            nxt_has_vowel = nxt["kind"] == "cons" and nxt["vowel"] is not None and not bool(nxt["halant"])
            if prev_has_vowel and nxt_has_vowel:
                slot["vowel"] = None

    ipa: list[str] = []
    for slot in slots:
        phone = str(slot["phone"])
        if slot["kind"] == "nasal":
            ipa.append("n")
            continue
        ipa.append(phone)
        if slot["kind"] == "cons" and slot["vowel"] is not None:
            ipa.append(str(slot["vowel"]))
    return ipa


def hindi_text_to_ipa(text: str, apply_schwa_deletion: bool = True) -> list[str]:
    """Transliterate a Hindi Devanagari sentence into flat IPA phoneme tokens."""
    tokens: list[str] = []
    for idx, word in enumerate(unicodedata.normalize("NFC", text).split()):
        if idx > 0:
            tokens.append("<sp>")
        tokens.extend(hindi_word_to_phonemes(word, apply_schwa_deletion=apply_schwa_deletion))
    return tokens


# ---------------------------------------------------------------------------
# Telugu (Dravidian Akṣara) G2P — Preserving Final Vowels, Vowel Length & Geminates
# ---------------------------------------------------------------------------

_TE_VOWELS: dict[str, str] = {
    "అ": "a", "ఆ": "aː", "ఇ": "i", "ఈ": "iː", "ఉ": "u", "ఊ": "uː",
    "ఎ": "e", "ఏ": "eː", "ఐ": "aj", "ఒ": "o", "ఓ": "oː", "ఔ": "aw",
}
_TE_MATRAS: dict[str, str] = {
    "ా": "aː", "ి": "i", "ీ": "iː", "ు": "u", "ూ": "uː",
    "ె": "e", "ే": "eː", "ై": "aj", "ొ": "o", "ో": "oː", "ౌ": "aw",
}
_TE_CONSONANTS: dict[str, str] = {
    "క": "k", "ఖ": "kʰ", "గ": "ɡ", "ఘ": "ɡʱ", "ఙ": "ŋ",
    "చ": "tʃ", "ఛ": "tʃʰ", "జ": "dʒ", "ఝ": "dʒʱ", "ఞ": "ɲ",
    "ట": "ʈ", "ठ": "ʈʰ", "ఠ": "ʈʰ", "డ": "ɖ", "ఢ": "ɖʱ", "ణ": "ɳ",
    "త": "t̪", "థ": "t̪ʰ", "ద": "d̪", "ధ": "d̪ʱ", "న": "n",
    "ప": "p", "ఫ": "pʰ", "బ": "b", "భ": "bʱ", "మ": "m",
    "య": "j", "ర": "r", "ల": "l", "ళ": "ɭ", "వ": "ʋ",
    "శ": "ʃ", "ష": "ʂ", "స": "s", "హ": "ɦ",
}
_TE_HALANT = "్"


def telugu_word_to_phonemes(word: str) -> list[str]:
    """Convert one Telugu word to IPA tokens preserving vowel length and non-deleted final vowels.

    Unlike Hindi, Dravidian Telugu never deletes word-final inherent short ``a`` (e.g. ``కల`` ->
    ``k a l a``) and preserves explicit short vs. long vowel quantities (``పలు`` vs. ``పాలు``)
    and geminate virama clusters (``అక్క`` -> ``a k k a``).
    """
    w = unicodedata.normalize("NFC", word.strip())
    out: list[str] = []
    i = 0
    while i < len(w):
        ch = w[i]
        if ch in _TE_VOWELS:
            out.append(_TE_VOWELS[ch])
            i += 1
        elif ch in _TE_CONSONANTS:
            out.append(_TE_CONSONANTS[ch])
            vowel: str | None = "a"
            if i + 1 < len(w):
                nxt = w[i + 1]
                if nxt == _TE_HALANT:
                    vowel = None
                    i += 1
                elif nxt in _TE_MATRAS:
                    vowel = _TE_MATRAS[nxt]
                    i += 1
            if vowel is not None:
                out.append(vowel)
            i += 1
        elif ch == "ం":
            out.append("m")
            i += 1
        elif ch == "ః":
            out.append("h")
            i += 1
        else:
            i += 1
    return out


def telugu_text_to_ipa(text: str) -> list[str]:
    """Transliterate a Telugu sentence into flat IPA phoneme tokens."""
    tokens: list[str] = []
    for idx, word in enumerate(unicodedata.normalize("NFC", text).split()):
        if idx > 0:
            tokens.append("<sp>")
        tokens.extend(telugu_word_to_phonemes(word))
    return tokens


def multilingual_text_to_phonemes(text: str) -> list[str]:
    """Automatically dispatch Latin, Devanagari, and Telugu words (including te-en / hi-en mixes)."""
    tokens: list[str] = []
    for idx, word in enumerate(unicodedata.normalize("NFC", text).split()):
        if idx > 0:
            tokens.append("<sp>")
        scripts = {classify_char_script(c) for c in word if classify_char_script(c) != "other"}
        if "telugu" in scripts:
            tokens.extend(telugu_word_to_phonemes(word))
        elif "devanagari" in scripts:
            tokens.extend(hindi_word_to_phonemes(word, apply_schwa_deletion=True))
        else:
            tokens.extend(english_text_to_phonemes(word))
    return tokens


class PhonemeVocabulary:
    """Compact deterministic bijection between phoneme/IPA symbols and integer IDs."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        base = ["<pad>", "<bos>", "<eos>", "<sp>", "<pau>"]
        if tokens:
            for tok in tokens:
                if tok not in base:
                    base.append(tok)
        self.id_to_tok = base
        self.tok_to_id = {t: idx for idx, t in enumerate(self.id_to_tok)}

    def encode(self, seq: list[str], add_eos: bool = False) -> list[int]:
        for tok in seq:
            if tok not in self.tok_to_id:
                self.tok_to_id[tok] = len(self.id_to_tok)
                self.id_to_tok.append(tok)
        ids = [self.tok_to_id[t] for t in seq]
        if add_eos:
            ids.append(self.tok_to_id["<eos>"])
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_tok[i] for i in ids if 0 <= i < len(self.id_to_tok)]

    def __len__(self) -> int:
        return len(self.id_to_tok)
