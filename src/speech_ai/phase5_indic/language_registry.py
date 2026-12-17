"""Part V (Indic Track): Language typology, checkpoint manifest audits, and Unicode registries for en, hi, te."""

from __future__ import annotations

from dataclasses import dataclass

from speech_ai.phase2_asr.multilingual import (
    CHECKPOINT_LANGUAGE_SUPPORT,
    verify_checkpoint_languages,
)


@dataclass(frozen=True)
class LanguageProfile:
    """Typological, Unicode, phonological, and normalization profile for a textbook language."""

    iso_639_1: str
    iso_639_3: str
    fleurs_code: str
    english_name: str
    native_name: str
    script_name: str
    unicode_block: str
    writing_system_type: str
    g2p_challenge: str
    unicode_gotcha: str


INDIC_TRACK_LANGUAGES: dict[str, LanguageProfile] = {
    "en": LanguageProfile(
        iso_639_1="en",
        iso_639_3="eng",
        fleurs_code="en_us",
        english_name="English",
        native_name="English",
        script_name="Latin",
        unicode_block="U+0041–U+007A",
        writing_system_type="Alphabetic (deep orthography)",
        g2p_challenge="Non-phonemic spelling ('ough', stress shifts, abbreviations like 'Dr.', '$25', '16 kHz').",
        unicode_gotcha="Smart quotes, dashes, and curly apostrophes should normalize consistently before BPE/G2P.",
    ),
    "hi": LanguageProfile(
        iso_639_1="hi",
        iso_639_3="hin",
        fleurs_code="hi_in",
        english_name="Hindi",
        native_name="हिन्दी",
        script_name="Devanagari",
        unicode_block="U+0900–U+097F",
        writing_system_type="Abugida (alphasyllabary with inherent schwa)",
        g2p_challenge="Context-dependent schwa deletion ('कमल' -> /kəməl/, 'राम' -> /raːm/, 'नमस्ते' -> /nəməst̪eː/).",
        unicode_gotcha="Nuqta codepoint U+0958 (क़) is a Unicode Composition Exclusion: both U+0958 and U+0915+U+093C canonicalize to U+0915+U+093C under NFC.",
    ),
    "te": LanguageProfile(
        iso_639_1="te",
        iso_639_3="tel",
        fleurs_code="te_in",
        english_name="Telugu",
        native_name="తెలుగు",
        script_name="Telugu",
        unicode_block="U+0C00–U+0C7F",
        writing_system_type="Abugida (agglutinative + vowel-length contrast + consonant gemination)",
        g2p_challenge="Morphologically rich agglutinative words + strict short/long vowel contrast (ఎ/ఏ, ఒ/ఓ) + geminate clusters via virama (్).",
        unicode_gotcha="Two-part vowel sign కై splits under NFD into U+0C15 + U+0C46 + U+0C56 vs. U+0C15 + U+0C48 under NFC.",
    ),
}


def get_language_profile(lang_code: str) -> LanguageProfile:
    """Return the verified textbook profile for ``en``, ``hi``, or ``te``."""
    code = lang_code.lower().strip()
    if code not in INDIC_TRACK_LANGUAGES:
        raise KeyError(f"Unsupported Part V track language '{lang_code}'; expected one of {sorted(INDIC_TRACK_LANGUAGES)}")
    return INDIC_TRACK_LANGUAGES[code]


def audit_all_checkpoints(required_languages: tuple[str, ...] = ("en", "hi", "te")) -> list[dict[str, object]]:
    """Run ``verify_checkpoint_languages`` across every cataloged ASR/TTS checkpoint."""
    return [verify_checkpoint_languages(ckpt_id, required_languages=required_languages) for ckpt_id in CHECKPOINT_LANGUAGE_SUPPORT]
