"""Tests for Part V: Consolidated EN/HI/TE Language Registry, Unicode NFC/NFD, Code-Switching, and Datasets."""

from __future__ import annotations

import pytest

from speech_ai.phase5_indic import (
    INDIC_DATASETS,
    INDIC_TRACK_LANGUAGES,
    analyze_bilingual_utterance,
    audit_all_checkpoints,
    build_fleurs_load_kwargs,
    get_language_profile,
    inspect_unicode_normalization,
    split_indic_aksharas,
    tag_codeswitched_tokens,
    transliterate_with_backend,
)


def test_indic_track_language_profiles_cover_en_hi_te_only() -> None:
    assert set(INDIC_TRACK_LANGUAGES.keys()) == {"en", "hi", "te"}
    te = get_language_profile("te")
    hi = get_language_profile("hi")
    en = get_language_profile("en")
    assert te.fleurs_code == "te_in"
    assert hi.fleurs_code == "hi_in"
    assert en.fleurs_code == "en_us"

    with pytest.raises(KeyError):
        get_language_profile("ta")


def test_checkpoint_coverage_audit() -> None:
    audits = audit_all_checkpoints(("en", "hi", "te"))
    by_name = {row["checkpoint"]: row for row in audits}
    assert by_name["openai/whisper-large-v3"]["all_covered"] is True
    assert by_name["facebook/mms-1b-all"]["all_covered"] is True
    assert by_name["Qwen/Qwen3-ASR-example"]["all_covered"] is False
    assert by_name["Qwen/Qwen3-ASR-example"]["missing"] == ["te"]
    assert by_name["Qwen/Qwen3-TTS-example"]["missing"] == ["hi", "te"]


def test_unicode_normalization_composition_exclusion_and_telugu_split() -> None:
    # Devanagari nuqta U+0958 is a Composition Exclusion: canonicalizes to U+0915 + U+093C under NFC
    q_info = inspect_unicode_normalization("\u0958")
    assert q_info["nfc_codepoints"] == ["U+0915", "U+093C"]
    assert q_info["nfd_codepoints"] == ["U+0915", "U+093C"]
    assert q_info["raw_matches_nfc"] is False

    # Telugu kai: two-part ai vowel matra splits under NFD vs NFC
    te_info = inspect_unicode_normalization("కై")
    assert te_info["nfc_codepoints"] == ["U+0C15", "U+0C48"]
    assert te_info["nfd_codepoints"] == ["U+0C15", "U+0C46", "U+0C56"]
    assert te_info["differs_nfc_nfd"] is True


def test_akshara_segmentation_and_transliteration() -> None:
    assert split_indic_aksharas("తెలుగు") == ["తె", "లు", "గు"]
    assert split_indic_aksharas("నమస్కారం") == ["న", "మ", "స్కా", "రం"]
    assert split_indic_aksharas("नमस्ते") == ["न", "म", "स्ते"]

    res_te = transliterate_with_backend("తెలుగు", lang="te")
    assert "telugu" in res_te["romanized"].lower()
    assert len(res_te["ipa_by_word"]) == 1


def test_native_and_romanized_codeswitch_tagging() -> None:
    # Mixed native Telugu + English script
    native_mix = analyze_bilingual_utterance("ఈ audio చాలా clear గా ఉంది")
    assert native_mix["word_cmi_including_romanized"] > 0.0
    assert native_mix["word_switch_points"] >= 2
    assert len(native_mix["tts_phonemes"]) > 5

    # Romanized Tenglish + English
    tenglish = tag_codeswitched_tokens("nenu audio record chestunnanu")
    assert any(t.tag == "te" and t.source == "romanized-lexicon" for t in tenglish)
    assert any(t.tag == "en" for t in tenglish)

    # Romanized Hinglish + English
    hinglish = tag_codeswitched_tokens("aaj speech model achha hai")
    assert any(t.tag == "hi" and t.source == "romanized-lexicon" for t in hinglish)


def test_indic_dataset_catalog_and_fleurs_parquet_kwargs() -> None:
    assert {"common-voice", "indicvoices-r", "google-fleurs", "indic-tts"} <= set(INDIC_DATASETS.keys())
    assert INDIC_DATASETS["common-voice"].gated is True
    assert "mozilladatacollective.com" in INDIC_DATASETS["common-voice"].url
    assert INDIC_DATASETS["indicvoices-r"].gated is True

    kwargs = build_fleurs_load_kwargs(lang="te", split="test", streaming=True)
    assert kwargs["name"] == "te_in"
    assert kwargs["revision"] == "refs/convert/parquet"


def test_optional_indicnlp_library() -> None:
    indicnlp = pytest.importorskip("indicnlp")
    assert indicnlp is not None


def test_optional_datasets_library() -> None:
    datasets = pytest.importorskip("datasets")
    assert datasets is not None
