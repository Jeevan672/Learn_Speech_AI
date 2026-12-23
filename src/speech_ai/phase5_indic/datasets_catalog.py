"""Part V (Indic Track): Authoritative dataset & checkpoint registry for Mozilla Data Collective, IndicVoices-R, and FLEURS."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechDatasetSpec:
    """Verified metadata, access rules, and loader kwargs for multilingual speech datasets."""

    dataset_id: str
    name: str
    url: str
    languages: tuple[str, ...]
    license_name: str
    gated: bool
    access_notes: str
    loader_hint: str


INDIC_DATASETS: dict[str, SpeechDatasetSpec] = {
    "common-voice": SpeechDatasetSpec(
        dataset_id="common-voice",
        name="Mozilla Common Voice (via Mozilla Data Collective)",
        url="https://mozilladatacollective.com/",
        languages=("en", "hi", "te"),
        license_name="CC0 1.0 Universal (Scripted Speech) / MDC Terms",
        gated=True,
        access_notes=(
            "Moved to Mozilla Data Collective (https://mozilladatacollective.com/) on 2025-10-31; requires account "
            "registration, terms acceptance (no speaker re-identification or re-hosting), and an API key. "
            "(Verified 2026-12-23.)"
        ),
        loader_hint="Download per-language tarball via MDC CLI/API key using common-voice-datasets portal.",
    ),
    "indicvoices-r": SpeechDatasetSpec(
        dataset_id="indicvoices-r",
        name="AI4Bharat IndicVoices-R",
        url="https://huggingface.co/datasets/ai4bharat/indicvoices_r",
        languages=("hi", "te"),
        license_name="CC-BY-4.0",
        gated=True,
        access_notes=(
            "Over 1,704 hours across 22 Indian languages (clean/restored for ASR & TTS). Gated on Hugging Face; "
            "run `huggingface-cli login` and accept terms at https://huggingface.co/datasets/ai4bharat/indicvoices_r."
        ),
        loader_hint="load_dataset('ai4bharat/indicvoices_r', 'telugu', split='test', streaming=True)",
    ),
    "google-fleurs": SpeechDatasetSpec(
        dataset_id="google-fleurs",
        name="Google FLEURS (en_us, hi_in, te_in)",
        url="https://huggingface.co/datasets/google/fleurs",
        languages=("en", "hi", "te"),
        license_name="CC-BY-4.0",
        gated=False,
        access_notes=(
            "Open 102-language ASR/LID benchmark. With `datasets>=4.0`, pass `revision='refs/convert/parquet'` "
            "so Parquet shards load without executing deprecated Python dataset scripts."
        ),
        loader_hint="load_dataset('google/fleurs', 'te_in', split='test', revision='refs/convert/parquet', streaming=True)",
    ),
    "indic-tts": SpeechDatasetSpec(
        dataset_id="indic-tts",
        name="AI4Bharat Indic-TTS",
        url="https://github.com/AI4Bharat/Indic-TTS",
        languages=("hi", "te"),
        license_name="MIT / CC-BY-4.0 (verify model weights)",
        gated=False,
        access_notes="FastPitch + HiFi-GAN studio-recorded multi-speaker TTS across Indian languages including Hindi and Telugu.",
        loader_hint="Follow official repository instructions at https://github.com/AI4Bharat/Indic-TTS.",
    ),
}


def build_fleurs_load_kwargs(lang: str = "te", split: str = "test", streaming: bool = True) -> dict[str, object]:
    """Return safe ``datasets.load_dataset`` kwargs including Parquet revision for ``datasets>=4.0``."""
    config_map = {"en": "en_us", "hi": "hi_in", "te": "te_in"}
    key = lang.lower().strip()
    if key not in config_map:
        raise KeyError(f"Unsupported FLEURS language '{lang}'; expected one of {sorted(config_map)}")
    return {
        "path": "google/fleurs",
        "name": config_map[key],
        "split": split,
        "revision": "refs/convert/parquet",
        "streaming": streaming,
    }


def try_stream_fleurs_sample(lang: str = "te", split: str = "test") -> dict[str, object]:
    """Optionally stream 1 FLEURS example when optional ``datasets`` extra is installed and online."""
    try:
        ds_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError("Optional package `datasets` required; install `uv sync --extra indic`.") from exc

    kwargs = build_fleurs_load_kwargs(lang=lang, split=split, streaming=True)
    stream = ds_mod.load_dataset(**kwargs)
    return dict(next(iter(stream)))
