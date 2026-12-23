#!/usr/bin/env python3
"""Build a static textbook-style HTML website under site/ from docs/, notebooks/, src/, labs/, and diagrams/."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from jinja2 import Environment
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, guess_lexer

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "scripts" / "site_assets"
DEFAULT_OUT = ROOT / "site"

KATEX_CSS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"
KATEX_JS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"
KATEX_AUTO_JS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
FONTS_CSS = (
    "https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1"
    "&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400"
    "&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap"
)

CHAPTER_SPECS = [
    {
        "part": 1,
        "slug": "chapter-01",
        "eyebrow": "Part I · Chapter 1",
        "title": "Sampling, Amplitude, Frequency, PCM, and Waveforms",
        "short_title": "1. Sampling, PCM & Waveforms",
        "summary": "Source-filter acoustics, Nyquist aliasing proof, dBFS, SQNR derivation, G.711 mu-law, and autocorrelation F0.",
        "source": ROOT / "docs" / "chapters" / "chapter_01_waveforms.md",
        "out": "chapters/chapter-01.html",
        "widget": "ch1",
    },
    {
        "part": 1,
        "slug": "chapter-02",
        "eyebrow": "Part I · Chapter 2",
        "title": "Fourier Transform, STFT, Windows, Mel Scale, and MFCC",
        "short_title": "2. Fourier, STFT, Mel & MFCC",
        "summary": "Euler phasors, DFT orthogonality, Cooley-Tukey FFT, window leakage, COLA STFT, cepstrum, and Furui deltas.",
        "source": ROOT / "docs" / "chapters" / "chapter_02_spectral_mel_mfcc.md",
        "out": "chapters/chapter-02.html",
        "widget": "ch2",
    },
    {
        "part": 1,
        "slug": "chapter-03",
        "eyebrow": "Part I · Chapter 3",
        "title": "Filtering, Denoising, VAD, Resampling, and Augmentation",
        "short_title": "3. Filters, Wiener, VAD & Aug",
        "summary": "SOS Butterworth filtering, causal streaming, Boll spectral subtraction, Wiener enhancement, VAD, and SpecAugment.",
        "source": ROOT / "docs" / "chapters" / "chapter_03_preprocessing_vad_aug.md",
        "out": "chapters/chapter-03.html",
        "widget": "ch3",
    },
    {
        "part": 2,
        "slug": "chapter-04",
        "eyebrow": "Part II · Chapter 4",
        "title": "ASR Fundamentals: HMMs, GMMs, and CTC",
        "short_title": "4. HMM, GMM & CTC",
        "summary": "Alignment problem, GMM-HMM Viterbi alignment, CTC blank collapsing, and forward-backward log-semiring loss.",
        "source": ROOT / "docs" / "chapters" / "chapter_04_hmm_gmm_ctc.md",
        "out": "chapters/chapter-04.html",
        "widget": "ch4",
    },
    {
        "part": 2,
        "slug": "chapter-05",
        "eyebrow": "Part II · Chapter 5",
        "title": "Attention, Speech Transformers, and Whisper",
        "short_title": "5. Attention & Whisper",
        "summary": "Scaled dot-product attention, causal & cross-attention AED, 30s Conv1d stem, multitask prompts, and Whisper tradeoffs.",
        "source": ROOT / "docs" / "chapters" / "chapter_05_transformers_whisper.md",
        "out": "chapters/chapter-05.html",
        "widget": "ch5",
    },
    {
        "part": 2,
        "slug": "chapter-06",
        "eyebrow": "Part II · Chapter 6",
        "title": "Self-Supervised Learning: Wav2Vec 2.0, HuBERT & XLS-R",
        "short_title": "6. Wav2Vec 2.0, HuBERT & XLS-R",
        "summary": "320x conv waveform encoder, time-span masking, Gumbel InfoNCE vs k-means masked CE, and middle-layer transfer.",
        "source": ROOT / "docs" / "chapters" / "chapter_06_ssl_wav2vec2_hubert.md",
        "out": "chapters/chapter-06.html",
        "widget": None,
    },
    {
        "part": 2,
        "slug": "chapter-07",
        "eyebrow": "Part II · Chapter 7",
        "title": "ASR Fine-Tuning Building Blocks: Tokenizers, Beam Search & LoRA",
        "short_title": "7. Tokenizers, Beam & LoRA",
        "summary": "Character & BPE subwords, Indic UTF-8 fertility, exact (p_blank, p_nonblank) beam + LM fusion, and LoRA adapters.",
        "source": ROOT / "docs" / "chapters" / "chapter_07_finetuning_decoding.md",
        "out": "chapters/chapter-07.html",
        "widget": "ch7",
    },
    {
        "part": 2,
        "slug": "chapter-08",
        "eyebrow": "Part II · Chapter 8 · Part V Track",
        "title": "Multilingual ASR, LID & EN/HI/TE Code-Switching",
        "short_title": "8. Multilingual & Indic ASR",
        "summary": "Checkpoint language audits, CosinePrototypeLID, te-en/hi-en code-switching, NFC normalization, and datasets.",
        "source": ROOT / "docs" / "chapters" / "chapter_08_multilingual_indic.md",
        "out": "chapters/chapter-08.html",
        "widget": None,
    },
    {
        "part": 2,
        "slug": "chapter-09",
        "eyebrow": "Part II · Chapter 9",
        "title": "Conformer, RNN-T, Streaming ASR & Forced Alignment",
        "short_title": "9. Conformer, RNN-T & Stream",
        "summary": "Macaron Conformer depthwise Conv, causal padding, 2D RNN-T lattice loss, chunked streaming, and CTC timestamps.",
        "source": ROOT / "docs" / "chapters" / "chapter_09_conformer_rnnt_streaming.md",
        "out": "chapters/chapter-09.html",
        "widget": "ch9",
    },
    {
        "part": 3,
        "slug": "chapter-10",
        "eyebrow": "Part III · Chapter 10 · Part V Track",
        "title": "Text Normalization, Phonemes & EN / HI / TE G2P",
        "short_title": "10. Text Frontend & G2P",
        "summary": "Verbalizing currency/units, English ARPAbet rules, Hindi schwa deletion, and Telugu vowel-preserving G2P.",
        "source": ROOT / "docs" / "chapters" / "chapter_10_text_frontend_g2p.md",
        "out": "chapters/chapter-10.html",
        "widget": None,
    },
    {
        "part": 3,
        "slug": "chapter-11",
        "eyebrow": "Part III · Chapter 11",
        "title": "Acoustic TTS: Tacotron 2 & FastSpeech 2",
        "short_title": "11. Tacotron 2 & FastSpeech 2",
        "summary": "Location-Sensitive Attention, always-on Prenet dropout, Length Regulator, Pitch/Energy Variance Adaptor, and alignment.",
        "source": ROOT / "docs" / "chapters" / "chapter_11_tacotron2_fastspeech2.md",
        "out": "chapters/chapter-11.html",
        "widget": "ch11",
    },
    {
        "part": 3,
        "slug": "chapter-12",
        "eyebrow": "Part III · Chapter 12",
        "title": "Vocoders: Griffin–Lim, WaveNet, HiFi-GAN & Vocos",
        "short_title": "12. Neural Vocoders & iSTFT",
        "summary": "Alternating-projection phase recovery, causal dilated WaveNet, HiFi-GAN MRF/MPD, and single-step Vocos iSTFT.",
        "source": ROOT / "docs" / "chapters" / "chapter_12_vocoders_griffin_hifigan_vocos.md",
        "out": "chapters/chapter-12.html",
        "widget": None,
    },
    {
        "part": 3,
        "slug": "chapter-13",
        "eyebrow": "Part III · Chapter 13",
        "title": "VITS, Normalizing Flows & Monotonic Alignment Search",
        "short_title": "13. VITS, Flows & MAS DP",
        "summary": "Posterior audio encoder, invertible Affine Coupling Flows, exact Jacobian KL, MAS dynamic programming, and HiFi-GAN.",
        "source": ROOT / "docs" / "chapters" / "chapter_13_vits_end_to_end.md",
        "out": "chapters/chapter-13.html",
        "widget": "ch13",
    },
    {
        "part": 3,
        "slug": "chapter-14",
        "eyebrow": "Part III · Chapter 14",
        "title": "Modern Generative TTS: RVQ Codecs, VALL-E & Flow Matching",
        "short_title": "14. RVQ Codecs & Flow Match",
        "summary": "SoundStream/EnCodec RVQ compression, straight-through estimator, AR+NAR VALL-E, and OT Conditional Flow Matching ODEs.",
        "source": ROOT / "docs" / "chapters" / "chapter_14_modern_codecs_flow_matching.md",
        "out": "chapters/chapter-14.html",
        "widget": "ch14",
    },
    {
        "part": 3,
        "slug": "chapter-15",
        "eyebrow": "Part III · Chapter 15 · Part V Track",
        "title": "Speaker Embeddings, GST & EN / HI / TE Cloning",
        "short_title": "15. Voice Cloning & Styles",
        "summary": "Attentive statistics SpeakerEncoder, unsupervised Global Style Tokens, cross-lingual FiLM synthesis, and consent gates.",
        "source": ROOT / "docs" / "chapters" / "chapter_15_multispeaker_voice_cloning.md",
        "out": "chapters/chapter-15.html",
        "widget": None,
    },
    {
        "part": 4,
        "slug": "chapter-16",
        "eyebrow": "Part IV · Chapter 16",
        "title": "Speaker Diarization & Forced Alignment",
        "short_title": "16. Diarization & Alignment",
        "summary": "Acoustic-baseline & neural embeddings, Normalized Laplacian spectral clustering, Hungarian DER, and CTC word alignment.",
        "source": ROOT / "docs" / "chapters" / "chapter_16_diarization_alignment.md",
        "out": "chapters/chapter-16.html",
        "widget": None,
    },
    {
        "part": 4,
        "slug": "chapter-17",
        "eyebrow": "Part IV · Chapter 17 · Part V Track",
        "title": "ASR / TTS Benchmarking & Tail Latency",
        "short_title": "17. Benchmarks & SLA Metrics",
        "summary": "Per-language WER/CER, DTW-aligned MCD, paired bootstrap CIs, UTMOS, RTF, and p50/p95/p99 latency.",
        "source": ROOT / "docs" / "chapters" / "chapter_17_benchmarking_eval.md",
        "out": "chapters/chapter-17.html",
        "widget": None,
    },
    {
        "part": 4,
        "slug": "chapter-18",
        "eyebrow": "Part IV · Chapter 18",
        "title": "Quantization, Dynamic Batching & Serving",
        "short_title": "18. INT8 & Production Serving",
        "summary": "Apple-Silicon-safe per-channel INT8 weights, length-bucketed batching, FastAPI REST/WebSockets & Prometheus.",
        "source": ROOT / "docs" / "chapters" / "chapter_18_quantization_serving.md",
        "out": "chapters/chapter-18.html",
        "widget": "ch18",
    },
    {
        "part": 4,
        "slug": "chapter-19",
        "eyebrow": "Part IV · Chapter 19",
        "title": "Reproducibility & Controlled Ablations",
        "short_title": "19. Repro & Experiment Hygiene",
        "summary": "Deterministic seeds, SHA-256 ExperimentConfig manifests, speaker-disjoint splits, and structured ablation reports.",
        "source": ROOT / "docs" / "chapters" / "chapter_19_reproducibility_experiments.md",
        "out": "chapters/chapter-19.html",
        "widget": None,
    },
    {
        "part": 4,
        "slug": "chapter-20",
        "eyebrow": "Part IV · Chapter 20 · Capstone",
        "title": "End-to-End Voice AI Architecture",
        "short_title": "20. Voice AI Capstone",
        "summary": "Unifying DSP front-end, diarization, CTC decoding, EN/HI/TE G2P, INT8 FastSpeech 2, and HiFi-GAN vocoder.",
        "source": ROOT / "docs" / "chapters" / "chapter_20_capstone_architecture.md",
        "out": "chapters/chapter-20.html",
        "widget": None,
    },
    {
        "part": 6,
        "slug": "chapter-21",
        "eyebrow": "Part VI · Chapter 21",
        "title": "Token-and-Duration Transducers (TDT): Frame-Skipping ASR",
        "short_title": "21. TDT Transducers",
        "summary": "Factored token + duration heads, blank zero-duration exclusion, D_max=0 RNN-T parity, and frame-skipping speedups.",
        "source": ROOT / "docs" / "chapters" / "chapter_21_tdt_transducers.md",
        "out": "chapters/chapter-21.html",
        "widget": None,
    },
    {
        "part": 6,
        "slug": "chapter-22",
        "eyebrow": "Part VI · Chapter 22",
        "title": "Decoupled Frontier TTS: CosyVoice (S³) & MaskGCT",
        "short_title": "22. CosyVoice & MaskGCT",
        "summary": "Supervised semantic speech tokenization inside ASR encoders plus MaskGCT cosine parallel iterative unmasking.",
        "source": ROOT / "docs" / "chapters" / "chapter_22_cosyvoice_maskgct.md",
        "out": "chapters/chapter-22.html",
        "widget": None,
    },
    {
        "part": 6,
        "slug": "chapter-23",
        "eyebrow": "Part VI · Chapter 23 · Indic Adaptation",
        "title": "Full-Duplex Speech-LLMs: Moshi, Mimi Split-RVQ & Indic",
        "short_title": "23. Moshi & Mimi Duplex",
        "summary": "12.5 Hz Split-RVQ (1.1 kbps), dual-stream Temporal + Depth Transformers, Inner Monologue, and Indic SentencePiece.",
        "source": ROOT / "docs" / "chapters" / "chapter_23_moshi_full_duplex.md",
        "out": "chapters/chapter-23.html",
        "widget": None,
    },
    {
        "part": 7,
        "slug": "chapter-24",
        "eyebrow": "Part VII · Chapter 24",
        "title": "Speech Understanding & Audio Intelligence: AST, CLAP, SLU & Events",
        "short_title": "24. Speech Understanding & CLAP",
        "summary": "Multi-label AudioSet tagging, patchified AST, CLAP contrastive retrieval, Joint SLU, emotion/VAD, and hysteresis event localization.",
        "source": ROOT / "docs" / "chapters" / "chapter_24_speech_understanding.md",
        "out": "chapters/chapter-24.html",
        "widget": None,
    },
    {
        "part": 7,
        "slug": "chapter-25",
        "eyebrow": "Part VII · Chapter 25",
        "title": "Audio-Language Models & Speech LLMs: Projectors & Alignment",
        "short_title": "25. Audio-LLMs & Projectors",
        "summary": "Conv subsampling & Windowed Q-Former adapters, prompt-masked SFT loss, Qwen2-Audio/SALMONN/SpeechGPT, and O(N^2) prefill budgets.",
        "source": ROOT / "docs" / "chapters" / "chapter_25_speech_llm.md",
        "out": "chapters/chapter-25.html",
        "widget": None,
    },
    {
        "part": 7,
        "slug": "chapter-26",
        "eyebrow": "Part VII · Chapter 26",
        "title": "Speech-to-Speech Translation & Voice Conversion (S2ST / kNN-VC)",
        "short_title": "26. S2ST & Voice Conversion",
        "summary": "Cascaded vs. direct S2ST latency and error compounding, discrete-unit translation (Seamless), kNN-VC, and prosody preservation.",
        "source": ROOT / "docs" / "chapters" / "chapter_26_s2st_vc.md",
        "out": "chapters/chapter-26.html",
        "widget": None,
    },
    {
        "part": 8,
        "slug": "chapter-27",
        "eyebrow": "Part VIII · Chapter 27",
        "title": "Turn-Taking, Semantic Endpointing & Barge-In State Machines",
        "short_title": "27. Turn-Taking & Barge-In",
        "summary": "Causal Voice Activity Projection (VAP), backchannel vs. barge-in FSM with turn_id epochs, and speculative parallel tool calls.",
        "source": ROOT / "docs" / "chapters" / "chapter_27_turn_taking.md",
        "out": "chapters/chapter-27.html",
        "widget": None,
    },
    {
        "part": 8,
        "slug": "chapter-28",
        "eyebrow": "Part VIII · Chapter 28",
        "title": "Live Transport, WebRTC, Jitter Buffers & Agent Orchestration",
        "short_title": "28. WebRTC & Live Orchestration",
        "summary": "WebRTC/Opus vs. WebSockets vs. SIP/RTP, RFC 3550 adaptive jitter buffer, bounded memory compaction, and mouth-to-ear latency.",
        "source": ROOT / "docs" / "chapters" / "chapter_28_voice_agent.md",
        "out": "chapters/chapter-28.html",
        "widget": None,
    },
]

DIAGRAM_SPECS = [
    {
        "slug": "00-curriculum-roadmap",
        "title": "Speech AI Textbook Roadmap (Parts I–VIII)",
        "source": ROOT / "diagrams" / "00-curriculum-roadmap.html",
        "out": "diagrams-view/00-curriculum-roadmap.html",
        "raw": "diagrams/00-curriculum-roadmap.html",
    },
    {
        "slug": "p1-dsp-feature-pipeline",
        "title": "Part I Audio DSP & Feature Pipeline",
        "source": ROOT / "diagrams" / "p1-dsp-feature-pipeline.html",
        "out": "diagrams-view/p1-dsp-feature-pipeline.html",
        "raw": "diagrams/p1-dsp-feature-pipeline.html",
    },
    {
        "slug": "01-wav2vec2-hubert",
        "title": "Ch. 6: Wav2Vec 2.0 & HuBERT Encoders",
        "source": ROOT / "diagrams" / "01-wav2vec2-hubert.html",
        "out": "diagrams-view/01-wav2vec2-hubert.html",
        "raw": "diagrams/01-wav2vec2-hubert.html",
    },
    {
        "slug": "02-whisper",
        "title": "Ch. 5: Whisper Encoder–Decoder",
        "source": ROOT / "diagrams" / "02-whisper.html",
        "out": "diagrams-view/02-whisper.html",
        "raw": "diagrams/02-whisper.html",
    },
    {
        "slug": "03-conformer",
        "title": "Ch. 9: Conformer Macaron Block",
        "source": ROOT / "diagrams" / "03-conformer.html",
        "out": "diagrams-view/03-conformer.html",
        "raw": "diagrams/03-conformer.html",
    },
    {
        "slug": "04-rnnt",
        "title": "Ch. 9: RNN-Transducer Streaming",
        "source": ROOT / "diagrams" / "04-rnnt.html",
        "out": "diagrams-view/04-rnnt.html",
        "raw": "diagrams/04-rnnt.html",
    },
    {
        "slug": "05-tacotron2",
        "title": "Ch. 11: Tacotron 2 Encoder–Decoder",
        "source": ROOT / "diagrams" / "05-tacotron2.html",
        "out": "diagrams-view/05-tacotron2.html",
        "raw": "diagrams/05-tacotron2.html",
    },
    {
        "slug": "06-fastspeech2",
        "title": "Ch. 11: FastSpeech 2 Variance Adaptor",
        "source": ROOT / "diagrams" / "06-fastspeech2.html",
        "out": "diagrams-view/06-fastspeech2.html",
        "raw": "diagrams/06-fastspeech2.html",
    },
    {
        "slug": "07-vits",
        "title": "Ch. 13: VITS End-to-End CVAE + MAS",
        "source": ROOT / "diagrams" / "07-vits.html",
        "out": "diagrams-view/07-vits.html",
        "raw": "diagrams/07-vits.html",
    },
    {
        "slug": "08-hifigan",
        "title": "Ch. 12: HiFi-GAN Generator & MPD",
        "source": ROOT / "diagrams" / "08-hifigan.html",
        "out": "diagrams-view/08-hifigan.html",
        "raw": "diagrams/08-hifigan.html",
    },
    {
        "slug": "09-tdt",
        "title": "Ch. 21: Token-and-Duration Transducer (TDT)",
        "source": ROOT / "diagrams" / "09-tdt.html",
        "out": "diagrams-view/09-tdt.html",
        "raw": "diagrams/09-tdt.html",
    },
    {
        "slug": "10-cosyvoice-maskgct",
        "title": "Ch. 22: CosyVoice S³ & MaskGCT TTS",
        "source": ROOT / "diagrams" / "10-cosyvoice-maskgct.html",
        "out": "diagrams-view/10-cosyvoice-maskgct.html",
        "raw": "diagrams/10-cosyvoice-maskgct.html",
    },
    {
        "slug": "11-moshi-mimi",
        "title": "Ch. 23: Moshi & Mimi 12.5 Hz Full-Duplex",
        "source": ROOT / "diagrams" / "11-moshi-mimi.html",
        "out": "diagrams-view/11-moshi-mimi.html",
        "raw": "diagrams/11-moshi-mimi.html",
    },
]

CODE_FILES = [
    ROOT / "src" / "speech_ai" / "common" / "audio_io.py",
    ROOT / "src" / "speech_ai" / "common" / "device.py",
    ROOT / "src" / "speech_ai" / "common" / "metrics.py",
    ROOT / "src" / "speech_ai" / "common" / "citations.py",
    ROOT / "src" / "speech_ai" / "phase1_dsp" / "waveforms.py",
    ROOT / "src" / "speech_ai" / "phase1_dsp" / "spectral.py",
    ROOT / "src" / "speech_ai" / "phase1_dsp" / "pipeline.py",
    ROOT / "labs" / "part_01" / "chapter_01_waveforms.py",
    ROOT / "labs" / "part_01" / "chapter_02_spectrogram.py",
    ROOT / "labs" / "part_01" / "chapter_03_pipeline.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "ctc.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "whisper_runner.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "ssl_features.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "finetune.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "multilingual.py",
    ROOT / "src" / "speech_ai" / "phase2_asr" / "streaming.py",
    ROOT / "labs" / "part_02" / "chapter_04_ctc.py",
    ROOT / "labs" / "part_02" / "chapter_05_whisper.py",
    ROOT / "labs" / "part_02" / "chapter_06_ssl.py",
    ROOT / "labs" / "part_02" / "chapter_07_finetune_decode.py",
    ROOT / "labs" / "part_02" / "chapter_08_multilingual.py",
    ROOT / "labs" / "part_02" / "chapter_09_streaming.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "text_frontend.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "acoustic.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "vocoder.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "vits_pipeline.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "modern_tts.py",
    ROOT / "src" / "speech_ai" / "phase3_tts" / "multispeaker.py",
    ROOT / "labs" / "part_03" / "chapter_10_frontend.py",
    ROOT / "labs" / "part_03" / "chapter_11_acoustic.py",
    ROOT / "labs" / "part_03" / "chapter_12_vocoders.py",
    ROOT / "labs" / "part_03" / "chapter_13_vits.py",
    ROOT / "labs" / "part_03" / "chapter_14_modern_tts.py",
    ROOT / "labs" / "part_03" / "chapter_15_cloning.py",
    ROOT / "src" / "speech_ai" / "phase4_prod" / "diarization.py",
    ROOT / "src" / "speech_ai" / "phase4_prod" / "benchmark.py",
    ROOT / "src" / "speech_ai" / "phase4_prod" / "serving.py",
    ROOT / "src" / "speech_ai" / "phase4_prod" / "repro.py",
    ROOT / "src" / "speech_ai" / "phase4_prod" / "capstone.py",
    ROOT / "labs" / "part_04" / "chapter_16_diarization.py",
    ROOT / "labs" / "part_04" / "chapter_17_benchmark.py",
    ROOT / "labs" / "part_04" / "chapter_18_serving.py",
    ROOT / "labs" / "part_04" / "chapter_19_repro.py",
    ROOT / "labs" / "part_04" / "chapter_20_capstone.py",
    ROOT / "src" / "speech_ai" / "phase5_indic" / "__init__.py",
    ROOT / "src" / "speech_ai" / "phase5_indic" / "language_registry.py",
    ROOT / "src" / "speech_ai" / "phase5_indic" / "scripts_translit.py",
    ROOT / "src" / "speech_ai" / "phase5_indic" / "code_switching.py",
    ROOT / "src" / "speech_ai" / "phase5_indic" / "datasets_catalog.py",
    ROOT / "labs" / "part_05_indic" / "indic_track_demo.py",
    ROOT / "recipes" / "_common.py",
    ROOT / "recipes" / "01_whisper_lora_fleurs_indic.py",
    ROOT / "recipes" / "02_xlsr_ctc_indic.py",
    ROOT / "recipes" / "03_tts_acoustic_vocoder_check.py",
    ROOT / "src" / "speech_ai" / "phase6_frontier" / "__init__.py",
    ROOT / "src" / "speech_ai" / "phase6_frontier" / "tdt.py",
    ROOT / "src" / "speech_ai" / "phase6_frontier" / "semantic_tts.py",
    ROOT / "src" / "speech_ai" / "phase6_frontier" / "full_duplex.py",
    ROOT / "labs" / "part_06" / "chapter_21_tdt.py",
    ROOT / "labs" / "part_06" / "chapter_22_semantic_tts.py",
    ROOT / "labs" / "part_06" / "chapter_23_full_duplex.py",
    ROOT / "src" / "speech_ai" / "phase7_understanding" / "__init__.py",
    ROOT / "src" / "speech_ai" / "phase7_understanding" / "audio_understanding.py",
    ROOT / "src" / "speech_ai" / "phase7_understanding" / "speech_llm.py",
    ROOT / "src" / "speech_ai" / "phase7_understanding" / "s2st_vc.py",
    ROOT / "labs" / "part_07" / "chapter_24_understanding.py",
    ROOT / "labs" / "part_07" / "chapter_25_speech_llm.py",
    ROOT / "labs" / "part_07" / "chapter_26_s2st_vc.py",
    ROOT / "src" / "speech_ai" / "phase8_agents" / "__init__.py",
    ROOT / "src" / "speech_ai" / "phase8_agents" / "turn_taking.py",
    ROOT / "src" / "speech_ai" / "phase8_agents" / "voice_agent.py",
    ROOT / "labs" / "part_08" / "chapter_27_turn_taking.py",
    ROOT / "labs" / "part_08" / "chapter_28_voice_agent.py",
]

CH1_WIDGET_HTML = """
<section class="dsp-lab-card" aria-label="Interactive Chapter 1 Web Audio Playground">
  <p class="dsp-lab-eyebrow">Interactive Audio Lab · Browser Web Audio API</p>
  <h4>Hear Nyquist Aliasing, 8-Bit PCM vs. G.711 &mu;-Law, and Formant Vowels</h4>
  <p class="dsp-lab-desc">Generated live in your browser at 16,000 Hz using the exact equations from Sections 3, 4, and 5.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" data-w1-action="alias-4k">Play 4,000 Hz (@ 16 kHz)</button>
    <button class="dsp-btn primary" type="button" data-w1-action="alias-12k">Play 12,000 Hz (@ 16 kHz &rarr; Aliased!)</button>
    <button class="dsp-btn" type="button" data-w1-action="pcm-lin8">Quiet Speech · 8-bit Linear PCM</button>
    <button class="dsp-btn" type="button" data-w1-action="pcm-mu8">Quiet Speech · 8-bit G.711 &mu;-Law</button>
    <button class="dsp-btn" type="button" data-w1-action="vowel-a">Synthesize /a/</button>
    <button class="dsp-btn" type="button" data-w1-action="vowel-i">Synthesize /i/</button>
  </div>
  <div id="w1-audio-status" class="dsp-status">Click any button above to synthesize and listen.</div>
</section>
"""

CH2_WIDGET_HTML = """
<section class="dsp-lab-card" aria-label="Interactive Chapter 2 Mel Scale & Window Lab">
  <p class="dsp-lab-eyebrow">Interactive Spectral Lab · Mel Scale &amp; Tapered Windows</p>
  <h4>Compare HTK vs. Slaney Mel Scales &amp; Window Shapes</h4>
  <p class="dsp-lab-desc">Slide frequency from 50 Hz to 8,000 Hz to compare O'Shaughnessy (HTK) vs. librosa Slaney Mel mapping, and inspect tapered analysis windows.</p>
  <div class="dsp-controls">
    <label for="w2-hz-slider" style="font-family:var(--font-mono);font-size:0.8rem;">Frequency:</label>
    <input id="w2-hz-slider" type="range" min="50" max="8000" step="10" value="1000" style="flex:1;min-width:180px;">
    <span id="w2-hz-val" style="font-family:var(--font-mono);font-size:0.84rem;min-width:72px;">1000 Hz</span>
  </div>
  <div class="dsp-grid">
    <div class="dsp-readout"><strong>HTK Mel:</strong> <span id="w2-mel-htk">1000.0</span></div>
    <div class="dsp-readout"><strong>Slaney (librosa) Mel:</strong> <span id="w2-mel-slaney">15.0</span></div>
  </div>
  <canvas id="w2-win-canvas" class="dsp-canvas"></canvas>
</section>
"""

CH3_WIDGET_HTML = """
<section class="dsp-lab-card" aria-label="Interactive Chapter 3 VAD Hangover and SpecAugment Playground">
  <p class="dsp-lab-eyebrow">Interactive DSP Lab · VAD Hangover &amp; SpecAugment</p>
  <h4>VAD Stop-Closure Bridging &amp; Live 2D SpecAugment Masking</h4>
  <p class="dsp-lab-desc">Inspect a noisy 2-word envelope with a 60 ms intra-word stop-closure dip (frames 14–19), then tune hangover frames and frequency/time mask widths in real time.</p>
  <div class="dsp-slider-row">
    <div class="dsp-slider-box">
      <label for="w3-thresh-slider"><span>Energy Threshold</span><span id="w3-thresh-val">-28 dB</span></label>
      <input id="w3-thresh-slider" type="range" min="-45" max="-15" step="1" value="-28">
    </div>
    <div class="dsp-slider-box">
      <label for="w3-hang-slider"><span>Hangover (10 ms/fr)</span><span id="w3-hang-val">7 frames</span></label>
      <input id="w3-hang-slider" type="range" min="0" max="15" step="1" value="7">
    </div>
    <div class="dsp-slider-box">
      <label for="w3-fmask-slider"><span>Freq Mask Width (F)</span><span id="w3-fmask-val">4 bins</span></label>
      <input id="w3-fmask-slider" type="range" min="0" max="20" step="1" value="4">
    </div>
    <div class="dsp-slider-box">
      <label for="w3-tmask-slider"><span>Time Mask Width (T)</span><span id="w3-tmask-val">8 frames</span></label>
      <input id="w3-tmask-slider" type="range" min="0" max="15" step="1" value="8">
    </div>
  </div>
  <canvas id="w3-vad-canvas" class="dsp-canvas"></canvas>
  <canvas id="w3-spec-canvas" class="dsp-canvas"></canvas>
  <div id="w3-vad-status" class="dsp-status">Adjust sliders to bridge the 60 ms stop-closure dip or sweep SpecAugment masks.</div>
</section>
"""

CH4_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 4 CTC Collapser and Lattice Explorer">
  <p class="dsp-lab-eyebrow">Interactive Alignment Lab · CTC Mapping &amp; Blank Lattice</p>
  <h4>Live \(\mathcal{B}(\pi)\) Collapser &amp; \((2U+1) \times T\) Lattice Path</h4>
  <p class="dsp-lab-desc">Edit comma-separated frame emissions (use <code>&Oslash;</code> or <code>_</code> for blank) to watch adjacent deduplication, blank stripping, and the active path on the expanded CTC lattice.</p>
  <div class="dsp-controls">
    <input id="w4-seq-input" class="dsp-input" type="text" value="Ø, c, c, Ø, a, a, t" aria-label="CTC frame emissions" style="flex:1;min-width:220px;">
    <button class="dsp-btn primary" type="button" data-w4-preset="Ø, c, c, Ø, a, a, t">cat (Ø,c,c,Ø,a,a,t)</button>
    <button class="dsp-btn" type="button" data-w4-preset="h, e, l, l, o">hello merge trap</button>
    <button class="dsp-btn" type="button" data-w4-preset="h, e, l, Ø, l, o">hello fixed (w/ Ø)</button>
  </div>
  <div class="dsp-grid">
    <div class="dsp-readout"><strong>Step 1 · Dedup Adjacent:</strong><div id="w4-dedup-out" class="dsp-pill-row"></div></div>
    <div class="dsp-readout"><strong>Step 2 · Strip Blanks \(\mathcal{B}(\pi)\):</strong><div id="w4-collapse-out" class="dsp-pill-row"></div></div>
  </div>
  <canvas id="w4-lattice-canvas" class="dsp-canvas dsp-canvas-tall"></canvas>
</section>
"""

CH5_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 5 Causal Mask and Cross-Attention Sandbox">
  <p class="dsp-lab-eyebrow">Interactive Attention Lab · Scaled Softmax &amp; Cross-Lingual Alignment</p>
  <h4>Inspect \(1/\sqrt{d_k}\) Scaling, Causal Masking &amp; Hindi–English Reordering</h4>
  <p class="dsp-lab-desc">Compare Section 2.2's exact \(2 \times 3\) self-attention trace against a \(4 \times 4\) English-to-Hindi SOV cross-attention map. Hover any matrix cell to inspect logits, softmax weights, and output context vectors.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" id="w5-mode-btn" data-mode="self">Mode: 2&times;3 Self-Attention (Sec. 2.2)</button>
    <button class="dsp-btn" type="button" id="w5-mask-btn" data-mask="on">Causal Mask: ON</button>
    <button class="dsp-btn" type="button" id="w5-scale-btn" data-scale="scaled">Scale: 1/&radic;d_k (0.5)</button>
  </div>
  <div class="dsp-stack">
    <div id="w5-attn-matrix" class="dsp-readout dsp-matrix"></div>
    <div id="w5-context-readout" class="dsp-readout">Hover any attention weight cell to inspect exact dot products and weighted outputs.</div>
  </div>
</section>
"""

CH7_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 7 Greedy vs CTC Prefix Beam Search Lab">
  <p class="dsp-lab-eyebrow">Interactive Decoding Lab · Exact CTC Prefix Beam + Shallow LM Fusion</p>
  <h4>Why Prefix Beam Merges Paths &amp; Beats Greedy Argmax on Ambiguous Frames</h4>
  <p class="dsp-lab-desc">Driven by Section 2.2's 3-frame lattice over <code>[&Oslash;, a, o]</code>: slide frame-0 emission <code>p_0(o)</code> and LM fusion parameters to see Greedy argmax flip or diverge from merged Prefix Beam totals.</p>
  <div class="dsp-slider-row">
    <div class="dsp-slider-box">
      <label for="w7-po-slider"><span>Frame-0 Prob p_0(o)</span><span id="w7-po-val">0.40</span></label>
      <input id="w7-po-slider" type="range" min="0.25" max="0.55" step="0.01" value="0.40">
    </div>
    <div class="dsp-slider-box">
      <label for="w7-lam-slider"><span>LM Weight (\(\lambda\))</span><span id="w7-lam-val">0.00</span></label>
      <input id="w7-lam-slider" type="range" min="0.00" max="2.00" step="0.05" value="0.00">
    </div>
    <div class="dsp-slider-box">
      <label for="w7-beta-slider"><span>Length Bonus (\(\beta\))</span><span id="w7-beta-val">0.00</span></label>
      <input id="w7-beta-slider" type="range" min="0.00" max="1.00" step="0.05" value="0.00">
    </div>
  </div>
  <div class="dsp-grid">
    <div id="w7-greedy-out" class="dsp-readout"></div>
    <div id="w7-beam-list" class="dsp-readout"></div>
  </div>
  <canvas id="w7-beam-canvas" class="dsp-canvas"></canvas>
</section>
"""

CH9_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 9 RNN-T Lattice and Causal Conv Inspector">
  <p class="dsp-lab-eyebrow">Interactive Streaming Lab · RNN-T 2D Lattice &amp; Causal Receptive Fields</p>
  <h4>Step Through the \((t, u)\) Transducer Grid &amp; Audit Conformer Padding</h4>
  <p class="dsp-lab-desc">Step downward across acoustic frames (emitting <code>&lt;blank&gt;</code>) or rightward along predictor tokens (emitting <code>c, a</code>) on Section 2.2's \(3 \times 3\) RNN-T lattice, and inspect causal vs. symmetric Conv1d lookahead.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" id="w9-step-down">Step Down (&lt;blank&gt;, t+1)</button>
    <button class="dsp-btn primary" type="button" id="w9-step-right">Step Right (Emit Token, u+1)</button>
    <button class="dsp-btn" type="button" id="w9-reset">Reset (0, 0)</button>
    <button class="dsp-btn" type="button" id="w9-conv-toggle" data-causal="causal">Conv1d: Causal (k-1, 0)</button>
  </div>
  <div class="dsp-grid">
    <div id="w9-rnnt-grid" class="dsp-readout"></div>
    <div id="w9-rnnt-status" class="dsp-readout"></div>
  </div>
  <canvas id="w9-conv-canvas" class="dsp-canvas"></canvas>
</section>
"""

CH11_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 11 FastSpeech 2 Length Regulator Lab">
  <p class="dsp-lab-eyebrow">Interactive Acoustic Lab · FastSpeech 2 Length Regulator &amp; Log-Duration Loss</p>
  <h4>Telugu Short vs. Long Vowel Timing (<code>పలు</code> vs. <code>పాలు</code>) &amp; Duration Scaling</h4>
  <p class="dsp-lab-desc">Tune per-phoneme baseline frame counts and <code>duration_control</code> (\(\alpha\)) to observe parallel frame expansion and compare linear vs. \(\ln(d+1)\) MSE gradients under a +2-frame prediction error.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" id="w11-preset-palu">పలు [2, 2, 2, 2]</button>
    <button class="dsp-btn" type="button" id="w11-preset-paalu">పాలు [2, 5, 2, 2]</button>
  </div>
  <div class="dsp-slider-row">
    <div class="dsp-slider-box">
      <label for="w11-dc-slider"><span>duration_control (\(\alpha\))</span><span id="w11-dc-val">1.00&times;</span></label>
      <input id="w11-dc-slider" type="range" min="0.50" max="1.80" step="0.05" value="1.00">
    </div>
    <div class="dsp-slider-box">
      <label for="w11-d1-slider"><span>Phoneme 1 (p)</span><span id="w11-d1-val">2 fr</span></label>
      <input id="w11-d1-slider" type="range" min="1" max="8" step="1" value="2">
    </div>
    <div class="dsp-slider-box">
      <label for="w11-d2-slider"><span>Phoneme 2 (a / aː)</span><span id="w11-d2-val">5 fr</span></label>
      <input id="w11-d2-slider" type="range" min="1" max="10" step="1" value="5">
    </div>
    <div class="dsp-slider-box">
      <label for="w11-d3-slider"><span>Phoneme 3 (l)</span><span id="w11-d3-val">2 fr</span></label>
      <input id="w11-d3-slider" type="range" min="1" max="8" step="1" value="2">
    </div>
  </div>
  <canvas id="w11-timeline-canvas" class="dsp-canvas"></canvas>
  <div id="w11-mse-readout" class="dsp-status"></div>
</section>
"""

CH13_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 13 MAS Dynamic Programming Grid">
  <p class="dsp-lab-eyebrow">Interactive Alignment Lab · VITS / Glow-TTS Monotonic Alignment Search</p>
  <h4>Live \(4 \times 6\) MAS Dynamic Programming &amp; Backtrack Explorer</h4>
  <p class="dsp-lab-desc">Initialized to Section 3.1's \(4 \times 6\) log-likelihood matrix \(L_{i,j}\). Click any cell to boost (+0.5) or penalize (-0.5) its emission affinity and watch \(Q_{i,j}\), optimal backtrack path \(A^*\), and extracted durations \(d_i\) recompute instantly.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" id="w13-mode-btn" data-delta="0.5">Click Mode: Nudge +0.5</button>
    <button class="dsp-btn" type="button" id="w13-reset">Reset Section 3.1 Table</button>
  </div>
  <div id="w13-grid-wrap" class="dsp-matrix"></div>
  <div class="dsp-grid">
    <div id="w13-score-out" class="dsp-readout"></div>
    <div id="w13-dur-out" class="dsp-readout"></div>
  </div>
</section>
"""

CH14_WIDGET_HTML = r"""
<section class="dsp-lab-card" aria-label="Interactive Chapter 14 OT-CFM Euler vs Midpoint ODE Stepper">
  <p class="dsp-lab-eyebrow">Interactive Generative Lab · Flow Matching Numerical ODE Integration</p>
  <h4>1st-Order Euler vs. 2nd-Order Midpoint Solvers Across Step Count \(N\)</h4>
  <p class="dsp-lab-desc">Sweep solver steps from \(N = 1\) to \(16\) across Section 2.3's quadratic test ODE (\(dx/dt = 2t\)) and a curved sinusoidal score trajectory to inspect endpoint discretization error live.</p>
  <div class="dsp-controls">
    <button class="dsp-btn primary" type="button" id="w14-path-btn" data-ode="quad">ODE: Straight OT / Quadratic (dx/dt = 2t)</button>
  </div>
  <div class="dsp-slider-row">
    <div class="dsp-slider-box">
      <label for="w14-steps-slider"><span>Integration Steps (n_steps)</span><span id="w14-steps-val">2 steps</span></label>
      <input id="w14-steps-slider" type="range" min="1" max="16" step="1" value="2">
    </div>
  </div>
  <canvas id="w14-ode-canvas" class="dsp-canvas dsp-canvas-tall"></canvas>
  <div id="w14-err-readout" class="dsp-status"></div>
</section>
"""

CH18_WIDGET_HTML = """
<section class="dsp-lab-card" aria-label="Interactive Chapter 18 Per-Tensor vs Per-Channel INT8 Outlier Lab">
  <p class="dsp-lab-eyebrow">Interactive Production Lab · Weight Quantization Sensitivity</p>
  <h4>Why One Large Neuron Outlier Crushes Per-Tensor INT8 (Yet Leaves Per-Channel Unscathed)</h4>
  <p class="dsp-lab-desc">Drag Row 0's peak outlier weight from <code>0.1</code> to <code>20.0</code> while Row 1 holds quiet weights <code>[0.10, -0.05, 0.02, 0.00]</code>. Watch <code>0.02</code> round to zero under Per-Tensor scaling while <code>Int8QuantizedLinear</code> preserves precision.</p>
  <div class="dsp-controls">
    <label for="w18-outlier-slider" style="font-family:var(--font-mono);font-size:0.8rem;">Row 0 Outlier Peak:</label>
    <input id="w18-outlier-slider" type="range" min="0.1" max="20.0" step="0.1" value="10.0" style="flex:1;min-width:180px;">
    <span id="w18-outlier-val" style="font-family:var(--font-mono);font-size:0.84rem;min-width:60px;">10.0</span>
    <button class="dsp-btn" type="button" id="w18-reset">Reset (10.0)</button>
  </div>
  <div class="dsp-grid">
    <div id="w18-tensor-out" class="dsp-readout"></div>
    <div id="w18-channel-out" class="dsp-readout"></div>
  </div>
  <canvas id="w18-canvas" class="dsp-canvas"></canvas>
</section>
"""

WIDGET_REGISTRY = {
    "ch1": CH1_WIDGET_HTML,
    "ch2": CH2_WIDGET_HTML,
    "ch3": CH3_WIDGET_HTML,
    "ch4": CH4_WIDGET_HTML,
    "ch5": CH5_WIDGET_HTML,
    "ch7": CH7_WIDGET_HTML,
    "ch9": CH9_WIDGET_HTML,
    "ch11": CH11_WIDGET_HTML,
    "ch13": CH13_WIDGET_HTML,
    "ch14": CH14_WIDGET_HTML,
    "ch18": CH18_WIDGET_HTML,
}

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{{ title }} · Speech AI From Scratch</title>
  <script>(function(){try{var t=localStorage.getItem("speech-ai-theme");if(t==="dark"||t==="light")document.documentElement.setAttribute("data-theme",t);var lv=localStorage.getItem("speech-ai-reading-level");if(!lv){var lm=localStorage.getItem("speech-ai-reading-mode");lv=lm==="full"?"advanced":"beginner";}if(lv!=="beginner"&&lv!=="intermediate"&&lv!=="advanced")lv="beginner";document.documentElement.setAttribute("data-reading-level",lv);document.documentElement.setAttribute("data-reading-mode",lv==="advanced"?"full":"simple");}catch(_){document.documentElement.setAttribute("data-reading-level","beginner");document.documentElement.setAttribute("data-reading-mode","simple");}})();</script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="{{ fonts_css }}" rel="stylesheet">
  <link rel="stylesheet" href="{{ katex_css }}">
  <link rel="stylesheet" href="{{ root_rel }}/assets/textbook.css">
</head>
<body data-root="{{ root_rel }}">
  <header class="topbar">
    <div class="topbar-left">
      <button id="menu-toggle" class="menu-btn" type="button" aria-expanded="false" aria-controls="sidebar-nav">Menu</button>
      <a class="brand" href="{{ root_rel }}/index.html">
        <span class="brand-title">Speech AI From Scratch</span>
        <span class="brand-tag">Open Textbook</span>
      </a>
    </div>
    <div class="topbar-actions">
      <div class="mode-switch" role="group" aria-label="Reading level">
        <button id="mode-beginner" class="mode-btn" type="button" data-reading-level="beginner" aria-label="Beginner reading level" title="Beginner level: stories, plain English, analogies, visuals, and use cases open; code and heavy math tucked away">Beg<span class="hide-xs">inner</span></button>
        <button id="mode-intermediate" class="mode-btn" type="button" data-reading-level="intermediate" aria-label="Intermediate reading level" title="Intermediate level: adds step-by-step algorithms, inline Python walkthroughs, and parameter tables">Int<span class="hide-xs">ermediate</span></button>
        <button id="mode-advanced" class="mode-btn" type="button" data-reading-level="advanced" aria-label="Advanced reading level" title="Advanced level: expands every equation, derivation, variable dictionary, and worked numerical calculation">Adv<span class="hide-xs">anced</span></button>
      </div>
      <button id="search-trigger" class="search-trigger" type="button">
        <span class="label">Search chapters, math, refs…</span>
        <kbd>/</kbd>
      </button>
      <button id="theme-toggle" class="theme-btn" type="button">Dark</button>
    </div>
  </header>

  <div class="shell{% if not toc_items %} no-toc{% endif %}">
    <nav id="sidebar-nav" class="sidebar" aria-label="Book Contents">
      <div class="nav-group">
        <div class="nav-heading">Front Matter</div>
        <ul class="nav-list">
          <li><a class="nav-link{% if active_page == 'index' %} active{% endif %}" href="{{ root_rel }}/index.html">Cover &amp; Preface</a></li>
          <li><a class="nav-link{% if active_page == 'references' %} active{% endif %}" href="{{ root_rel }}/references.html">Verified Bibliography</a></li>
          <li><a class="nav-link{% if active_page == 'progress' %} active{% endif %}" href="{{ root_rel }}/progress.html">Chapter Map &amp; Progress</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part I · Audio &amp; DSP</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 1 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
          <li><a class="nav-link{% if active_page == 'nb-01' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-01.html">Notebook 1 · DSP Labs</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part II · ASR (Speech to Text)</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 2 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
          <li><a class="nav-link{% if active_page == 'nb-02' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-02.html">Notebook 2 · ASR Labs</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part III · TTS (Text to Speech)</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 3 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
          <li><a class="nav-link{% if active_page == 'nb-03' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-03.html">Notebook 3 · TTS Labs</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part IV · Production &amp; Capstone</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 4 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
          <li><a class="nav-link{% if active_page == 'ch19-template' %} active{% endif %}" href="{{ root_rel }}/chapter-19-report-template.html">Ch. 19 Report Template</a></li>
          <li><a class="nav-link{% if active_page == 'recipes' %} active{% endif %}" href="{{ root_rel }}/recipes.html">Real-Speech Recipes</a></li>
          <li><a class="nav-link{% if active_page == 'nb-04' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-04.html">Notebook 4 · Production</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part V · Indic EN / HI / TE Track</div>
        <ul class="nav-list">
          <li><a class="nav-link{% if active_page == 'part-05-indic' %} active{% endif %}" href="{{ root_rel }}/part-05-indic.html">Part V · Indic Speech Guide</a></li>
          <li><a class="nav-link{% if active_page == 'nb-05' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-05.html">Notebook 5 · Indic Track</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part VI · Frontier Speech-LLMs</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 6 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
          <li><a class="nav-link{% if active_page == 'nb-06' %} active{% endif %}" href="{{ root_rel }}/notebooks/phase-06.html">Notebook 6 · Frontier LLMs</a></li>
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part VII · Understanding &amp; S2ST</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 7 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Part VIII · Live Voice Agents</div>
        <ul class="nav-list">
          {% for ch in chapters if ch.part == 8 %}
          <li><a class="nav-link{% if active_page == ch.slug %} active{% endif %}" href="{{ root_rel }}/{{ ch.out }}">{{ ch.short_title }}</a></li>
          {% endfor %}
        </ul>
      </div>

      <div class="nav-group">
        <div class="nav-heading">Visual Atlas</div>
        <ul class="nav-list">
          {% for dg in diagrams %}
          <li><a class="nav-link{% if active_page == dg.slug %} active{% endif %}" href="{{ root_rel }}/{{ dg.out }}">{{ dg.title }}</a></li>
          {% endfor %}
        </ul>
      </div>
    </nav>
    <div id="sidebar-backdrop" class="sidebar-backdrop" aria-hidden="true"></div>

    <main class="main">
      <article class="chapter-article{% if wide %} wide-article{% endif %}">
        {% if eyebrow %}
        <div class="chapter-eyebrow">{{ eyebrow }}</div>
        {% endif %}
        {{ body_html | safe }}

        {% if active_page.startswith('chapter-') and active_page != 'chapter-19-report-template' %}
        <div class="chapter-complete-bar" data-chapter-slug="{{ active_page }}">
          <div class="chapter-complete-copy">
            <strong>Your reading progress</strong>
            <span class="chapter-complete-status">Personal tracker — saved locally in this browser.</span>
          </div>
          <button id="chapter-complete-btn" class="complete-btn" type="button" data-chapter-slug="{{ active_page }}" aria-pressed="false">Mark read</button>
        </div>
        {% endif %}

        {% if prev_item or next_item %}
        <nav class="chapter-pager" aria-label="Chapter Navigation">
          <div>
            {% if prev_item %}
            <a class="pager-card prev" href="{{ root_rel }}/{{ prev_item.url }}">
              <div class="pager-label">&larr; Previous</div>
              <div class="pager-title">{{ prev_item.title }}</div>
            </a>
            {% endif %}
          </div>
          <div>
            {% if next_item %}
            <a class="pager-card next" href="{{ root_rel }}/{{ next_item.url }}">
              <div class="pager-label">Next &rarr;</div>
              <div class="pager-title">{{ next_item.title }}</div>
            </a>
            {% endif %}
          </div>
        </nav>
        {% endif %}
      </article>
    </main>

    {% if toc_items %}
    <aside class="toc-aside" aria-label="On This Page">
      <div class="toc-title">On This Page</div>
      <ul class="toc-links">
        {% for item in toc_items %}
        <li class="lvl-{{ item.level }}"><a href="#{{ item.id }}">{{ item.text }}</a></li>
        {% endfor %}
      </ul>
    </aside>
    {% endif %}
  </div>

  <div id="search-modal" class="search-modal" role="dialog" aria-modal="true" aria-label="Search Textbook">
    <div class="search-box">
      <div class="search-input-wrap">
        <input id="search-input" class="search-input" type="search" placeholder="Search chapters, formulas, concepts, citations…">
      </div>
      <div id="search-results" class="search-results"></div>
    </div>
  </div>

  <script defer src="{{ katex_js }}"></script>
  <script defer src="{{ katex_auto_js }}"></script>
  <script>
    document.addEventListener("DOMContentLoaded", function () {
      if (typeof renderMathInElement === "function") {
        renderMathInElement(document.body, {
          delimiters: [
            { left: "\\\\[", right: "\\\\]", display: true },
            { left: "\\\\(", right: "\\\\)", display: false }
          ],
          throwOnError: false
        });
      }
    });
  </script>
  <script src="{{ root_rel }}/search-index.js"></script>
  <script src="{{ root_rel }}/assets/textbook.js"></script>
</body>
</html>
"""


@dataclass(frozen=True)
class TocEntry:
    level: int
    id: str
    text: str


def slugify(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return clean or "section"


def _root_rel(out_rel_path: str) -> str:
    depth = len(Path(out_rel_path).parts) - 1
    return "." if depth == 0 else "/".join([".."] * depth)


def _code_slug(path: Path) -> str:
    rel = path.relative_to(ROOT).as_posix()
    return rel.replace("/", "__").replace(".py", "")


def _protect_fenced_and_math(md_text: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Replace fenced code blocks and LaTeX math spans with safe tokens before Markdown parsing."""
    code_store: dict[str, str] = {}
    math_store: dict[str, str] = {}
    code_idx = 0
    math_idx = 0

    def repl_code(m: re.Match[str]) -> str:
        nonlocal code_idx
        key = f"ZZZCODEBLOCK{code_idx}ZZZ"
        code_idx += 1
        lang = (m.group(1) or "text").strip().lower()
        code = m.group(2)
        if lang in ("output", "expected", "stdout"):
            escaped = html.escape(code.rstrip("\n"), quote=False)
            code_store[key] = (
                f'<div class="code-output-wrap">'
                f'<div class="code-output-label">Expected Output</div>'
                f'<pre class="code-output-pre"><code>{escaped}</code></pre></div>'
            )
            return f"\n\n{key}\n\n"
        try:
            lexer = get_lexer_by_name(lang)
        except Exception:
            lexer = guess_lexer(code) if code.strip() else get_lexer_by_name("text")
        formatter = HtmlFormatter(nowrap=False, cssclass="highlight")
        highlighted = highlight(code, lexer, formatter)
        lang_label = html.escape(lang, quote=False)
        code_store[key] = (
            f'<div class="code-block-wrap" data-lang="{lang_label}">'
            f'<span class="code-lang-badge">{lang_label}</span>'
            f'<button class="copy-btn" type="button">Copy</button>'
            f"{highlighted}</div>"
        )
        return f"\n\n{key}\n\n"

    # Extract fenced code blocks first so shell variables like $HOME are untouched
    text = re.sub(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", repl_code, md_text, flags=re.DOTALL)

    # Protect inline code spans (`...` and ``...``) BEFORE scanning for $...$ math
    inline_code_store: dict[str, str] = {}
    inline_idx = 0

    def repl_inline_code(m: re.Match[str]) -> str:
        nonlocal inline_idx
        key = f"ZZZINLINECODE{inline_idx}ZZZ"
        inline_idx += 1
        inline_code_store[key] = m.group(0)
        return key

    text = re.sub(r"``[^\n]+?``|`[^`\n]+?`", repl_inline_code, text)

    # Extract display math $$...$$ while preserving list indentation
    def repl_display_math(m: re.Match[str]) -> str:
        nonlocal math_idx
        indent = m.group(1) or ""
        key = f"ZZZDISPLAYMATH{math_idx}ZZZ"
        math_idx += 1
        expr = html.escape(m.group(2).strip(), quote=False)
        math_store[key] = f'<div class="math-display">\\[{expr}\\]</div>'
        return f"\n\n{indent}{key}\n\n"

    text = re.sub(r"^([ \t]*)\$\$(.+?)\$\$", repl_display_math, text, flags=re.DOTALL | re.MULTILINE)

    # Extract inline math $...$ (never crossing newlines, inline code, or table pipes)
    def repl_inline_math(m: re.Match[str]) -> str:
        nonlocal math_idx
        key = f"ZZZINLINEMATH{math_idx}ZZZ"
        math_idx += 1
        expr = html.escape(m.group(1), quote=False)
        math_store[key] = f"\\({expr}\\)"
        return key

    table_inline_re = re.compile(r"(?<!\\)\$(?!\s)([^\n$|]+?)(?<!\s)(?<!\\)\$")
    prose_inline_re = re.compile(r"(?<!\\)\$(?!\s)((?:(?!\s\|\s)[^\n$])+?)(?<!\s)(?<!\\)\$")
    processed_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("|"):
            cells = line.split("|")
            line = "|".join(table_inline_re.sub(repl_inline_math, cell) for cell in cells)
        else:
            line = prose_inline_re.sub(repl_inline_math, line)
        processed_lines.append(line)
    text = "".join(processed_lines)

    for key, orig in inline_code_store.items():
        text = text.replace(key, orig)
    text = text.replace(r"\$", "$")
    return text, code_store, math_store


def _rewrite_href(href: str, source_file: Path, root_rel: str) -> str:
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href

    href_path, _, frag = href.partition("#")
    anchor = f"#{frag}" if frag else ""
    if not href_path:
        return anchor

    resolved = (source_file.parent / href_path).resolve()
    try:
        rel_repo = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return href

    for ch in CHAPTER_SPECS:
        if resolved == ch["source"].resolve():
            return f"{root_rel}/{ch['out']}{anchor}"

    if rel_repo == "docs/REFERENCES.md":
        return f"{root_rel}/references.html{anchor}"
    if rel_repo == "docs/citations.json":
        return f"{root_rel}/citations.json{anchor}"
    if rel_repo == "docs/PROGRESS.md":
        return f"{root_rel}/progress.html{anchor}"
    if rel_repo == "docs/part_05_indic_guide.md":
        return f"{root_rel}/part-05-indic.html{anchor}"
    if rel_repo == "docs/chapter_19_report_template.md":
        return f"{root_rel}/chapter-19-report-template.html{anchor}"
    if rel_repo == "notebooks/01_audio_signal_foundations.ipynb":
        return f"{root_rel}/notebooks/phase-01.html{anchor}"
    if rel_repo == "notebooks/02_asr_speech_to_text.ipynb":
        return f"{root_rel}/notebooks/phase-02.html{anchor}"
    if rel_repo == "notebooks/03_tts_text_to_speech.ipynb":
        return f"{root_rel}/notebooks/phase-03.html{anchor}"
    if rel_repo == "notebooks/04_production_speech_ai.ipynb":
        return f"{root_rel}/notebooks/phase-04.html{anchor}"
    if rel_repo == "notebooks/05_indic_multilingual_track.ipynb":
        return f"{root_rel}/notebooks/phase-05.html{anchor}"
    if rel_repo == "notebooks/06_frontier_speech_llms.ipynb":
        return f"{root_rel}/notebooks/phase-06.html{anchor}"
    for dg in DIAGRAM_SPECS:
        if resolved == dg["source"].resolve():
            return f"{root_rel}/{dg['out']}{anchor}"

    for cf in CODE_FILES:
        if resolved == cf.resolve():
            return f"{root_rel}/code/{_code_slug(cf)}.html{anchor}"

    return href


def _transform_quiz_blocks(soup: BeautifulSoup) -> None:
    """Convert Self-Check Quiz Q/A list items into interactive click-to-reveal cards."""
    quiz_heading = None
    for h2 in soup.find_all("h2"):
        if "self-check quiz" in h2.get_text(" ", strip=True).lower():
            quiz_heading = h2
            break
    if not quiz_heading:
        return

    ol = quiz_heading.find_next_sibling("ol")
    if not ol:
        return

    quiz_wrap = soup.new_tag("div", attrs={"class": "quiz-list"})
    for li in ol.find_all("li", recursive=False):
        raw_html = "".join(str(c) for c in li.contents)
        parts = re.split(r"<strong>\s*A:\s*</strong>", raw_html, maxsplit=1)
        if len(parts) != 2:
            continue
        q_html, a_html = parts
        card = soup.new_tag("div", attrs={"class": "quiz-item"})
        q_div = soup.new_tag("div", attrs={"class": "quiz-q"})
        q_div.append(BeautifulSoup(q_html, "html.parser"))
        details = soup.new_tag("details", attrs={"class": "quiz-answer"})
        summary = soup.new_tag("summary")
        summary.string = "Reveal Worked Solution"
        a_div = soup.new_tag("div", attrs={"class": "quiz-answer-body"})
        a_div.append(BeautifulSoup(a_html, "html.parser"))
        details.append(summary)
        details.append(a_div)
        card.append(q_div)
        card.append(details)
        quiz_wrap.append(card)

    if quiz_wrap.contents:
        ol.replace_with(quiz_wrap)


_TRACE_HEADING_RE = re.compile(
    r"(?:worked\s+(?:numerical|signal|statistical|algorithmic|code-mixing)|worked\s+arithmetic|"
    r"exact\s+7-layer\s+conv|concrete\s+parameter\s+&\s+adamw|causal\s+index\s+trace|"
    r"exact\s+12\.5\s+hz\s+bitrate)",
    re.I,
)


def _apply_accessible_reading_layers(soup: BeautifulSoup) -> int:
    """Style Plain-English cards, tag calculation quizzes, and fold heavy math for Simple mode."""
    for bq in soup.find_all("blockquote"):
        head_txt = bq.get_text(" ", strip=True).lower()[:64]
        if "in plain english" in head_txt:
            bq["class"] = [*(bq.get("class") or []), "plain-english-card"]
        elif "a real-world moment" in head_txt or "real-world story" in head_txt:
            bq["class"] = [*(bq.get("class") or []), "story-card"]
        elif "why this problem matters" in head_txt:
            bq["class"] = [*(bq.get("class") or []), "why-card"]
        elif "everyday analogy" in head_txt:
            bq["class"] = [*(bq.get("class") or []), "analogy-card"]
        elif "chapter summary" in head_txt or "key takeaways" in head_txt:
            bq["class"] = [*(bq.get("class") or []), "summary-card"]

    for card in soup.select(".quiz-item"):
        q_div = card.select_one(".quiz-q")
        if q_div is not None and re.search(r"\((?:Calculation|Numerical)\b", q_div.get_text(" ", strip=True)):
            badge = soup.new_tag("span", attrs={"class": "math-tag"})
            badge.string = "Optional Calculation"
            q_div.append(" ")
            q_div.append(badge)

    fold_count = 0
    # 1. Wrap heavy worked numerical / calculation trace sections (keeping heading visible for TOC)
    headings = list(soup.find_all(["h2", "h3"]))
    for h in headings:
        if h.find_parent(class_="math-fold-body") is not None:
            continue
        htext = h.get_text(" ", strip=True)
        htext_l = htext.lower()
        if "self-check quiz" in htext_l or "guided exercises" in htext_l:
            continue
        if not _TRACE_HEADING_RE.search(htext):
            continue
        level = int(h.name[1])
        siblings = []
        cur = h.next_sibling
        while cur is not None:
            cname = getattr(cur, "name", None)
            if cname == "hr":
                break
            if cname in ("h1", "h2", "h3") and int(cname[1]) <= level:
                break
            siblings.append(cur)
            cur = cur.next_sibling
        # Skip whitespace-only segments
        if not any(getattr(n, "name", None) or str(n).strip() for n in siblings):
            continue
        wrap = soup.new_tag("div", attrs={"class": "math-fold math-fold-trace"})
        btn = soup.new_tag("button", attrs={"class": "math-fold-toggle", "type": "button", "aria-expanded": "false"})
        b_badge = soup.new_tag("span", attrs={"class": "math-fold-badge"})
        b_badge.string = "Optional Math"
        b_lbl = soup.new_tag("span", attrs={"class": "math-fold-label"})
        b_lbl.string = "Show step-by-step calculation trace"
        btn.append(b_badge)
        btn.append(b_lbl)
        body = soup.new_tag("div", attrs={"class": "math-fold-body"})
        wrap.append(btn)
        wrap.append(body)
        h.insert_after(wrap)
        for sib in siblings:
            body.append(sib.extract())
        fold_count += 1

    # 2. Wrap remaining standalone display equations (skip proofs/traces already tucked away)
    for md_div in list(soup.select(".math-display")):
        if md_div.find_parent(class_="math-fold-body") is not None:
            continue
        if md_div.find_parent("details") is not None:
            continue
        wrap = soup.new_tag("div", attrs={"class": "math-fold math-fold-eq"})
        btn = soup.new_tag("button", attrs={"class": "math-fold-toggle", "type": "button", "aria-expanded": "false"})
        b_badge = soup.new_tag("span", attrs={"class": "math-fold-badge"})
        b_badge.string = "ƒ(x)"
        b_lbl = soup.new_tag("span", attrs={"class": "math-fold-label"})
        b_lbl.string = "Show formula"
        btn.append(b_badge)
        btn.append(b_lbl)
        body = soup.new_tag("div", attrs={"class": "math-fold-body"})
        md_div.replace_with(wrap)
        body.append(md_div)
        wrap.append(btn)
        wrap.append(body)
        fold_count += 1

    # 3. Wrap inline Python code blocks + adjacent Expected Output so Beginner mode stays uncluttered
    for cb in list(soup.select('.code-block-wrap[data-lang="python"]')):
        if cb.find_parent(class_="math-fold-body") is not None:
            continue
        if cb.find_parent(class_="code-fold-body") is not None:
            continue
        if cb.find_parent("details") is not None:
            continue
        pair = [cb]
        nxt = cb.next_sibling
        while nxt is not None and not getattr(nxt, "name", None) and not str(nxt).strip():
            nxt = nxt.next_sibling
        if nxt is not None and getattr(nxt, "name", None) == "div" and "code-output-wrap" in (nxt.get("class") or []):
            pair.append(nxt)
        wrap = soup.new_tag("div", attrs={"class": "code-fold"})
        btn = soup.new_tag("button", attrs={"class": "code-fold-toggle", "type": "button", "aria-expanded": "false"})
        b_badge = soup.new_tag("span", attrs={"class": "code-fold-badge"})
        b_badge.string = "Python"
        b_lbl = soup.new_tag("span", attrs={"class": "code-fold-label"})
        b_lbl.string = "Show Python walkthrough & expected output"
        btn.append(b_badge)
        btn.append(b_lbl)
        body = soup.new_tag("div", attrs={"class": "code-fold-body"})
        cb.insert_before(wrap)
        for node in pair:
            body.append(node.extract())
        wrap.append(btn)
        wrap.append(body)

    return fold_count


def render_markdown_document(
    md_text: str,
    source_file: Path,
    root_rel: str,
    widget_html: str | None = None,
) -> tuple[str, list[TocEntry], str]:
    """Render Markdown to textbook HTML, extract TOC headings, and transform quizzes/links."""
    protected, code_store, math_store = _protect_fenced_and_math(md_text)
    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    raw_html = md.render(protected)
    raw_html = re.sub(
        r"<!--\s*level:(intermediate|advanced):start\s*-->",
        r'<section class="level-section" data-min-level="\1">',
        raw_html,
    )
    raw_html = re.sub(r"<!--\s*level:(intermediate|advanced):end\s*-->", "</section>", raw_html)

    for key, val in code_store.items():
        raw_html = raw_html.replace(f"<p>{key}</p>", val).replace(key, val)
    for key, val in math_store.items():
        raw_html = raw_html.replace(f"<p>{key}</p>", val).replace(key, val)

    soup = BeautifulSoup(raw_html, "html.parser")

    # Clean leading checkbox markers in tables/lists and wrap wide tables safely
    for table in soup.find_all("table"):
        if table.parent and "table-wrap" not in (table.parent.get("class") or []):
            wrap = soup.new_tag("div", attrs={"class": "table-wrap"})
            table.wrap(wrap)
    for td in soup.find_all(["td", "li"]):
        if td.string:
            txt = td.string.strip()
            if txt == "[x]":
                td.string = "Done"
            elif txt == "[ ]":
                td.string = "Planned"

    # Rewrite links
    for a in soup.find_all("a", href=True):
        new_href = _rewrite_href(a["href"], source_file, root_rel)
        a["href"] = new_href
        if new_href.startswith(("http://", "https://")):
            a["target"] = "_blank"
            a["rel"] = "noopener noreferrer"

    # Assign heading IDs and collect TOC entries (h2, h3)
    toc: list[TocEntry] = []
    seen_ids: dict[str, int] = {}
    for heading in soup.find_all(["h2", "h3"]):
        raw_text = re.sub(r"\s+", " ", heading.get_text("")).strip()
        text = re.sub(r"\s+([,.;:?!\)\]])", r"\1", raw_text)
        text = re.sub(r"([\(\[])\s+", r"\1", text)
        base_id = slugify(text)
        count = seen_ids.get(base_id, 0)
        seen_ids[base_id] = count + 1
        hid = base_id if count == 0 else f"{base_id}-{count}"
        heading["id"] = hid
        toc.append(TocEntry(level=int(heading.name[1]), id=hid, text=html.escape(text, quote=False)))

    _transform_quiz_blocks(soup)
    math_fold_count = 0
    if source_file.parent.name == "chapters" or source_file.name == "part_05_indic_guide.md":
        math_fold_count = _apply_accessible_reading_layers(soup)

    # Inject interactive DSP widget before Guided Exercises or Code Walkthrough if requested
    if widget_html:
        anchor_h2 = None
        for h2 in soup.find_all("h2"):
            title_l = h2.get_text(" ", strip=True).lower()
            if "code walkthrough" in title_l or "guided exercises" in title_l:
                anchor_h2 = h2
                break
        widget_soup = BeautifulSoup(widget_html, "html.parser")
        if anchor_h2 is not None:
            anchor_h2.insert_before(widget_soup)
        else:
            soup.append(widget_soup)

    # Estimate reading time (~200 wpm)
    word_count = len(re.findall(r"\w+", soup.get_text(" ")))
    read_mins = max(3, round(word_count / 190))

    # Add metadata strip right after the first H1
    h1 = soup.find("h1")
    if h1 is not None:
        meta = soup.new_tag("div", attrs={"class": "chapter-meta"})
        s1 = soup.new_tag("span")
        s1.string = f"~{read_mins} min read"
        s2 = soup.new_tag("span")
        s2.string = f"Source: {source_file.relative_to(ROOT).as_posix()}"
        meta.append(s1)
        meta.append(s2)
        if math_fold_count > 0:
            s3 = soup.new_tag("span", attrs={"class": "reading-mode-hint"})
            s3.string = "Tip: switch Beginner / Intermediate / Advanced above to change learning depth"
            meta.append(s3)
        h1.insert_after(meta)

    # Add subtle current-level journey banner inside chapter pages & Part V guide
    if (source_file.parent.name == "chapters" or source_file.name == "part_05_indic_guide.md") and soup.find(attrs={"data-min-level": True}) is not None:
        banner = BeautifulSoup(
            '<div class="level-journey-banner" role="note" aria-label="Current learning path">'
            '<div class="lj-item lj-beginner"><span class="tier-badge tier-beginner">Beginner Path</span> '
            '<strong>Understand the concept</strong> — everyday analogies, visuals, playable audio, and zero unexplained math.</div>'
            '<div class="lj-item lj-intermediate"><span class="tier-badge tier-intermediate">Intermediate Path</span> '
            '<strong>Understand how it works</strong> — adds step-by-step algorithms, numerical intuition, real Python code, and pipeline internals.</div>'
            '<div class="lj-item lj-advanced"><span class="tier-badge tier-advanced">Advanced Path</span> '
            '<strong>Mathematics &amp; research</strong> — full derivations, formal proofs, tensor contracts, engineering trade-offs, and primary papers.</div>'
            '</div>',
            "html.parser",
        )
        first_h1 = soup.find("h1")
        if first_h1 is not None:
            meta_el = first_h1.find_next_sibling(class_="chapter-meta")
            (meta_el or first_h1).insert_after(banner)

    if source_file.name == "PROGRESS.md":
        dash = BeautifulSoup(
            '<section id="progress-dashboard" class="progress-dashboard" aria-label="Your Reading Progress">'
            '<div class="progress-dash-head">'
            '<div><div class="progress-dash-eyebrow">Your Personal Reading Progress (Saved Locally)</div>'
            '<div id="progress-dash-count" class="progress-dash-count">0 / 28 chapters read</div></div>'
            '<button id="progress-reset-btn" class="progress-reset-btn" type="button">Reset</button>'
            '</div>'
            '<div class="progress-track"><div id="progress-dash-fill" class="progress-fill" style="width:0%"></div></div>'
            '</section>',
            "html.parser",
        )
        first_h1 = soup.find("h1")
        if first_h1 is not None:
            meta_el = first_h1.find_next_sibling(class_="chapter-meta")
            (meta_el or first_h1).insert_after(dash)

    plain_headings = html.unescape(" ".join(item.text for item in toc))
    body_html = f'<div class="prose">{str(soup)}</div>'
    return body_html, toc, plain_headings


def _execute_notebook_to_node(nb_path: Path, execute: bool) -> nbformat.NotebookNode:
    if not execute:
        return nbformat.read(str(nb_path), as_version=4)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_nb = Path(tmpdir) / nb_path.name
        env = os.environ.copy()
        env["IPYTHONDIR"] = str(Path(tmpdir) / "ipy")
        env["JUPYTER_CONFIG_DIR"] = str(Path(tmpdir) / "jcfg")
        env["JUPYTER_DATA_DIR"] = str(Path(tmpdir) / "jdata")
        env["JUPYTER_RUNTIME_DIR"] = str(Path(tmpdir) / "jrun")
        src_path = str(ROOT / "src")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--output",
                str(tmp_nb),
                str(nb_path),
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return nbformat.read(str(tmp_nb), as_version=4)


def render_notebook_page(
    nb_path: Path,
    heading_title: str,
    meta_label: str,
    execute: bool,
    root_rel: str,
) -> tuple[str, list[TocEntry]]:
    nb = _execute_notebook_to_node(nb_path, execute=execute)
    formatter = HtmlFormatter(nowrap=False, cssclass="highlight")
    py_lexer = get_lexer_by_name("python")
    repo_rel = nb_path.relative_to(ROOT).as_posix()

    parts: list[str] = [
        '<div class="prose">',
        f"<h1>{html.escape(heading_title)}</h1>",
        f'<div class="chapter-meta"><span>{html.escape(meta_label)}</span>'
        f'<span>Source: {html.escape(repo_rel)}</span></div>',
    ]
    toc: list[TocEntry] = []

    for cell in nb.cells:
        if cell.cell_type == "markdown":
            html_frag, cell_toc, _ = render_markdown_document(cell.source, nb_path, root_rel)
            # Strip outer prose wrapper & redundant meta from fragment
            frag_soup = BeautifulSoup(html_frag, "html.parser")
            for meta in frag_soup.select(".chapter-meta"):
                meta.decompose()
            parts.append(f'<div class="nb-cell">{frag_soup.decode_contents()}</div>')
            toc.extend(cell_toc)
        elif cell.cell_type == "code":
            if not cell.source.strip():
                continue
            code_html = highlight(cell.source, py_lexer, formatter)
            parts.append(
                '<div class="nb-cell"><div class="code-block-wrap">'
                '<button class="copy-btn" type="button">Copy</button>'
                f"{code_html}</div>"
            )
            for output in cell.get("outputs", []):
                otype = output.get("output_type")
                if otype == "stream":
                    txt = html.escape(output.get("text", ""))
                    if txt.strip():
                        parts.append(f'<pre class="nb-stdout">{txt}</pre>')
                elif otype in ("execute_result", "display_data"):
                    data = output.get("data", {})
                    if "image/png" in data:
                        b64 = data["image/png"].replace("\n", "")
                        parts.append(
                            f'<div class="nb-output"><img alt="Notebook Matplotlib Output" '
                            f'src="data:image/png;base64,{b64}"></div>'
                        )
                    elif "text/plain" in data:
                        txt = html.escape(data["text/plain"])
                        if txt.strip() and not txt.startswith("&lt;Figure"):
                            parts.append(f'<pre class="nb-stdout">{txt}</pre>')
            parts.append("</div>")

    parts.append("</div>")
    return "\n".join(parts), toc


def build_home_html(root_rel: str, citation_count: int) -> str:
    return f"""
<div class="hero-book">
  <div class="chapter-eyebrow">An Open, Source-Verified Engineering Textbook</div>
  <h1>Speech AI From Scratch</h1>
  <p class="hero-lead">
    Learn every concept in modern Speech AI—from sound waves and spectrograms to Whisper, Conformer, VITS,
    HiFi-GAN, voice agents, and Indian-language systems—through plain-English guides, visual diagrams,
    interactive browser labs, runnable Python, and verified primary papers. <strong>New to the math?</strong>
    Every chapter starts with a jargon-free overview; keep the top-bar toggle on <strong>Simple</strong> to
    tuck heavy calculations away, or switch to <strong>Full Math</strong> anytime.
  </p>
  <div class="cta-row">
    <a class="cta-btn primary" href="{root_rel}/chapters/chapter-01.html">Start Reading Chapter 1 &rarr;</a>
    <a class="cta-btn secondary" href="{root_rel}/notebooks/phase-01.html">Open Visual Notebook 1</a>
    <a class="cta-btn secondary" href="{root_rel}/references.html">Verify Primary Citations ({citation_count})</a>
  </div>
</div>

<div class="prose">
  <h2>Part I — Audio &amp; Signal-Processing Foundations</h2>
  <p>Every concept in Part I is covered across five modalities: intuitive acoustics and physics, full mathematical derivations, raw from-scratch Python parity-tested against <code>librosa</code> and <code>SciPy</code>, interactive Matplotlib &amp; Web Audio experiments, and worked self-check quizzes.</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-01.html">
    <div class="toc-card-num">Part I · Chapter 1</div>
    <h3>Sampling, PCM &amp; Waveforms</h3>
    <p>Source–filter vocal production, aliasing proof, dBFS, SQNR derivation, G.711 &mu;-law companding, and autocorrelation F0 pitch.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-02.html">
    <div class="toc-card-num">Part I · Chapter 2</div>
    <h3>Fourier, STFT, Mel &amp; MFCC</h3>
    <p>Euler phasors, DFT orthogonality, Cooley–Tukey Radix-2 FFT, window leakage, COLA STFT, cepstrum, and Furui &Delta; features.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-03.html">
    <div class="toc-card-num">Part I · Chapter 3</div>
    <h3>Filters, Wiener, VAD &amp; Aug</h3>
    <p>SOS Butterworth filters, causal streaming, Boll spectral subtraction vs. Wiener denoising, VAD hangover, reverb, and SpecAugment.</p>
  </a>
</div>

<div class="prose">
  <h2>Part II — Automatic Speech Recognition (ASR)</h2>
  <p>Chapters 4–9 walk from probabilistic HMM–GMMs and CTC to Whisper attention, self-supervised representations (Wav2Vec 2.0, HuBERT, XLS-R), CTC beam search &amp; LoRA, EN/HI/TE code-switching, and streaming Conformer RNN-T (<a href="{root_rel}/notebooks/phase-02.html">open Visual Notebook 2</a>).</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-04.html">
    <div class="toc-card-num">Part II · Chapter 4</div>
    <h3>HMM, GMM &amp; CTC</h3>
    <p>Sequence alignment mystery, Viterbi GMM-HMM paths, CTC blank collapsing, and forward-backward log-semiring loss.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-05.html">
    <div class="toc-card-num">Part II · Chapter 5</div>
    <h3>Attention &amp; Whisper</h3>
    <p>Scaled dot-product QKV attention, causal cross-attention AED, 30 s Conv1d stem, and multitask prompting.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-06.html">
    <div class="toc-card-num">Part II · Chapter 6</div>
    <h3>Wav2Vec 2.0, HuBERT &amp; XLS-R</h3>
    <p>320x raw waveform CNN, time-span masking, Gumbel InfoNCE, HuBERT k-means units, and middle-layer probing.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-07.html">
    <div class="toc-card-num">Part II · Chapter 7</div>
    <h3>Tokenizers, Beam &amp; LoRA</h3>
    <p>Character vs BPE/SentencePiece, Indic UTF-8 fertility, exact prefix beam search + LM rescoring, and LoRA adapters.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-08.html">
    <div class="toc-card-num">Part II · Chapter 8 · Part V Track</div>
    <h3>Multilingual &amp; Indic ASR</h3>
    <p>Checkpoint audits, Cosine LID routing, Telugu/Hindi code-switching CMI, and NFC vs transliteration CER.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-09.html">
    <div class="toc-card-num">Part II · Chapter 9</div>
    <h3>Conformer, RNN-T &amp; Streaming</h3>
    <p>Macaron Conformer blocks, causal Conv padding, 2D RNN-T lattice loss, chunked streaming, and CTC timestamps.</p>
  </a>
</div>

<div class="prose">
  <h2>Part III — Text-to-Speech Synthesis (TTS)</h2>
  <p>Chapters 10–15 cover EN/HI/TE text normalization &amp; Hindi schwa-deletion G2P, Tacotron 2 &amp; FastSpeech 2, Griffin–Lim/WaveNet/HiFi-GAN/Vocos vocoders, end-to-end VITS with MAS alignment, RVQ codecs &amp; flow matching, and zero-shot cross-lingual voice cloning (<a href="{root_rel}/notebooks/phase-03.html">open Visual Notebook 3</a>).</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-10.html">
    <div class="toc-card-num">Part III · Chapter 10 · Part V Track</div>
    <h3>Text Frontend &amp; EN / HI / TE G2P</h3>
    <p>Text normalization, pure-Python ARPAbet fallback, Hindi schwa syncope, and Telugu vowel-preserving akṣara G2P.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-11.html">
    <div class="toc-card-num">Part III · Chapter 11</div>
    <h3>Tacotron 2 &amp; FastSpeech 2</h3>
    <p>Location-Sensitive Attention, always-on Prenet dropout, Length Regulator, Pitch/Energy variance, and speed knobs.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-12.html">
    <div class="toc-card-num">Part III · Chapter 12</div>
    <h3>Griffin–Lim, WaveNet, HiFi-GAN &amp; Vocos</h3>
    <p>Phase recovery convergence, causal dilated blocks, MRF + prime MPD critics, and direct complex iSTFT synthesis.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-13.html">
    <div class="toc-card-num">Part III · Chapter 13</div>
    <h3>VITS, Normalizing Flows &amp; MAS</h3>
    <p>Continuous VAE waveform latents, invertible Affine Coupling Flows, analytic Jacobian KL, and MAS DP aligner.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-14.html">
    <div class="toc-card-num">Part III · Chapter 14</div>
    <h3>RVQ Codecs, VALL-E &amp; Flow Matching</h3>
    <p>Residual Vector Quantization bitrate, straight-through estimator, AR+NAR codec LMs, and OT-CFM ODE samplers.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-15.html">
    <div class="toc-card-num">Part III · Chapter 15 · Part V Track</div>
    <h3>Voice Cloning, GST &amp; EN / HI / TE</h3>
    <p>Attentive SpeakerEncoder, unsupervised Global Style Tokens, FiLM cross-lingual cloning, and consent gating.</p>
  </a>
</div>

<div class="prose">
  <h2>Part IV — Production &amp; Voice AI Systems</h2>
  <p>Chapters 16–20 bridge laboratory prototypes into reliable systems: multi-speaker diarization &amp; CTC forced alignment, statistical ASR/TTS benchmarks, cross-platform INT8 &amp; FastAPI WebSocket serving, SHA-256 experiment hygiene, and the end-to-end Capstone (<a href="{root_rel}/notebooks/phase-04.html">open Visual Notebook 4</a>).</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-16.html">
    <div class="toc-card-num">Part IV · Chapter 16</div>
    <h3>Diarization &amp; Forced Alignment</h3>
    <p>Speaker embeddings, Normalized Laplacian spectral clustering, Hungarian DER decomposition, and CTC word timing.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-17.html">
    <div class="toc-card-num">Part IV · Chapter 17 · Part V Track</div>
    <h3>Benchmarking, MCD &amp; Latency</h3>
    <p>EN/HI/TE WER &amp; CER slicing, DTW-aligned MCD, paired bootstrap CIs, UTMOS, RTF, and p95/p99 tail latency.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-18.html">
    <div class="toc-card-num">Part IV · Chapter 18</div>
    <h3>INT8 Quantization &amp; Serving</h3>
    <p>Per-channel weight quantization (Apple Silicon safe), length-sorted batching, FastAPI REST/WebSockets &amp; Prometheus.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-19.html">
    <div class="toc-card-num">Part IV · Chapter 19</div>
    <h3>Reproducibility &amp; Ablations</h3>
    <p>Deterministic seeds, SHA-256 manifests, speaker-disjoint splits, and structured Markdown ablation reporting.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-20.html">
    <div class="toc-card-num">Part IV · Chapter 20 · Capstone</div>
    <h3>End-to-End Voice AI System</h3>
    <p>Unified DSP, diarization, CTC acoustic model, multilingual G2P, INT8 FastSpeech 2, and HiFi-GAN synthesis.</p>
  </a>
</div>

<div class="prose">
  <h2>Part V — Consolidated EN / HI / TE Indic Track</h2>
  <p>Cross-cutting English, Hindi, and Telugu engineering guide covering Composition Exclusions (<code>U+0958</code>, <code>కై</code>), native &amp; Romanized code-switching, verified checkpoint manifests, and Mozilla Data Collective / IndicVoices-R / FLEURS Parquet datasets (<a href="{root_rel}/part-05-indic.html">open Part V Guide</a> · <a href="{root_rel}/notebooks/phase-05.html">open Visual Notebook 5</a>).</p>
</div>

<div class="prose">
  <h2>Part VI — Frontier Speech-LLMs &amp; Full-Duplex Dialogue</h2>
  <p>Chapters 21–23 extend the book into modern 2023–2026 foundation speech models: Token-and-Duration Transducers (TDT), CosyVoice S³ &amp; MaskGCT parallel TTS, and Kyutai's Moshi &amp; Mimi full-duplex architecture with Indic SentencePiece alignment (<a href="{root_rel}/notebooks/phase-06.html">open Visual Notebook 6</a>).</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-21.html">
    <div class="toc-card-num">Part VI · Chapter 21</div>
    <h3>TDT Transducers</h3>
    <p>Factored token + duration logits, blank zero-duration exclusion, exact RNN-T D_max=0 parity, and frame-skipping decoding.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-22.html">
    <div class="toc-card-num">Part VI · Chapter 22</div>
    <h3>CosyVoice &amp; MaskGCT TTS</h3>
    <p>Supervised ASR-bottleneck S³ semantic tokens + OT-CFM and parallel cosine-scheduled iterative codec unmasking.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-23.html">
    <div class="toc-card-num">Part VI · Chapter 23 · Indic Track</div>
    <h3>Moshi, Mimi &amp; Full-Duplex</h3>
    <p>12.5 Hz Split-RVQ (1.1 kbps), dual-stream Temporal/Depth Transformers, Inner Monologue, and Telugu/Hindi subword pacing.</p>
  </a>
</div>

<div class="prose">
  <h2>Part VII — Speech Understanding, Audio-LLMs &amp; S2ST</h2>
  <p>Chapters 24–26 broaden the textbook beyond ASR and TTS into AudioSet tagging, CLAP contrastive retrieval, Joint SLU, modality projectors for Audio-LLMs, direct speech-to-speech translation (S2ST), and training-free voice conversion (kNN-VC).</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-24.html">
    <div class="toc-card-num">Part VII · Chapter 24</div>
    <h3>Speech Understanding &amp; CLAP</h3>
    <p>Patchified AST, symmetric CLAP retrieval, Joint SLU intent + BIO slots, emotion/VAD, and hysteresis temporal event localization.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-25.html">
    <div class="toc-card-num">Part VII · Chapter 25</div>
    <h3>Audio-LLMs &amp; Projectors</h3>
    <p>Conv-subsampling &amp; Windowed Q-Former adapters, prompt-masked SFT loss, Qwen2-Audio/SALMONN, and O(N²) token budgets.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-26.html">
    <div class="toc-card-num">Part VII · Chapter 26</div>
    <h3>S2ST &amp; Voice Conversion</h3>
    <p>Cascaded vs. direct discrete-unit translation (Seamless), training-free kNN-VC, and pitch/prosody preservation metrics.</p>
  </a>
</div>

<div class="prose">
  <h2>Part VIII — Real-Time Voice Agents &amp; Live Orchestration</h2>
  <p>Chapters 27–28 cover conversational Voice AI engineering: causal Voice Activity Projection (VAP), backchannel vs. barge-in state machines with epoch cancellation, WebRTC/Opus transport, RFC 3550 jitter buffers, and mouth-to-ear latency budgeting.</p>
</div>

<div class="toc-cards">
  <a class="toc-card" href="{root_rel}/chapters/chapter-27.html">
    <div class="toc-card-num">Part VIII · Chapter 27</div>
    <h3>Turn-Taking &amp; Barge-In</h3>
    <p>Causal Voice Activity Projection (VAP), backchannel vs. barge-in FSM with turn_id epochs, and speculative tool scheduling.</p>
  </a>
  <a class="toc-card" href="{root_rel}/chapters/chapter-28.html">
    <div class="toc-card-num">Part VIII · Chapter 28</div>
    <h3>WebRTC &amp; Live Orchestration</h3>
    <p>WebRTC/Opus vs. WebSockets vs. SIP/RTP, RFC 3550 adaptive jitter buffer, bounded memory, and mouth-to-ear latency.</p>
  </a>
</div>

<div class="prose">
  <h2>Textbook Architecture &amp; Eight-Part Map</h2>
  <p>All twenty-eight chapters across eight parts with interactive SVG architecture diagrams (<a href="{root_rel}/diagrams-view/00-curriculum-roadmap.html">view full interactive diagram</a>).</p>
</div>

<div class="diagram-frame-wrap">
  <iframe class="diagram-frame" title="Speech AI Textbook Architecture and Eight-Part Map" src="{root_rel}/diagrams/00-curriculum-roadmap.html"></iframe>
</div>
"""


_STANDALONE_DIAGRAM_HEAD = """
  <script>(function(){try{var t=localStorage.getItem("speech-ai-theme");if(t==="dark"||t==="light")document.documentElement.setAttribute("data-theme",t);window.addEventListener("storage",function(e){if(e.key==="speech-ai-theme"&&(e.newValue==="dark"||e.newValue==="light"))document.documentElement.setAttribute("data-theme",e.newValue);});}catch(_){}})();</script>
  <style id="speechai-standalone-dark">
    .diagram-container { overflow-x: auto; -webkit-overflow-scrolling: touch; overscroll-behavior-x: contain; }
    @media (max-width: 680px) {
      body { padding: 1.5rem 1.1rem; }
      svg { min-width: 720px !important; width: 720px !important; height: auto !important; }
    }
    html[data-theme="dark"] {
      --color-paper: #1d202b;
      --color-paper-2: #252938;
      --color-ink: #eef0f5;
      --color-muted: #d0d5e2;
      --color-soft: #aeb6ca;
      --color-rule: rgba(245,245,245,0.14);
      --color-rule-solid: rgba(245,245,245,0.26);
      --color-accent: #f08a59;
      --color-accent-tint: rgba(240,138,89,0.12);
      --color-link: #739fdf;
    }
    html[data-theme="dark"] body { background: #1d202b; color: #eef0f5; }
    html[data-theme="dark"] h1,
    html[data-theme="dark"] h2,
    html[data-theme="dark"] h3,
    html[data-theme="dark"] .card h3 { color: #eef0f5; }
    html[data-theme="dark"] .subtitle,
    html[data-theme="dark"] .card ul,
    html[data-theme="dark"] .footer { color: #d0d5e2; }
    html[data-theme="dark"] .header-eyebrow,
    html[data-theme="dark"] .card-eyebrow { color: #aeb6ca; }
    html[data-theme="dark"] .card { background: #252938; border-color: rgba(245,245,245,0.14); }
    html[data-theme="dark"] .card-header { border-bottom-color: rgba(245,245,245,0.12); }
    html[data-theme="dark"] .card li::before { color: rgba(245,245,245,0.35); }
    html[data-theme="dark"] svg rect[fill="#f5f5f5"] { fill: #1d202b !important; }
    html[data-theme="dark"] svg rect[fill="#ffffff"] { fill: #252938 !important; }
    html[data-theme="dark"] svg rect[fill="#ececec"] { fill: #252938 !important; }
    html[data-theme="dark"] svg rect[fill="rgba(45,49,66,0.02)"] { fill: rgba(255,255,255,0.03) !important; }
    html[data-theme="dark"] svg rect[fill="rgba(45,49,66,0.04)"] { fill: rgba(255,255,255,0.05) !important; }
    html[data-theme="dark"] svg rect[stroke="#2d3142"] { stroke: #969fb5 !important; }
    html[data-theme="dark"] svg rect[stroke="rgba(45,49,66,0.10)"] { stroke: rgba(245,245,245,0.14) !important; }
    html[data-theme="dark"] svg rect[stroke="rgba(45,49,66,0.35)"] { stroke: rgba(245,245,245,0.38) !important; }
    html[data-theme="dark"] svg rect[stroke="rgba(79,93,117,0.4)"],
    html[data-theme="dark"] svg rect[stroke="rgba(79,93,117,0.45)"] { stroke: rgba(208,213,226,0.42) !important; }
    html[data-theme="dark"] svg line[stroke="rgba(45,49,66,0.10)"] { stroke: rgba(245,245,245,0.16) !important; }
    html[data-theme="dark"] svg text[fill="#2d3142"] { fill: #eef0f5 !important; }
    html[data-theme="dark"] svg text[fill="#4f5d75"] { fill: #d0d5e2 !important; }
    html[data-theme="dark"] svg text[fill="#5a6580"] { fill: #aeb6ca !important; }
    html[data-theme="dark"] svg text[fill="#bf4520"] { fill: #f08a59 !important; }
    html[data-theme="dark"] svg text[fill="#2e5aa8"] { fill: #739fdf !important; }
    html[data-theme="dark"] svg path[stroke="#2d3142"],
    html[data-theme="dark"] svg line[stroke="#2d3142"],
    html[data-theme="dark"] svg rect[stroke="#2d3142"] { stroke: #b8c0d4 !important; }
    html[data-theme="dark"] svg path[stroke="#bf4520"],
    html[data-theme="dark"] svg line[stroke="#bf4520"],
    html[data-theme="dark"] svg rect[stroke="#bf4520"] { stroke: #f08a59 !important; }
    html[data-theme="dark"] svg path[stroke="#2e5aa8"],
    html[data-theme="dark"] svg line[stroke="#2e5aa8"],
    html[data-theme="dark"] svg rect[stroke="#2e5aa8"] { stroke: #739fdf !important; }
    html[data-theme="dark"] svg path[stroke="#4f5d75"],
    html[data-theme="dark"] svg line[stroke="#4f5d75"] { stroke: #aeb6ca !important; }
    html[data-theme="dark"] svg marker polygon[fill="#2d3142"] { fill: #b8c0d4 !important; }
    html[data-theme="dark"] svg marker polygon[fill="#4f5d75"] { fill: #aeb6ca !important; }
    html[data-theme="dark"] svg marker polygon[fill="#bf4520"] { fill: #f08a59 !important; }
    html[data-theme="dark"] svg marker polygon[fill="#2e5aa8"] { fill: #739fdf !important; }
  </style>
"""


def _write_diagram_copy(src: Path, dst: Path) -> None:
    raw = src.read_text(encoding="utf-8")
    if "</head>" in raw:
        raw = raw.replace("</head>", f"{_STANDALONE_DIAGRAM_HEAD}\n</head>", 1)
    dst.write_text(raw, encoding="utf-8")


_MODULE_TO_CHAPTER_SLUG = {
    "waveforms": "chapter-01",
    "spectral": "chapter-02",
    "pipeline": "chapter-03",
    "ctc": "chapter-04",
    "whisper_runner": "chapter-05",
    "ssl_features": "chapter-06",
    "finetune": "chapter-07",
    "multilingual": "chapter-08",
    "streaming": "chapter-09",
    "text_frontend": "chapter-10",
    "acoustic": "chapter-11",
    "vocoder": "chapter-12",
    "vits_pipeline": "chapter-13",
    "modern_tts": "chapter-14",
    "multispeaker": "chapter-15",
    "diarization": "chapter-16",
    "benchmark": "chapter-17",
    "serving": "chapter-18",
    "repro": "chapter-19",
    "capstone": "chapter-20",
    "tdt": "chapter-21",
    "semantic_tts": "chapter-22",
    "full_duplex": "chapter-23",
    "audio_understanding": "chapter-24",
    "speech_llm": "chapter-25",
    "s2st_vc": "chapter-26",
    "turn_taking": "chapter-27",
    "voice_agent": "chapter-28",
}


def _code_back_info(cf: Path) -> tuple[str, str, str]:
    rel = cf.relative_to(ROOT).as_posix()
    ch_by_slug = {c["slug"]: c for c in CHAPTER_SPECS}
    m = re.search(r"chapter_(\d+)", rel)
    if m:
        slug = f"chapter-{int(m.group(1)):02d}"
        if slug in ch_by_slug:
            return ch_by_slug[slug]["short_title"], ch_by_slug[slug]["out"], slug
    if cf.stem in _MODULE_TO_CHAPTER_SLUG:
        slug = _MODULE_TO_CHAPTER_SLUG[cf.stem]
        return ch_by_slug[slug]["short_title"], ch_by_slug[slug]["out"], slug
    if "phase5_indic" in rel or "part_05_indic" in rel:
        return "Part V · Indic Speech Guide", "part-05-indic.html", "part-05-indic"
    if rel.startswith("recipes/"):
        return "Real-Speech Recipes", "recipes.html", "recipes"
    if "phase6_frontier" in rel:
        return ch_by_slug["chapter-21"]["short_title"], ch_by_slug["chapter-21"]["out"], "chapter-21"
    if "phase7_understanding" in rel:
        return ch_by_slug["chapter-24"]["short_title"], ch_by_slug["chapter-24"]["out"], "chapter-24"
    if "phase8_agents" in rel:
        return ch_by_slug["chapter-27"]["short_title"], ch_by_slug["chapter-27"]["out"], "chapter-27"
    return "Chapter 1 · Sampling & Waveforms", "chapters/chapter-01.html", "chapter-01"


def build_site(out_dir: Path, execute_notebooks: bool = True) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    (out_dir / "chapters").mkdir(parents=True, exist_ok=True)
    (out_dir / "notebooks").mkdir(parents=True, exist_ok=True)
    (out_dir / "diagrams").mkdir(parents=True, exist_ok=True)
    (out_dir / "diagrams-view").mkdir(parents=True, exist_ok=True)
    (out_dir / "code").mkdir(parents=True, exist_ok=True)

    shutil.copy2(ASSETS_DIR / "textbook.css", out_dir / "assets" / "textbook.css")
    shutil.copy2(ASSETS_DIR / "textbook.js", out_dir / "assets" / "textbook.js")
    docs_assets = ROOT / "docs" / "assets"
    if docs_assets.is_dir():
        shutil.copytree(docs_assets, out_dir / "assets", dirs_exist_ok=True)
    shutil.copy2(ROOT / "docs" / "citations.json", out_dir / "citations.json")
    for dg in DIAGRAM_SPECS:
        _write_diagram_copy(dg["source"], out_dir / dg["raw"])

    citations_data = json.loads((ROOT / "docs" / "citations.json").read_text(encoding="utf-8"))
    citation_count = len(citations_data.get("citations", []))
    env = Environment(autoescape=False)
    tmpl = env.from_string(PAGE_TEMPLATE)

    search_entries: list[dict[str, str]] = []

    def write_page(
        rel_out: str,
        title: str,
        active_page: str,
        body_html: str,
        eyebrow: str = "",
        toc_items: list[TocEntry] | None = None,
        prev_item: dict[str, str] | None = None,
        next_item: dict[str, str] | None = None,
        wide: bool = False,
    ) -> None:
        root_rel = _root_rel(rel_out)
        rendered = tmpl.render(
            title=title,
            active_page=active_page,
            eyebrow=eyebrow,
            body_html=body_html,
            toc_items=toc_items or [],
            chapters=CHAPTER_SPECS,
            diagrams=DIAGRAM_SPECS,
            prev_item=prev_item,
            next_item=next_item,
            wide=wide,
            root_rel=root_rel,
            fonts_css=FONTS_CSS,
            katex_css=KATEX_CSS,
            katex_js=KATEX_JS,
            katex_auto_js=KATEX_AUTO_JS,
        )
        target = out_dir / rel_out
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")

    # 1. Cover page
    write_page(
        "index.html",
        title="Home",
        active_page="index",
        body_html=build_home_html(".", citation_count=citation_count),
        wide=True,
        next_item={"title": CHAPTER_SPECS[0]["short_title"], "url": CHAPTER_SPECS[0]["out"]},
    )
    search_entries.append(
        {
            "title": "Cover & Preface — Speech AI From Scratch",
            "url": "index.html",
            "headings": "Part I Textbook Map Overview",
            "summary": "Eight-part from-scratch Speech AI textbook overview and roadmap (Chapters 1–28).",
        }
    )

    # 2. Chapters (Chapters 1-3)
    for idx, ch in enumerate(CHAPTER_SPECS):
        rel_out = ch["out"]
        root_rel = _root_rel(rel_out)
        widget = WIDGET_REGISTRY.get(ch.get("widget") or "")
        body_html, toc, heading_text = render_markdown_document(
            ch["source"].read_text(encoding="utf-8"),
            source_file=ch["source"],
            root_rel=root_rel,
            widget_html=widget,
        )
        prev_item = (
            {"title": "Cover & Preface", "url": "index.html"}
            if idx == 0
            else {"title": CHAPTER_SPECS[idx - 1]["short_title"], "url": CHAPTER_SPECS[idx - 1]["out"]}
        )
        next_item = (
            {"title": CHAPTER_SPECS[idx + 1]["short_title"], "url": CHAPTER_SPECS[idx + 1]["out"]}
            if idx + 1 < len(CHAPTER_SPECS)
            else {"title": "Chapter Map & Progress", "url": "progress.html"}
        )
        write_page(
            rel_out,
            title=ch["title"],
            active_page=ch["slug"],
            eyebrow=ch["eyebrow"],
            body_html=body_html,
            toc_items=toc,
            prev_item=prev_item,
            next_item=next_item,
        )
        search_entries.append(
            {
                "title": f"{ch['eyebrow']} — {ch['title']}",
                "url": rel_out,
                "headings": heading_text,
                "summary": ch["summary"],
            }
        )

    # 3. References, Progress, Report Template & Part V Guide
    for slug, src_path, out_name, title, eyebrow in [
        ("references", ROOT / "docs" / "REFERENCES.md", "references.html", "Verified Primary Bibliography", "Citations & Trust Layer"),
        ("progress", ROOT / "docs" / "PROGRESS.md", "progress.html", "Textbook Map & Chapter Progress", "Chapter Syllabus"),
        ("part-05-indic", ROOT / "docs" / "part_05_indic_guide.md", "part-05-indic.html", "Part V — Multilingual EN / HI / TE Guide", "Part V · Cross-Cutting Track"),
        ("ch19-template", ROOT / "docs" / "chapter_19_report_template.md", "chapter-19-report-template.html", "Chapter 19 — Experimental Report Template", "Part IV · Research Hygiene"),
        ("recipes", ROOT / "recipes" / "README.md", "recipes.html", "Real-Speech Training & Evaluation Recipes", "Part V / Production · Recipes"),
    ]:
        body_html, toc, heading_text = render_markdown_document(
            src_path.read_text(encoding="utf-8"),
            source_file=src_path,
            root_rel=".",
        )
        write_page(
            out_name,
            title=title,
            active_page=slug,
            eyebrow=eyebrow,
            body_html=body_html,
            toc_items=toc,
        )
        search_entries.append(
            {
                "title": title,
                "url": out_name,
                "headings": heading_text,
                "summary": f"{eyebrow} — primary textbooks, papers, libraries, and dataset licenses.",
            }
        )

    # 4. Notebooks 1–5
    nb_specs = [
        (
            "nb-01",
            ROOT / "notebooks" / "01_audio_signal_foundations.ipynb",
            "notebooks/phase-01.html",
            "Notebook 1 · Audio Foundations",
            "Notebook 1 — Audio & Signal-Processing Visual Labs",
            "Part I (Chapters 1–3) Interactive Outputs",
            "Interactive Lab Notebook · Part I",
            CHAPTER_SPECS[2],
            CHAPTER_SPECS[3],
        ),
        (
            "nb-02",
            ROOT / "notebooks" / "02_asr_speech_to_text.ipynb",
            "notebooks/phase-02.html",
            "Notebook 2 · ASR Visual Labs",
            "Notebook 2 — Automatic Speech Recognition Visual Labs",
            "Part II (Chapters 4–9) Interactive Outputs",
            "Interactive Lab Notebook · Part II",
            CHAPTER_SPECS[8],
            CHAPTER_SPECS[9],
        ),
        (
            "nb-03",
            ROOT / "notebooks" / "03_tts_text_to_speech.ipynb",
            "notebooks/phase-03.html",
            "Notebook 3 · TTS Visual Labs",
            "Notebook 3 — Text-to-Speech Synthesis Visual Labs",
            "Part III (Chapters 10–15) Interactive Outputs",
            "Interactive Lab Notebook · Part III",
            CHAPTER_SPECS[14],
            CHAPTER_SPECS[15],
        ),
        (
            "nb-04",
            ROOT / "notebooks" / "04_production_speech_ai.ipynb",
            "notebooks/phase-04.html",
            "Notebook 4 · Production Visual Labs",
            "Notebook 4 — Production & Voice AI Systems Visual Labs",
            "Part IV (Chapters 16–20) Interactive Outputs",
            "Interactive Lab Notebook · Part IV",
            CHAPTER_SPECS[19],
            {"title": "Part V · Indic Speech Guide", "out": "part-05-indic.html"},
        ),
        (
            "nb-05",
            ROOT / "notebooks" / "05_indic_multilingual_track.ipynb",
            "notebooks/phase-05.html",
            "Notebook 5 · Indic EN/HI/TE Track",
            "Notebook 5 — Consolidated EN / HI / TE Indic Track Visual Labs",
            "Part V Cross-Cutting EN/HI/TE Outputs",
            "Interactive Lab Notebook · Part V",
            {"title": "Part V · Indic Speech Guide", "out": "part-05-indic.html"},
            CHAPTER_SPECS[20],
        ),
        (
            "nb-06",
            ROOT / "notebooks" / "06_frontier_speech_llms.ipynb",
            "notebooks/phase-06.html",
            "Notebook 6 · Frontier Speech-LLMs",
            "Notebook 6 — Frontier Speech-LLMs & Full-Duplex Visual Labs",
            "Part VI (Chapters 21–23) Interactive Outputs",
            "Interactive Lab Notebook · Part VI",
            CHAPTER_SPECS[22],
            CHAPTER_SPECS[23],
        ),
    ]
    for slug, nb_path, out_html, page_title, h1_title, meta_label, eyebrow, prev_spec, next_spec in nb_specs:
        nb_html, nb_toc = render_notebook_page(
            nb_path,
            heading_title=h1_title,
            meta_label=meta_label,
            execute=execute_notebooks,
            root_rel="..",
        )
        prev_link = {"title": prev_spec.get("short_title", prev_spec["title"]), "url": prev_spec["out"]}
        next_link = {"title": next_spec.get("short_title", next_spec["title"]), "url": next_spec["out"]}
        write_page(
            out_html,
            title=page_title,
            active_page=slug,
            eyebrow=eyebrow,
            body_html=nb_html,
            toc_items=nb_toc,
            prev_item=prev_link,
            next_item=next_link,
            wide=True,
        )
        search_entries.append(
            {
                "title": h1_title,
                "url": out_html,
                "headings": " ".join(t.text for t in nb_toc),
                "summary": f"{meta_label} — executed Jupyter notebook with Matplotlib visualizations.",
            }
        )

    # 5. Embedded diagram wrapper pages
    for dg in DIAGRAM_SPECS:
        root_rel = _root_rel(dg["out"])
        frame_html = (
            '<div class="prose">'
            f"<h1>{html.escape(dg['title'])}</h1>"
            f'<p><a href="{root_rel}/{dg["raw"]}" target="_blank" rel="noopener noreferrer">Open standalone fullscreen SVG diagram &nearr;</a></p>'
            "</div>"
            '<div class="diagram-frame-wrap">'
            f'<iframe class="diagram-frame" title="{html.escape(dg["title"])}" src="{root_rel}/{dg["raw"]}"></iframe>'
            "</div>"
        )
        write_page(
            dg["out"],
            title=dg["title"],
            active_page=dg["slug"],
            eyebrow="Visual Atlas · diagram-design",
            body_html=frame_html,
            wide=True,
        )
        search_entries.append(
            {
                "title": f"Diagram — {dg['title']}",
                "url": dg["out"],
                "headings": dg["title"],
                "summary": "Editorial SVG/HTML architecture diagram.",
            }
        )

    # 6. Source code viewer pages so intra-book code links never 404
    py_lexer = get_lexer_by_name("python")
    formatter = HtmlFormatter(nowrap=False, cssclass="highlight")
    for cf in CODE_FILES:
        slug = _code_slug(cf)
        rel_out = f"code/{slug}.html"
        rel_repo = cf.relative_to(ROOT).as_posix()
        back_label, back_url, active_slug = _code_back_info(cf)
        highlighted = highlight(cf.read_text(encoding="utf-8"), py_lexer, formatter)
        code_html = (
            '<div class="prose">'
            f"<h1>{html.escape(rel_repo)}</h1>"
            f'<p class="code-back-nav"><a href="../{back_url}">&larr; Back to {html.escape(back_label)}</a>'
            ' &middot; <a href="../index.html">Cover</a></p>'
            '<div class="code-block-wrap">'
            '<button class="copy-btn" type="button">Copy</button>'
            f"{highlighted}</div></div>"
        )
        write_page(
            rel_out,
            title=rel_repo,
            active_page=active_slug,
            eyebrow="Source Module",
            body_html=code_html,
            wide=True,
        )

    # 7. Search index (JSON + JS for file:// compatibility)
    (out_dir / "search-index.json").write_text(json.dumps(search_entries, indent=2), encoding="utf-8")
    (out_dir / "search-index.js").write_text(
        f"window.__SEARCH_INDEX__ = {json.dumps(search_entries)};\n",
        encoding="utf-8",
    )
    print(f"Built static textbook site at {out_dir} ({len(search_entries)} indexed pages, {len(CODE_FILES)} source pages).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the static textbook HTML website.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: site/)")
    parser.add_argument("--no-exec-notebooks", action="store_true", help="Skip executing notebooks during build")
    args = parser.parse_args(argv)
    build_site(out_dir=args.out, execute_notebooks=not args.no_exec_notebooks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
