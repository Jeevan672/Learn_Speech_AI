# Textbook Map & Chapter Status

This page separates **two different things** so they are never confused:
1. **Your Personal Reading Progress (Saved Locally in Your Browser):** Track which chapters *you* have read using the **"Mark read"** button at the bottom of any chapter (`localStorage`, never uploaded).
2. **Textbook Editorial Status (Authoring Standard):** Shows honestly which chapters have passed the full **3-Level Edition (`Beginner · Intermediate · Advanced`)** modernization & verification gate versus which are still **Legacy Edition** drafts awaiting upgrade.

## Editorial Status Legend

- **3-Level Edition** — Redesigned around the concept with 3 distinct learning paths, custom illustrations/visuals, real worked examples, inline Python + outputs, glossary tooltips, accuracy checks, and live desktop/mobile verification.
- **In Refinement** — Drafted in the modern editorial style; technical precision polish and 3-level separation queued.
- **Legacy Edition** — Complete V1 text, code, lab, quiz, and verified citations; scheduled for 3-level textbook redesign.

---

## Part I — Audio & Signal-Processing Foundations

- **Visual Atlas:** [Book Roadmap](../diagrams/00-curriculum-roadmap.html) · [Part I DSP Pipeline](../diagrams/p1-dsp-feature-pipeline.html) · [Notebook 1](../notebooks/01_audio_signal_foundations.ipynb)

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **1** | **3-Level Edition** | Sampling, PCM, real `"Hello"` 3-way audio demo & digitization SVG | [Chapter 1](chapters/chapter_01_waveforms.md) | `phase1_dsp/waveforms.py` · `labs/part_01/chapter_01_waveforms.py` | `test_phase1_dsp.py` |
| **2** | **3-Level Edition** | Fourier/FFT, STFT, 5-stage `"Hello"` SVG, Mel scale & MFCC | [Chapter 2](chapters/chapter_02_spectral_mel_mfcc.md) | `phase1_dsp/spectral.py` · `labs/part_01/chapter_02_spectrogram.py` | `test_phase1_dsp.py` |
| **3** | **3-Level Edition** | SOS filters SVG, 4-way Wiener/reverb audio, hangover VAD & SpecAugment | [Chapter 3](chapters/chapter_03_preprocessing_vad_aug.md) | `phase1_dsp/pipeline.py` · `labs/part_01/chapter_03_pipeline.py` | `test_phase1_dsp.py` |

## Part II — Automatic Speech Recognition (ASR)

- **Visual Atlas:** [Wav2Vec 2.0 / HuBERT](../diagrams/01-wav2vec2-hubert.html) · [Whisper](../diagrams/02-whisper.html) · [Conformer](../diagrams/03-conformer.html) · [RNN-T](../diagrams/04-rnnt.html) · [Notebook 2](../notebooks/02_asr_speech_to_text.ipynb)

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **4** | **3-Level Edition** | HMM, GMM, CTC, real `"cat"` audio walkthrough & illustrations | [Chapter 4](chapters/chapter_04_hmm_gmm_ctc.md) | `phase2_asr/ctc.py` · `labs/part_02/chapter_04_ctc.py` | `test_phase2_asr.py` |
| **5** | **3-Level Edition** | Attention, Transformers, Whisper, Hindi `1→3→2` audio clip & heatmap | [Chapter 5](chapters/chapter_05_transformers_whisper.md) | `phase2_asr/whisper_runner.py` · `labs/part_02/chapter_05_whisper.py` | `test_phase2_asr.py` |
| **6** | **3-Level Edition** | Wav2Vec 2.0, HuBERT, XLS-R, receptive-field SVG & SSL intuition | [Chapter 6](chapters/chapter_06_ssl_wav2vec2_hubert.md) | `phase2_asr/ssl_features.py` · `labs/part_02/chapter_06_ssl.py` | `test_phase2_asr.py` |
| **7** | **3-Level Edition** | Tokenizers, CTC prefix beam search, shallow LM & LoRA SVG | [Chapter 7](chapters/chapter_07_finetuning_decoding.md) | `phase2_asr/finetune.py` · `labs/part_02/chapter_07_finetune_decode.py` | `test_phase2_asr.py` |
| **8** | **3-Level Edition** | Multilingual ASR, LID, Unicode NFC SVG & code-switching (`en/hi/te`) | [Chapter 8](chapters/chapter_08_multilingual_indic.md) | `phase2_asr/multilingual.py` · `labs/part_02/chapter_08_multilingual.py` | `test_phase2_asr.py` |
| **9** | **3-Level Edition** | Conformer, RNN-T, streaming causality SVG & lattice lab | [Chapter 9](chapters/chapter_09_conformer_rnnt_streaming.md) | `phase2_asr/streaming.py` · `labs/part_02/chapter_09_streaming.py` | `test_phase2_asr.py` |

## Part III — Text-to-Speech Synthesis (TTS)

- **Visual Atlas:** [Tacotron 2](../diagrams/05-tacotron2.html) · [FastSpeech 2](../diagrams/06-fastspeech2.html) · [VITS](../diagrams/07-vits.html) · [HiFi-GAN](../diagrams/08-hifigan.html) · [Notebook 3](../notebooks/03_tts_text_to_speech.ipynb)

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **10** | **3-Level Edition** | Text normalization, phonemes, Telugu audio pair & schwa SVG (`en/hi/te`) | [Chapter 10](chapters/chapter_10_text_frontend_g2p.md) | `phase3_tts/text_frontend.py` · `labs/part_03/chapter_10_frontend.py` | `test_phase3_tts.py` |
| **11** | **3-Level Edition** | Tacotron 2 vs. FastSpeech 2 SVG, Length Regulator & Variance Adaptor | [Chapter 11](chapters/chapter_11_tacotron2_fastspeech2.md) | `phase3_tts/acoustic.py` · `labs/part_03/chapter_11_acoustic.py` | `test_phase3_tts.py` |
| **12** | **3-Level Edition** | Real 3-way vocoder audio, Griffin–Lim curve, HiFi-GAN & Vocos | [Chapter 12](chapters/chapter_12_vocoders_griffin_hifigan_vocos.md) | `phase3_tts/vocoder.py` · `labs/part_03/chapter_12_vocoder.py` | `test_phase3_tts.py` |
| **13** | **3-Level Edition** | VITS, normalizing flows, MAS DP trace SVG & interactive grid | [Chapter 13](chapters/chapter_13_vits_end_to_end.md) | `phase3_tts/vits_pipeline.py` · `labs/part_03/chapter_13_vits.py` | `test_phase3_tts.py` |
| **14** | **3-Level Edition** | RVQ residual SVG, VALL-E & OT flow-matching ODE stepper | [Chapter 14](chapters/chapter_14_modern_codecs_flow_matching.md) | `phase3_tts/modern_tts.py` · `labs/part_03/chapter_14_modern_tts.py` | `test_phase3_tts.py` |
| **15** | **3-Level Edition** | Speaker embeddings, GST, FiLM cloning SVG, consent & safety (`en/hi/te`) | [Chapter 15](chapters/chapter_15_multispeaker_voice_cloning.md) | `phase3_tts/multispeaker.py` · `labs/part_03/chapter_15_cloning.py` | `test_phase3_tts.py` |

## Part IV — Production & Voice AI Systems

- **Companion:** [Ch. 19 Report Template](chapter_19_report_template.md) · [Notebook 4](../notebooks/04_production_speech_ai.ipynb)

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **16** | **3-Level Edition** | Real 2-speaker meeting WAV, DER timeline SVG (`31.9%` baseline), spectral clustering & alignment | [Chapter 16](chapters/chapter_16_diarization_alignment.md) | `phase4_prod/diarization.py` · `labs/part_04/chapter_16_diarization.py` | `test_phase4_prod.py` |
| **17** | **3-Level Edition** | Corpus WER/CER, tail-latency SVG (`p99 = 31.9× p50`), DTW-MCD & paired bootstrap CI | [Chapter 17](chapters/chapter_17_benchmarking_eval.md) | `phase4_prod/benchmark.py` · `labs/part_04/chapter_17_benchmark.py` | `test_phase4_prod.py` |
| **18** | **3-Level Edition** | INT8 vs FP32 & padding SVG (`3.89×` MLP / `58→3.8%` pad), FastAPI scaffold & bounded `/metrics` | [Chapter 18](chapters/chapter_18_quantization_serving.md) | `phase4_prod/serving.py` · `labs/part_04/chapter_18_serving.py` | `test_phase4_prod.py` |
| **19** | **3-Level Edition** | Speaker-disjoint splits, verified SHA-256 config hashes, ablations & report template | [Chapter 19](chapters/chapter_19_reproducibility_experiments.md) | `phase4_prod/repro.py` · `labs/part_04/chapter_19_repro.py` | `test_phase4_prod.py` |
| **20** | **3-Level Edition** | End-to-end Voice AI capstone, M4 vs RTX 4060 TTFB budget SVG & launch checklist | [Chapter 20](chapters/chapter_20_capstone_architecture.md) | `phase4_prod/capstone.py` · `labs/part_04/chapter_20_capstone.py` | `test_phase4_prod.py` |

## Part V — Multilingual & Indian-Language Systems (`en` / `hi` / `te`)

- **Guide & Notebook:** [Part V Indic Guide](part_05_indic_guide.md) (**3-Level Edition**, verified `2026-12-23` · not a numbered chapter) · `phase5_indic/` · `labs/part_05_indic/indic_track_demo.py` · [Notebook 5](../notebooks/05_indic_multilingual_track.ipynb) · `tests/test_phase5_indic.py` (`en`/`hi`/`te` audio + 6 SVGs)

## Part VI — Frontier Speech-LLMs & Full-Duplex Dialogue

- **Visual Atlas:** [TDT](../diagrams/09-tdt.html) · [CosyVoice / MaskGCT](../diagrams/10-cosyvoice-maskgct.html) · [Moshi / Mimi](../diagrams/11-moshi-mimi.html) · [Notebook 6](../notebooks/06_frontier_speech_llms.ipynb)

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **21** | **3-Level Edition** | Token-and-Duration Transducers (TDT), factorization & blank-`d=0` rules | [Chapter 21](chapters/chapter_21_tdt_transducers.md) | `phase6_frontier/tdt.py` · `labs/part_06/chapter_21_tdt.py` | `test_phase6_frontier.py` |
| **22** | Legacy Edition | CosyVoice ($S^3$) & MaskGCT parallel masked codec TTS | [Chapter 22](chapters/chapter_22_cosyvoice_maskgct.md) | `phase6_frontier/semantic_tts.py` · `labs/part_06/chapter_22_semantic_tts.py` | `test_phase6_frontier.py` |
| **23** | Legacy Edition | Moshi, Mimi `12.5 Hz` Split-RVQ & Inner Monologue | [Chapter 23](chapters/chapter_23_moshi_full_duplex.md) | `phase6_frontier/full_duplex.py` · `labs/part_06/chapter_23_full_duplex.py` | `test_phase6_frontier.py` |

## Part VII — Speech Understanding, Audio-Language Models & S2ST

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **24** | Legacy Edition | AST, CLAP retrieval, Joint SLU, emotion & events | [Chapter 24](chapters/chapter_24_speech_understanding.md) | `phase7_understanding/audio_understanding.py` · `labs/part_07/chapter_24_understanding.py` | `test_phase7_understanding.py` |
| **25** | Legacy Edition | Audio-Language Models, projectors & prompt-masked SFT | [Chapter 25](chapters/chapter_25_speech_llm.md) | `phase7_understanding/speech_llm.py` · `labs/part_07/chapter_25_speech_llm.py` | `test_phase7_understanding.py` |
| **26** | Legacy Edition | S2ST (`Translatotron`, `Seamless`) & `kNN-VC` | [Chapter 26](chapters/chapter_26_s2st_vc.md) | `phase7_understanding/s2st_vc.py` · `labs/part_07/chapter_26_s2st_vc.py` | `test_phase7_understanding.py` |

## Part VIII — Real-Time Conversational Voice Agents

| Ch. | Editorial Status | Topics | Chapter | Code & Lab | Tests |
|---:|---|---|---|---|---|
| **27** | Legacy Edition | Causal VAP turn-taking, backchannel & barge-in FSM | [Chapter 27](chapters/chapter_27_turn_taking.md) | `phase8_agents/turn_taking.py` · `labs/part_08/chapter_27_turn_taking.py` | `test_phase8_agents.py` |
| **28** | Legacy Edition | WebRTC/Opus vs. WS vs. SIP/RTP, jitter buffer & memory | [Chapter 28](chapters/chapter_28_voice_agent.md) | `phase8_agents/voice_agent.py` · `labs/part_08/chapter_28_voice_agent.py` | `test_phase8_agents.py` |
