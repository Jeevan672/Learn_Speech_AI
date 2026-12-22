# Textbook Map & Chapter Progress

Track each chapter across all five learning modalities: **Theory & Math (`docs/chapters/`)**, **From-Scratch Code (`src/`)**, **CLI Lab (`labs/`)**, **Visuals (`notebooks/` & `diagrams/`)**, and **Tests (`tests/`)**.

## Part I — Audio & Signal-Processing Foundations (Complete)

- [x] **Environment & Citation Layer**: `uv sync --extra dev`, `pytest`, `ruff`, `verify_references.py`
- [x] **Static Textbook Website**: [site/index.html](../site/index.html) (`scripts/build_site.py`)
- [x] **Visual Atlas — Book Roadmap**: [diagrams/00-curriculum-roadmap.html](../diagrams/00-curriculum-roadmap.html)
- [x] **Visual Atlas — Part I DSP Pipeline**: [diagrams/p1-dsp-feature-pipeline.html](../diagrams/p1-dsp-feature-pipeline.html)

| Status | Chapter | Topics | Practical Outcome | Text | Code | Lab | Notebook | Tests |
|---|---|---|---|---|---|---|---|---|
| [x] | **1** | Sampling, amplitude, frequency, PCM, $\mu$-law, waveforms | Load and inspect audio | [Chapter 1](chapters/chapter_01_waveforms.md) | `phase1_dsp/waveforms.py` | `labs/part_01/chapter_01_waveforms.py` | NB 01 | `test_phase1_dsp.py` |
| [x] | **2** | Fourier transform, STFT, windows, FFT, Mel scale, MFCC | Build a spectrogram analyser | [Chapter 2](chapters/chapter_02_spectral_mel_mfcc.md) | `phase1_dsp/spectral.py` | `labs/part_01/chapter_02_spectrogram.py` | NB 01 | `test_phase1_dsp.py` |
| [x] | **3** | Filtering, noise, VAD, resampling, segmentation, augmentation | Build an audio preprocessing pipeline | [Chapter 3](chapters/chapter_03_preprocessing_vad_aug.md) | `phase1_dsp/pipeline.py` | `labs/part_01/chapter_03_pipeline.py` | NB 01 | `test_phase1_dsp.py` |

## All Eight Textbook Parts Complete (Parts I–IV Core, Part V Indic Track, Part VI Frontier, Part VII Understanding/S2ST, Part VIII Live Agents)

### Part II — Automatic Speech Recognition (Complete — Chapters 4–9) + Diagrams 01–04
- [x] Chapter 4: Speech recognition fundamentals, HMM, GMM, CTC → [Chapter 4](chapters/chapter_04_hmm_gmm_ctc.md) · `phase2_asr/ctc.py` · `labs/part_02/chapter_04_ctc.py`
- [x] Chapter 5: Attention, Transformers, Encoder-Decoder, Whisper → [Chapter 5](chapters/chapter_05_transformers_whisper.md) · `phase2_asr/whisper_runner.py` · [Diagram 02](../diagrams/02-whisper.html)
- [x] Chapter 6: Wav2Vec 2.0, HuBERT, XLS-R, self-supervised learning → [Chapter 6](chapters/chapter_06_ssl_wav2vec2_hubert.md) · `phase2_asr/ssl_features.py` · [Diagram 01](../diagrams/01-wav2vec2-hubert.html)
- [x] Chapter 7: Fine-tuning, tokenizers, decoding, beam search, LoRA → [Chapter 7](chapters/chapter_07_finetuning_decoding.md) · `phase2_asr/finetune.py` · `labs/part_02/chapter_07_finetune_decode.py`
- [x] Chapter 8: Multilingual ASR, language identification, code-switching (`en/hi/te`) → [Chapter 8](chapters/chapter_08_multilingual_indic.md) · `phase2_asr/multilingual.py` · `labs/part_02/chapter_08_multilingual.py`
- [x] Chapter 9: Conformer, RNN-T, streaming ASR, VAD and forced alignment → [Chapter 9](chapters/chapter_09_conformer_rnnt_streaming.md) · `phase2_asr/streaming.py` · [Diagram 03](../diagrams/03-conformer.html) · [Diagram 04](../diagrams/04-rnnt.html)
- [x] Notebook 2 & Tests → [Notebook 02](../notebooks/02_asr_speech_to_text.ipynb) · `tests/test_phase2_asr.py`

### Part III — Text-to-Speech Synthesis (Complete — Chapters 10–15) + Diagrams 05–08
- [x] Chapter 10: Text normalization, phonemes, graphemes, G2P (`en/hi/te`) → [Chapter 10](chapters/chapter_10_text_frontend_g2p.md) · `phase3_tts/text_frontend.py` · `labs/part_03/chapter_10_frontend.py`
- [x] Chapter 11: Tacotron 2, FastSpeech 2, acoustic models → [Chapter 11](chapters/chapter_11_tacotron2_fastspeech2.md) · `phase3_tts/acoustic.py` · [Diagram 05](../diagrams/05-tacotron2.html) · [Diagram 06](../diagrams/06-fastspeech2.html)
- [x] Chapter 12: WaveNet, WaveGlow, HiFi-GAN, Vocos → [Chapter 12](chapters/chapter_12_vocoders_griffin_hifigan_vocos.md) · `phase3_tts/vocoder.py` · [Diagram 08](../diagrams/08-hifigan.html)
- [x] Chapter 13: VITS, normalizing flows, MAS alignment → [Chapter 13](chapters/chapter_13_vits_end_to_end.md) · `phase3_tts/vits_pipeline.py` · [Diagram 07](../diagrams/07-vits.html)
- [x] Chapter 14: Autoregressive RVQ codecs, VALL-E, flow matching → [Chapter 14](chapters/chapter_14_modern_codecs_flow_matching.md) · `phase3_tts/modern_tts.py` · `labs/part_03/chapter_14_modern_tts.py`
- [x] Chapter 15: Speaker embeddings, GST, voice cloning, multilingual `en/hi/te` → [Chapter 15](chapters/chapter_15_multispeaker_voice_cloning.md) · `phase3_tts/multispeaker.py` · `labs/part_03/chapter_15_cloning.py`
- [x] Notebook 3 & Tests → [Notebook 03](../notebooks/03_tts_text_to_speech.ipynb) · `tests/test_phase3_tts.py`

### Part IV — Production & Voice AI Systems (Complete — Chapters 16–20)
- [x] Chapter 16: Speaker diarization, spectral clustering, DER & forced alignment → [Chapter 16](chapters/chapter_16_diarization_alignment.md) · `phase4_prod/diarization.py` · `labs/part_04/chapter_16_diarization.py`
- [x] Chapter 17: ASR/TTS benchmarking, MCD, paired bootstrap CI, UTMOS, RTF & tail latency → [Chapter 17](chapters/chapter_17_benchmarking_eval.md) · `phase4_prod/benchmark.py` · `labs/part_04/chapter_17_benchmark.py`
- [x] Chapter 18: Cross-platform INT8 quantization, length batching, FastAPI & Prometheus telemetry → [Chapter 18](chapters/chapter_18_quantization_serving.md) · `phase4_prod/serving.py` · `labs/part_04/chapter_18_serving.py`
- [x] Chapter 19: Deterministic seeds, SHA-256 config manifests & ablation reports → [Chapter 19](chapters/chapter_19_reproducibility_experiments.md) · [Report Template](chapter_19_report_template.md) · `phase4_prod/repro.py` · `labs/part_04/chapter_19_repro.py`
- [x] Chapter 20: End-to-end quantized Voice AI capstone architecture → [Chapter 20](chapters/chapter_20_capstone_architecture.md) · `phase4_prod/capstone.py` · `labs/part_04/chapter_20_capstone.py`
- [x] Notebook 4 & Tests → [Notebook 04](../notebooks/04_production_speech_ai.ipynb) · `tests/test_phase4_prod.py`

### Part V — Multilingual & Indian-Language Systems (Complete — Cross-Cutting `en`, `hi`, `te` Track)
- [x] Consolidated EN / HI / TE guide, Unicode NFC/NFD audit, `te-en`/`hi-en` code-switching, checkpoint audits, Common Voice (Mozilla Data Collective), IndicVoices-R & FLEURS → [Part V Indic Guide](part_05_indic_guide.md) · `phase5_indic/` · `labs/part_05_indic/indic_track_demo.py` · [Notebook 05](../notebooks/05_indic_multilingual_track.ipynb) · `tests/test_phase5_indic.py`

### Part VI — Frontier Speech-LLMs & Full-Duplex Dialogue (Complete — Chapters 21–23) + Diagrams 09–11
- [x] Chapter 21: Token-and-Duration Transducers (TDT) (`D_max=0` RNN-T parity & frame skipping) → [Chapter 21](chapters/chapter_21_tdt_transducers.md) · `phase6_frontier/tdt.py` · `labs/part_06/chapter_21_tdt.py` · [Diagram 09](../diagrams/09-tdt.html)
- [x] Chapter 22: CosyVoice ($S^3$) & MaskGCT parallel masked codec synthesis → [Chapter 22](chapters/chapter_22_cosyvoice_maskgct.md) · `phase6_frontier/semantic_tts.py` · `labs/part_06/chapter_22_semantic_tts.py` · [Diagram 10](../diagrams/10-cosyvoice-maskgct.html)
- [x] Chapter 23: Moshi, Mimi `12.5 Hz` Split-RVQ, Inner Monologue & Indic subword alignment → [Chapter 23](chapters/chapter_23_moshi_full_duplex.md) · `phase6_frontier/full_duplex.py` · `labs/part_06/chapter_23_full_duplex.py` · [Diagram 11](../diagrams/11-moshi-mimi.html)
- [x] Notebook 6 & Tests → [Notebook 06](../notebooks/06_frontier_speech_llms.ipynb) · `tests/test_phase6_frontier.py`

### Part VII — Speech Understanding, Audio-Language Models & S2ST (Complete — Chapters 24–26)
- [x] Chapter 24: Audio Spectrogram Transformer, CLAP retrieval, Joint SLU, emotion/VAD & temporal event localization → [Chapter 24](chapters/chapter_24_speech_understanding.md) · `phase7_understanding/audio_understanding.py` · `labs/part_07/chapter_24_understanding.py`
- [x] Chapter 25: Audio-Language Models (`SpeechGPT`, `SALMONN`, `Qwen2-Audio`, `Qwen2.5-Omni`), projectors & prompt-masked SFT → [Chapter 25](chapters/chapter_25_speech_llm.md) · `phase7_understanding/speech_llm.py` · `labs/part_07/chapter_25_speech_llm.py`
- [x] Chapter 26: Speech-to-Speech Translation (`Translatotron`, `Seamless`) & training-free `kNN-VC` → [Chapter 26](chapters/chapter_26_s2st_vc.md) · `phase7_understanding/s2st_vc.py` · `labs/part_07/chapter_26_s2st_vc.py`
- [x] Tests → `tests/test_phase7_understanding.py`

### Part VIII — Real-Time Conversational Voice Agents (Complete — Chapters 27–28)
- [x] Chapter 27: Turn-taking, causal Voice Activity Projection (`VAP`), backchannel/barge-in FSM & speculative tools → [Chapter 27](chapters/chapter_27_turn_taking.md) · `phase8_agents/turn_taking.py` · `labs/part_08/chapter_27_turn_taking.py`
- [x] Chapter 28: WebRTC/Opus vs. WebSockets vs. SIP/RTP, RFC 3550 jitter buffer, bounded memory & orchestrator → [Chapter 28](chapters/chapter_28_voice_agent.md) · `phase8_agents/voice_agent.py` · `labs/part_08/chapter_28_voice_agent.py`
- [x] Tests → `tests/test_phase8_agents.py`
