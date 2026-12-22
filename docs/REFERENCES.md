# Verified Primary Sources & Reference Library

Every concept, derivation, dataset claim, and architecture diagram in this repository links to verified primary sources rather than ungrounded summaries. All external links across documentation and diagrams are tracked in [citations.json](citations.json) and verified via `uv run python scripts/verify_references.py`.

---

## Core Open Textbooks & Courses

| ID | Resource | Authors / Organization | Link |
|---|---|---|---|
| `aalto-speech-book` | *Introduction to Speech Processing* | Bäckström et al. (Aalto University) | https://speechprocessingbook.aalto.fi/ |
| `jos-mdft` | *Mathematics of the Discrete Fourier Transform (DFT)* | Julius O. Smith III (DSPRelated / CCRMA Stanford) | https://www.dsprelated.com/freebooks/mdft/ |
| `jos-sasp` | *Spectral Audio Signal Processing* | Julius O. Smith III (DSPRelated / CCRMA Stanford) | https://www.dsprelated.com/freebooks/sasp/ |
| `hf-audio-course` | *Hugging Face Audio Course* | Hugging Face | https://huggingface.co/learn/audio-course |

> **Additional Canonical Print / Draft Textbooks:** Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed. draft, Stanford); Lawrence R. Rabiner & Ronald W. Schafer, *Theory and Applications of Digital Speech Processing* (Prentice Hall, ISBN `978-0131950311`).

---

## Official Library & Runtime Documentation

| ID | Library / Runtime | Link | Notes |
|---|---|---|---|
| `numpy-docs` | NumPy | https://numpy.org/doc/stable/ | Array math & FFT |
| `scipy-signal-docs` | `scipy.signal` | https://docs.scipy.org/doc/scipy/reference/signal.html | Butterworth filtering, `sosfiltfilt`, `resample_poly`, STFT |
| `scipy-fft-docs` | `scipy.fft` | https://docs.scipy.org/doc/scipy/reference/fft.html | `rfft`, `dct` (DCT-II ortho for MFCC) |
| `librosa-docs` | `librosa` | https://librosa.org/doc/main/ | Reference Mel filterbanks & MFCC parity benchmarks |
| `soundfile-docs` | `python-soundfile` | https://python-soundfile.readthedocs.io/ | Standardized WAV/FLAC I/O via `libsndfile` |
| `torchaudio-docs` | `torchaudio` | https://pytorch.org/audio/ | PyTorch transforms & speech modules |
| `espnet-g2p-en-pypi` | `espnet-g2p-en` | https://pypi.org/project/espnet-g2p-en/ | Maintained English G2P fork (avoids NLTK tagger crash) |
| `onnxruntime-quant-docs` | ONNX Runtime Quantization | https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html | Cross-platform & Apple Silicon INT8 quantization |
| `torchao-repo` | `torchao` | https://github.com/pytorch/ao | Native PyTorch quantization replacing deprecated `torch.ao.quantization` |

---

## Seminal Research Papers (By Part)

### Part I — Audio & Signal-Processing Foundations
- **`itu-g711`**: ITU-T Recommendation G.711. *Pulse code modulation (PCM) of voice frequencies* ($\mu$-law / A-law companding). https://www.itu.int/rec/T-REC-G.711
- **`rabiner-1977`**: L. R. Rabiner (1977). *On the use of autocorrelation analysis for pitch detection*. IEEE TASSP. https://doi.org/10.1109/TASSP.1977.1162905
- **`cooley-tukey-1965`**: J. W. Cooley & J. W. Tukey (1965). *An algorithm for the machine calculation of complex Fourier series* (FFT). Mathematics of Computation. https://doi.org/10.1090/S0025-5718-1965-0178586-1
- **`harris-1978`**: F. J. Harris (1978). *On the use of windows for harmonic analysis with the discrete Fourier transform*. Proceedings of the IEEE. https://doi.org/10.1109/PROC.1978.10837
- **`stevens-volkmann-1937`**: S. S. Stevens, J. Volkmann, & E. B. Newman (1937). *A Scale for the Measurement of the Psychological Magnitude Pitch*. JASA. https://doi.org/10.1121/1.1915893
- **`davis-mermelstein-1980`**: S. B. Davis & P. Mermelstein (1980). *Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences*. IEEE TASSP. https://doi.org/10.1109/TASSP.1980.1163420
- **`furui-1986`**: S. Furui (1986). *Speaker-independent isolated word recognition using dynamic features of speech spectrum* ($\Delta, \Delta\Delta$ MFCCs). IEEE TASSP. https://doi.org/10.1109/TASSP.1986.1164788
- **`boll-1979`**: S. F. Boll (1979). *Suppression of acoustic noise in speech using spectral subtraction*. IEEE TASSP. https://doi.org/10.1109/TASSP.1979.1163209
- **`berouti-1979`**: M. Berouti, R. Schwartz, & J. Makhoul (1979). *Enhancement of speech corrupted by acoustic noise* (oversubtraction $\beta$ & spectral floor $\gamma$). IEEE ICASSP. https://doi.org/10.1109/ICASSP.1979.1170788
- **`lim-oppenheim-1979`**: J. S. Lim & A. V. Oppenheim (1979). *Enhancement and bandwidth compression of noisy speech* (Wiener filtering). Proceedings of the IEEE. https://doi.org/10.1109/PROC.1979.11540
- **`ephraim-malah-1984`**: Y. Ephraim & D. Malah (1984). *Speech enhancement using a minimum-mean square error short-time spectral amplitude estimator* (decision-directed *a priori* SNR). IEEE TASSP. https://doi.org/10.1109/TASSP.1984.1164453
- **`specaugment-2019`**: D. S. Park et al. (2019). *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*. https://arxiv.org/abs/1904.08779

### Part II — ASR: Speech to Text
- **`rabiner-1989`**: L. R. Rabiner (1989). *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*. Proceedings of the IEEE. https://doi.org/10.1109/5.18626
- **`graves-ctc-2006`**: A. Graves et al. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML. https://doi.org/10.1145/1143844.1143891
- **`graves-jaitly-2014`**: A. Graves & N. Jaitly (2014). *Towards End-to-End Speech Recognition with Recurrent Neural Networks* (CTC prefix beam search). ICML (PMLR). https://proceedings.mlr.press/v32/graves14.html
- **`hannun-deepspeech-2014`**: A. Hannun et al. (2014). *Deep Speech: Scaling up end-to-end speech recognition* (CTC + n-gram LM shallow fusion). https://arxiv.org/abs/1412.5567
- **`chan-las-2016`**: W. Chan et al. (2016). *Listen, Attend and Spell: A Neural Network for Large Vocabulary Conversational Speech Recognition*. https://arxiv.org/abs/1508.01211
- **`vaswani-2017`**: A. Vaswani et al. (2017). *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
- **`whisper-2022`**: A. Radford et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. https://arxiv.org/abs/2212.04356
- **`oord-cpc-2018`**: A. van den Oord, Y. Li, & O. Vinyals (2018). *Representation Learning with Contrastive Predictive Coding*. https://arxiv.org/abs/1807.03748
- **`wav2vec2-2020`**: A. Baevski et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. https://arxiv.org/abs/2006.11477
- **`hubert-2021`**: W.-N. Hsu et al. (2021). *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*. https://arxiv.org/abs/2106.07447
- **`xlsr-2021`**: A. Babu et al. (2021). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale*. https://arxiv.org/abs/2111.09296
- **`sennrich-bpe-2016`**: R. Sennrich, B. Haddow, & A. Birch (2016). *Neural Machine Translation of Rare Words with Subword Units* (BPE). https://arxiv.org/abs/1508.07909
- **`kudo-sentencepiece-2018`**: T. Kudo & J. Richardson (2018). *SentencePiece: A simple and language independent subword tokenizer*. https://arxiv.org/abs/1808.06226
- **`hu-lora-2021`**: E. J. Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. https://arxiv.org/abs/2106.09685
- **`pratap-mms-2023`**: V. Pratap et al. (2023). *Scaling Speech Technology to 1,000+ Languages* (MMS). https://arxiv.org/abs/2305.13516
- **`conformer-2020`**: A. Gulati et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*. https://arxiv.org/abs/2005.08100
- **`graves-rnnt-2012`**: A. Graves (2012). *Sequence Transduction with Recurrent Neural Networks* (RNN-T). https://arxiv.org/abs/1211.3711
- **`huggingface-transformers-docs`**: Hugging Face Transformers Audio & ASR Docs. https://huggingface.co/docs/transformers/tasks/asr

### Part III — TTS: Text to Speech
- **`cmudict-repo`**: Carnegie Mellon University Speech Group. *CMU Pronouncing Dictionary (CMUdict)*. https://github.com/cmusphinx/cmudict
- **`choudhury-hindi-schwa-2004`**: M. Choudhury, A. Basu, & S. Sarkar (2004). *A Diachronic Approach for Schwa Deletion in Indo Aryan Languages*. ACL SIGPHON. https://aclanthology.org/W04-0103/
- **`narasimhan-hindi-schwa-2004`**: B. Narasimhan, R. Sproat, & G. Kiraz (2004). *Schwa-deletion in Hindi text-to-speech synthesis*. IJST. https://doi.org/10.1023/B:IJST.0000037075.71599.62
- **`tacotron-2017`**: Y. Wang et al. (2017). *Tacotron: Towards End-to-End Speech Synthesis*. https://arxiv.org/abs/1703.10135
- **`tacotron2-2017`**: J. Shen et al. (2017). *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions*. https://arxiv.org/abs/1712.05884
- **`fastspeech-2019`**: Y. Ren et al. (2019). *FastSpeech: Fast, Robust and Controllable Text to Speech*. https://arxiv.org/abs/1905.09263
- **`fastspeech2-2020`**: Y. Ren et al. (2020). *FastSpeech 2: Fast and High-Quality End-to-End Text to Speech*. https://arxiv.org/abs/2006.04558
- **`badlani-tts-align-2021`**: R. Badlani et al. (2021). *One TTS Alignment To Rule Them All*. https://arxiv.org/abs/2108.10447
- **`griffin-lim-1984`**: D. W. Griffin & J. S. Lim (1984). *Signal Estimation from Modified Short-Time Fourier Transform*. IEEE TASSP. https://doi.org/10.1109/TASSP.1984.1164317
- **`wavenet-2016`**: A. van den Oord et al. (2016). *WaveNet: A Generative Model for Raw Audio*. https://arxiv.org/abs/1609.03499
- **`waveglow-2018`**: R. Prenger et al. (2018). *WaveGlow: A Flow-based Generative Network for Speech Synthesis*. https://arxiv.org/abs/1811.00002
- **`hifigan-2020`**: J. Kong, J. Kim, & J. Bae (2020). *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*. https://arxiv.org/abs/2010.05646
- **`vocos-2023`**: H. Siuzdak (2023). *Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis*. https://arxiv.org/abs/2306.00814
- **`glowtts-2020`**: J. Kim et al. (2020). *Glow-TTS: A Generative Flow for Text-to-Speech via Monotonic Alignment Search*. https://arxiv.org/abs/2005.11129
- **`vits-2021`**: J. Kim, J. Kong, & J. Son (2021). *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech*. https://arxiv.org/abs/2106.06103
- **`soundstream-2021`**: N. Zeghidour et al. (2021). *SoundStream: An End-to-End Neural Audio Codec*. https://arxiv.org/abs/2107.03312
- **`encodec-2022`**: A. Défossez et al. (2022). *High Fidelity Neural Audio Compression*. https://arxiv.org/abs/2210.13438
- **`valle-2023`**: C. Wang et al. (2023). *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E). https://arxiv.org/abs/2301.02111
- **`flowmatching-2022`**: Y. Lipman et al. (2022). *Flow Matching for Generative Modeling*. https://arxiv.org/abs/2210.02747
- **`matcha-tts-2023`**: S. Mehta et al. (2023). *Matcha-TTS: A fast TTS architecture with conditional flow matching*. https://arxiv.org/abs/2309.03199
- **`f5tts-2024`**: Y. Chen et al. (2024). *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*. https://arxiv.org/abs/2410.06885
- **`gst-2018`**: Y. Wang et al. (2018). *Style Tokens: Unsupervised Style Modeling, Control and Transfer in End-to-End Speech Synthesis* (GST). https://arxiv.org/abs/1803.09017
- **`sv2tts-2018`**: Y. Jia et al. (2018). *Transfer Learning from Speaker Verification to Multispeaker Text-To-Speech Synthesis* (SV2TTS). https://arxiv.org/abs/1806.04558
- **`yourtts-2021`**: E. Casanova et al. (2021). *YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone*. https://arxiv.org/abs/2112.02418
- **`ai4bharat-indic-tts`**: AI4Bharat. *Indic-TTS (FastPitch + HiFi-GAN across Hindi, Telugu & Indian languages)*. https://github.com/AI4Bharat/Indic-TTS
- **`ai4bharat-indicf5`**: AI4Bharat. *IndicF5 (Zero-Shot Flow-Matching Indian TTS)*. https://github.com/AI4Bharat/IndicF5

### Part IV — Production & Voice AI Systems
- **`ecapa-tdnn-2020`**: B. Desplanques, J. Thienpondt, & K. Demuynck (2020). *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in Time Delay Neural Networks for Speaker Verification*. https://arxiv.org/abs/2005.07143
- **`bredin-pyannote-2020`**: H. Bredin et al. (2020). *pyannote.audio: neural building blocks for speaker diarization*. https://arxiv.org/abs/1911.01255
- **`park-diarization-review-2022`**: T. J. Park et al. (2022). *A Review of Speaker Diarization: Recent Advances with Deep Learning*. https://arxiv.org/abs/2101.09624
- **`bain-whisperx-2023`**: M. Bain et al. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*. https://arxiv.org/abs/2303.00747
- **`mcauliffe-mfa-2017`**: M. McAuliffe et al. (2017). *Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi*. Interspeech. https://doi.org/10.21437/Interspeech.2017-1386
- **`kubichek-mcd-1993`**: R. F. Kubichek (1993). *Mel-cepstral distance measure for objective speech quality assessment*. IEEE PACRIM. https://doi.org/10.1109/PACRIM.1993.407206
- **`bisani-bootstrap-2004`**: M. Bisani & H. Ney (2004). *Bootstrap estimates for confidence intervals in ASR performance evaluation*. IEEE ICASSP. https://doi.org/10.1109/ICASSP.2004.1326009
- **`saeki-utmos-2022`**: T. Saeki et al. (2022). *UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022*. https://arxiv.org/abs/2204.02152
- **`fastapi-docs`**: FastAPI Documentation (REST & WebSocket Streaming). https://fastapi.tiangolo.com/

### Part VI — Frontier Speech-LLMs & Full-Duplex Dialogue
- **`xu-tdt-2023`**: H. Xu et al. (2023). *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (Token-and-Duration Transducers). https://arxiv.org/abs/2304.06795
- **`cosyvoice-2024`**: Z. Du et al. (2024). *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens* ($S^3$ + OT-CFM). https://arxiv.org/abs/2407.05407
- **`maskgct-2024`**: Y. Wang et al. (2024). *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer*. https://arxiv.org/abs/2409.00750
- **`moshi-2024`**: A. Défossez et al. (2024). *Moshi: a speech-text foundation model for real-time dialogue* (Temporal/Depth LM, Inner Monologue, Mimi Split-RVQ). https://arxiv.org/abs/2410.00037

### Part VII — Speech Understanding, Audio-Language Models & S2ST
- **`ast-2021`**: Y. Gong, Y.-A. Chung, & J. Glass (2021). *AST: Audio Spectrogram Transformer*. https://arxiv.org/abs/2104.01778
- **`clap-2022`**: B. Elizalde, S. Deshmukh, M. Al Ismail, & H. Wang (2022). *CLAP: Learning Audio Concepts From Natural Language Supervision*. https://arxiv.org/abs/2206.04769
- **`beats-2022`**: S. Chen et al. (2022). *BEATs: Audio Pre-Training with Acoustic Tokenizers*. https://arxiv.org/abs/2212.09058
- **`slurp-2020`**: E. Bastianelli, A. Vanzo, P. Swietojanski, & V. Rieser (2020). *SLURP: A Spoken Language Understanding Resource Package*. https://arxiv.org/abs/2011.13205
- **`emotion2vec-2023`**: Z. Ma et al. (2023). *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation*. https://arxiv.org/abs/2312.15185
- **`audioset-2017`**: J. F. Gemmeke et al. (2017). *Audio Set: An ontology and human-labeled dataset for audio events*. IEEE ICASSP. https://doi.org/10.1109/ICASSP.2017.7952261
- **`speechgpt-2023`**: D. Zhang et al. (2023). *SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities*. https://arxiv.org/abs/2305.11000
- **`salmonn-2023`**: C. Tang et al. (2023). *SALMONN: Towards Generic Hearing Abilities for Large Language Models*. https://arxiv.org/abs/2310.13289
- **`qwen2-audio-2024`**: Y. Chu et al. (2024). *Qwen2-Audio Technical Report*. https://arxiv.org/abs/2407.10759
- **`qwen25-omni-2025`**: J. Xu et al. (2025). *Qwen2.5-Omni Technical Report*. https://arxiv.org/abs/2503.20215
- **`translatotron-2019`**: Y. Jia et al. (2019). *Direct speech-to-speech translation with a sequence-to-sequence model*. https://arxiv.org/abs/1904.06037
- **`lee-discrete-s2st-2021`**: A. Lee et al. (2021). *Direct speech-to-speech translation with discrete units*. https://arxiv.org/abs/2107.05604
- **`seamlessm4t-2023`**: L. Barrault et al. (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation*. https://arxiv.org/abs/2308.11596
- **`seamless-2023`**: L. Barrault et al. (2023). *Seamless: Multilingual Expressive and Streaming Speech Translation*. https://arxiv.org/abs/2312.05187
- **`knn-vc-2023`**: M. Baas, B. van Niekerk, & H. Kamper (2023). *Voice Conversion With Just Nearest Neighbors*. https://arxiv.org/abs/2305.18975

### Part VIII — Real-Time Conversational Voice Agents
- **`vap-2022`**: E. Ekstedt & G. Skantze (2022). *Voice Activity Projection: Self-supervised Learning of Turn-taking Events*. https://arxiv.org/abs/2205.09812
- **`dgslm-2022`**: T. A. Nguyen et al. (2022). *Generative Spoken Dialogue Language Modeling*. https://arxiv.org/abs/2203.16502
- **`rfc-8825-webrtc`**: H. Alvestrand (2021). *RFC 8825: Overview: Real-Time Protocols for Browser-Based Applications*. https://datatracker.ietf.org/doc/rfc8825/
- **`rfc-6716-opus`**: J.-M. Valin, K. Vos, & T. Terriberry (2012). *RFC 6716: Definition of the Opus Audio Codec*. https://datatracker.ietf.org/doc/rfc6716/
- **`rfc-3550-rtp`**: H. Schulzrinne et al. (2003). *RFC 3550: RTP: A Transport Protocol for Real-Time Applications*. https://datatracker.ietf.org/doc/rfc3550/
- **`rfc-6455-websocket`**: I. Fette & A. Melnikov (2011). *RFC 6455: The WebSocket Protocol*. https://datatracker.ietf.org/doc/rfc6455/
- **`rfc-3261-sip`**: J. Rosenberg et al. (2002). *RFC 3261: SIP: Session Initiation Protocol*. https://datatracker.ietf.org/doc/rfc3261/

---

## Multilingual Datasets & Checkpoint Verification Sources (Part V)

- **`mozilla-data-collective`** — **Mozilla Data Collective** (https://mozilladatacollective.com/) and **`common-voice-datasets`** (https://commonvoice.mozilla.org/en/datasets):
  > **Important Access Update:** Mozilla Common Voice datasets are now distributed through the **Mozilla Data Collective** platform, requiring account registration, updated terms acceptance (prohibiting speaker re-identification and dataset re-hosting), and an API key for programmatic download.
- **`indicvoices-r-repo`** / **`indicvoices-r-hf`** — **AI4Bharat IndicVoices-R** (https://github.com/AI4Bharat/IndicVoices-R and https://huggingface.co/datasets/ai4bharat/indicvoices_r):
  > Over 1,704 hours of multi-speaker speech across 22 Indian languages (including Hindi and Telugu) released under `CC-BY-4.0`. On Hugging Face (`ai4bharat/indicvoices_r`), the dataset is **gated** (requires logging in via `huggingface-cli login` and accepting terms). Always verify the exact dataset license terms in the repository before commercial deployment.
- **`google-fleurs`** — **Google FLEURS** (https://huggingface.co/datasets/google/fleurs):
  > 102-language speech benchmark including English, Hindi, and Telugu. When loading with `datasets>=4.0`, pass `revision="refs/convert/parquet"` because legacy dataset loading scripts are deprecated.
- **`qwen3-asr-repo`** (https://github.com/QwenLM/Qwen3-ASR) & **`qwen3-tts-repo`** (https://github.com/QwenLM/Qwen3-TTS):
  > Primary model repositories demonstrating why checkpoint language coverage must be verified individually rather than assumed from the word "multilingual" (e.g., `Qwen3-ASR` covers Hindi but not Telugu, while `Qwen3-TTS` lists 10 languages without Indian languages).
