# Chapter 15 — Multi-Speaker Embeddings, Voice Cloning, Emotion & Multilingual EN / HI / TE Synthesis

> **Chapter Goal:** Scale TTS from one frozen studio voice to controllable multi-speaker, emotional, and cross-lingual **English, Hindi, and Telugu** speech—implementing Attentive Statistics **Speaker Encoders**, unsupervised **Global Style Tokens (GST)**, **FiLM-conditioned** zero-shot decoders, multilingual checkpoint auditing, and mandatory voice-cloning consent safeguards (`labs/part_03/chapter_15_cloning.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/multispeaker.py`](../../src/speech_ai/phase3_tts/multispeaker.py)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 15, you will understand—technically and ethically—how zero-shot cloning and multilingual synthesis work:

1. How **Speaker Verification Embeddings** (**SV2TTS**, [Jia et al., 2018](https://arxiv.org/abs/1806.04558); **ECAPA-TDNN**, [Desplanques et al., 2020](https://arxiv.org/abs/2005.07143)) distill arbitrary `3–5 s` clips into fixed L2 unit-norm voiceprint vectors (`||e_spk||_2 = 1`).
2. How **Global Style Tokens (GST)** ([Wang et al., 2018](https://arxiv.org/abs/1803.09017)) learn latent acoustic-prosodic style basis vectors (correlating with speaking rate, pitch range, or energy dynamics) **without labeled emotion datasets**.
3. How **YourTTS** ([Casanova et al., 2021](https://arxiv.org/abs/2112.02418)), **Meta MMS-TTS**, and **AI4Bharat Indic-TTS / IndicF5** separate *linguistic phonemes* from *speaker timbre*—cloning an English voice cleanly into **Telugu** or **Hindi** while guarding against foreign accent leakage and unverified checkpoint claims (**Qwen3-TTS** lacks Indic languages!).
4. Why **speaker consent verification (`verify_voice_cloning_consent`) and watermarking** are non-negotiable engineering requirements in real systems.

> **In Plain English (No Math Needed):**
> Earlier chapters built one fixed voice. Here we split speech into **two knobs**: *what words are said* and *whose voice says them*.
> - **Speaker Embeddings ("Voice Fingerprint"):** A short audio sample gets boiled down into a compact summary vector capturing vocal timbre — plug in a new speaker's fingerprint and the model reads any sentence in that voice.
> - **Style Tokens (GST):** Extra learned knobs that capture expressiveness (calm, energetic, soft) — and because voice cloning can be misused, always gate it behind **explicit speaker consent**.

---

## 1. Zero-Shot Speaker Embeddings: Disentangling Who Speaks From What Is Said

Traditional multi-speaker TTS assigned a fixed integer ID table (`nn.Embedding(n_speakers, d)`)—requiring hours of retraining every time a new user joined!

**SV2TTS** ([Jia et al., 2018](https://arxiv.org/abs/1806.04558)) flipped that paradigm completely by borrowing an independently trained **Speaker Verification Network** (`SpeakerEncoder` in [`multispeaker.py`](../../src/speech_ai/phase3_tts/multispeaker.py)):
1. Feed a short `3–5`-second reference clip from an unseen speaker through dilated `Conv1d` layers extracting vocal-tract resonances and glottal timbre.
2. Apply **Attentive Statistics Pooling** across active frames (`mean` + `std` weighted by learned frame attention $w_t$)—capturing average formant timbre *plus* pitch dynamic range across variable audio lengths while ignoring background pauses!
3. Project and **L2-normalize** onto the unit hypersphere (`||e_spk||_2 = 1`), where cosine similarity (`cosine_speaker_similarity`) directly quantifies perceptual voice identity!

Now condition the acoustic decoder via **FiLM (Feature-wise Linear Modulation)** inside [`SpeakerConditionedDecoder`](../../src/speech_ai/phase3_tts/multispeaker.py):

$$\tilde{h} = \bigl(1 + \gamma(e_{\text{spk}}, e_{\text{style}})\bigr) \odot h_{\text{text}} + \beta(e_{\text{spk}}, e_{\text{style}})$$

Scaling and shifting hidden features lets one shared backbone render completely unseen voices with zero gradient updates!

### 1.1 Worked Numerical Traces: Attentive Statistics Pooling, SECS & FiLM Conditioning

1. **Attentive Statistics Pooling & L2 Unit Normalization (`T = 3` frames, `C = 2` channels):**  
   Take frame hidden vectors $H = [[2.0, 0.0],\,[1.0, 2.0],\,[3.0, 2.0]]$ with softmax attention weights $w = [0.2, 0.5, 0.3]$:
   - **Weighted Mean $\mu$:** $0.2[2, 0] + 0.5[1, 2] + 0.3[3, 2] = [0.4+0.5+0.9,\, 0+1.0+0.6] = \mathbf{[1.8, 1.6]}$.
   - **Weighted Variance & Std ($\sigma = \sqrt{\sum w_t (h_t - \mu)^2}$):**  
     $0.2[0.2^2, (-1.6)^2] + 0.5[(-0.8)^2, 0.4^2] + 0.3[1.2^2, 0.4^2] = [0.76, 0.64] \implies \sigma = [\sqrt{0.76}, \sqrt{0.64}] = \mathbf{[0.8718, 0.8000]}$.
   - **L2-Normalized Unit Voiceprint (`e_spk`):** Concatenate `stats = [1.8, 1.6, 0.8718, 0.8000]`, norm $\|\text{stats}\|_2 = \sqrt{3.24 + 2.56 + 0.76 + 0.64} = \sqrt{7.20} = \mathbf{2.6833}$:  
     $$e_{\text{spk}} = \frac{\text{stats}}{2.6833} = \mathbf{[0.6708,\, 0.5963,\, 0.3249,\, 0.2981]} \qquad (\|e_{\text{spk}}\|_2 = 1.0)$$
   - **SECS (`cosine_speaker_similarity`):** Comparing against itself yields `1.0`; comparing against a different unit speaker $e_{\text{other}} = [0.6, 0.8, 0.0, 0.0]$ yields $0.6(0.6708) + 0.8(0.5963) = \mathbf{0.8795}$ (exact inner product because both vectors sit on the unit sphere!).

2. **FiLM Modulation Arithmetic:**  
   Given text hidden vector $h_{\text{text}} = [1.0, -2.0]$ with predicted scale residual $\gamma = [0.5, -0.2]$ and shift $\beta = [0.1, 0.4]$:  
   $$\tilde{h} = (1 + \gamma) \odot h_{\text{text}} + \beta = [1.5(1.0) + 0.1,\; 0.8(-2.0) + 0.4] = \mathbf{[1.6, -1.2]}$$

<details class="quiz-answer">
<summary>Engineering Proof — Why Factoring (1 + &gamma;) Beats Raw &gamma; At Initialization</summary>
<div class="quiz-answer-body">
<p>If FiLM linear projections initialize weights &amp; biases near <code>0</code>, raw <code>&gamma; &odot; h + &beta;</code> wipes out every text feature at epoch 0 (<code>0 &odot; h = 0</code>), starving encoder gradients! Writing <code>(1 + &gamma;) &odot; h + &beta;</code> centers initialization cleanly on the <strong>identity map</strong> (<code>1 &odot; h + 0 = h</code>) so text articulation learns stably from step 1 while speaker/style timbre smoothly perturbs channel gains.</p>
</div>
</details>

---

## 2. Unsupervised Style & Emotion Control: Global Style Tokens (GST)

Ask human annotators to label 10,000 hours of speech for *"sad"*, *"sarcastic"*, or *"excited newsreader"* and annotation consistency collapses immediately. Instead, **Global Style Tokens** ([Wang et al., 2018](https://arxiv.org/abs/1803.09017); `GlobalStyleTokens` in [`multispeaker.py`](../../src/speech_ai/phase3_tts/multispeaker.py)) discover prosody dimensions **unsupervised**:
- Pass any reference clip through a convolutional GRU reference encoder into one global prosody query vector.
- Run **Multi-Head Attention** over a tiny bank of $K = 8..10$ shared trainable **Style Token basis vectors** (`softmax` weights summing cleanly to `1.0`).
- **Two Magical Uses at Inference:**
  1. **Reference Prosody Transfer:** Speak an exciting cricket commentary clip as reference $\to$ apply its inferred style vector onto calm news text!
  2. **Manual Style Mixing (`gst.mix_styles`):** Pin `[0.8, 0.2, 0, ...]` or sweep individual basis token weights smoothly from neutral reading toward energetic urgency!

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch15-cln-title fig-ch15-cln-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch15-cln-title">Cross-Lingual Zero-Shot TTS &amp; Style Conditioning Architecture</title>
  <desc id="fig-ch15-cln-desc">Shows explicit consent gate authorizing reference audio encoding into L2 speaker embedding and Global Style Token prosody weights, fused via FiLM modulation onto normalized English, Hindi, or Telugu IPA tokens while checking speaker consistency.</desc>
  <defs>
    <marker id="cl-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="cl-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge-accent" marker-end="url(#cl-arr-acc)" x1="176" y1="64" x2="220" y2="44"/>
  <line class="ef-edge" marker-end="url(#cl-arr)" x1="176" y1="64" x2="220" y2="96"/>
  <line class="ef-edge" marker-end="url(#cl-arr)" x1="176" y1="152" x2="220" y2="152"/>
  <line class="ef-edge-accent" marker-end="url(#cl-arr-acc)" x1="436" y1="44" x2="482" y2="86"/>
  <line class="ef-edge" marker-end="url(#cl-arr)" x1="436" y1="96" x2="482" y2="96"/>
  <line class="ef-edge" marker-end="url(#cl-arr)" x1="436" y1="152" x2="482" y2="112"/>
  <line class="ef-edge-accent" marker-end="url(#cl-arr-acc)" x1="654" y1="98" x2="682" y2="98"/>
  <rect class="ef-card-accent" x="16" y="20" width="160" height="86" rx="8"/>
  <text class="ef-eyebrow-accent" x="96" y="42" text-anchor="middle">CONSENT GATE</text>
  <text class="ef-title" x="96" y="64" text-anchor="middle">3s Prompt + Auth</text>
  <text class="ef-mono" x="96" y="84" text-anchor="middle">consent_verified=True</text>
  <rect class="ef-card" x="16" y="122" width="160" height="60" rx="8"/>
  <text class="ef-title" x="96" y="146" text-anchor="middle">EN / HI / TE Text</text>
  <text class="ef-mono" x="96" y="164" text-anchor="middle">Ch.10 Normalized IPA</text>
  <rect class="ef-card-accent" x="224" y="16" width="212" height="52" rx="8"/>
  <text class="ef-title" x="330" y="38" text-anchor="middle">SpeakerEncoder (L2)</text>
  <text class="ef-mono" x="330" y="56" text-anchor="middle">Attentive mean+std -&gt; e_spk</text>
  <rect class="ef-card" x="224" y="72" width="212" height="48" rx="8"/>
  <text class="ef-title" x="330" y="92" text-anchor="middle">Global Style Tokens</text>
  <text class="ef-mono" x="330" y="108" text-anchor="middle">MHA over K style atoms</text>
  <rect class="ef-card" x="224" y="124" width="212" height="56" rx="8"/>
  <text class="ef-title" x="330" y="148" text-anchor="middle">Lang ID + IPA Embeds</text>
  <text class="ef-mono" x="330" y="166" text-anchor="middle">HI schwa / TE length safe</text>
  <rect class="ef-card-link" x="486" y="44" width="168" height="108" rx="8"/>
  <text class="ef-eyebrow-link" x="570" y="68" text-anchor="middle">ZERO-SHOT FUSION</text>
  <text class="ef-title" x="570" y="94" text-anchor="middle">FiLM Decoder</text>
  <text class="ef-body" x="570" y="116" text-anchor="middle">(1 + γ)·h_text + β</text>
  <text class="ef-mono" x="570" y="136" text-anchor="middle">cross-lingual clone</text>
  <rect class="ef-card" x="686" y="44" width="118" height="108" rx="8"/>
  <text class="ef-eyebrow" x="745" y="68" text-anchor="middle">EVAL + SAFETY</text>
  <text class="ef-title" x="745" y="94" text-anchor="middle">Spk Sim +</text>
  <text class="ef-body" x="745" y="116" text-anchor="middle">Watermark</text>
  <text class="ef-mono" x="745" y="136" text-anchor="middle">SECS &amp; WER</text>
</svg>
<figcaption><strong>Figure 15.1 — Cross-Lingual Zero-Shot Cloning Architecture:</strong> Disentangling L2 speaker identity, unsupervised GST prosody, and Ch. 10 language-specific phonemes illustrates how zero-shot cloning transfers timbre across scripts—while actual cross-lingual naturalness depends strongly on training data and model coverage, and production use requires consent verification and watermarking.</figcaption>
</figure>

---

## 3. Multilingual & Cross-Lingual Synthesis (English / Hindi / Telugu)

How can a speaker who only ever recorded `5` seconds of **English** speak crisp **Telugu (`"నమస్కారం"`)** or **Hindi (`"नमस्ते भारत"`)** with their exact own voice?

**YourTTS** ([Casanova et al., 2021](https://arxiv.org/abs/2112.02418)) and modern Indic cloning models (**AI4Bharat Indic-TTS** & **IndicF5**, [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R)) combine three crucial ingredients:
1. **Shared Phonological Input + Language Embedding (`lang_emb`):** Converting scripts into IPA (`Ch. 10`) maps shared consonants like `/p, k, m, n, s/` across English, Hindi, and Telugu identically while allowing retroflex `/ʈ, ɖ/` and Telugu vowel quantities (`a` vs `aː`) cleanly!
2. **Speaker Consistency Loss (SCL) & SECS:** Feed generated cloned audio *back* through the frozen `SpeakerEncoder` during training and maximize cosine similarity with the prompt embedding (**Speaker Encoder Cosine Similarity — `SECS`**, computed via `cosine_speaker_similarity(e_gen, e_prompt)` $\to 1.0$)! Without SCL, bilingual models revert lazily toward a monotone average native voice whenever synthesizing unseen languages!
3. **Verify Checkpoint Coverage Honestly!** Remember Chapter 8's audit rule: **`Qwen3-TTS`** ([repo](https://github.com/QwenLM/Qwen3-TTS)) covers 10 major languages **excluding Indian languages (`hi`, `te`)**! When deploying Hindi or Telugu TTS, reach specifically for Indic-verified models (**Meta MMS-TTS**, **AI4Bharat Indic-TTS / IndicF5**, or multilingual models trained on **IndicVoices-R**).

---

## 4. Responsible Voice Cloning: Consent, Watermarking & Ethical Boundaries

Zero-shot 3-second voice cloning introduces severe impersonation, fraud, and non-consensual synthetic media risks. Production engineering teams treat safety as a hard system boundary, not an afterthought:
- **Mandatory Consent Gate (`verify_voice_cloning_consent`):** Never run speaker encoder inference without explicit cryptographic/boolean speaker authorization (`consent_verified=True` raises `PermissionError` otherwise!).
- **Cryptographic Provenance & Imperceptible Watermarking:** Flag synthesized outputs (`watermark_enabled=True`) using spectral/phase watermarks and explicit audit trails so synthetic customer-service or dubbed voices stay identifiable.

### 4.1 Layer-by-Layer Tensor Shape Contract (`src/speech_ai/phase3_tts/multispeaker.py`)
Running `SpeakerEncoder(n_mels=80, channels=64, spk_dim=64)`, `GlobalStyleTokens(n_mels=80, d_style=64, n_tokens=8, n_heads=4)`, and `SpeakerConditionedDecoder(vocab_size=32, d_model=64, n_mels=80)` with `B = 2`, reference Mel `T_ref = 20`, and `N = 12` target phoneme tokens:

| Component & Call | Input Tensors & Shapes | Output Tensors & Exact Shapes | Mathematical Contract |
|---|---|---|---|
| **`SpeakerEncoder.forward`** | `mel [2, 80, 20]` | `e_spk [2, 64]` | Attentive mean+std pooled over `T_ref = 20`, L2 unit normalized (`‖e‖_2 = 1`) |
| **`GlobalStyleTokens.forward`** | `ref_mel [2, 80, 20]` | `style_emb [2, 64]`, `weights [2, 8]` | Multi-head attention weights over `K = 8` learned tokens sum cleanly to `1.0` |
| **`SpeakerConditionedDecoder.forward`** | `tokens [2, 12]`, `spk_emb [2, 64]`, `style_emb [2, 64]` | `mel_out [2, 80, 12]` | Applies `(1 + gamma) * h + beta` FiLM conditioning across text tokens |
| **`verify_voice_cloning_consent`** | `consent_verified=bool`, `watermark_enabled=bool` | `VoiceCloningSafetyCheck` (or `PermissionError`) | Hard pre-execution compliance boundary blocking unauthorized timbre extraction |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/multispeaker.py`](../../src/speech_ai/phase3_tts/multispeaker.py) (`SpeakerEncoder`, `GlobalStyleTokens`, `SpeakerConditionedDecoder`, `cosine_speaker_similarity`, `verify_voice_cloning_consent`) and run Chapter 15's cross-lingual cloning lab:

```bash
uv run python labs/part_03/chapter_15_cloning.py --demo
```

---

## 6. Guided Exercises (Embeddings → Style → Safety)

1. **Cross-Lingual Speaker Consistency Check:** Generate embeddings `e_a` and `e_b` for two distinct synthetic speakers in `SpeakerEncoder` and verify `cosine_speaker_similarity(e_a, e_a) == 1.0` while cross-speaker similarity sits well below `1.0`. Explain how **Speaker Consistency Loss (SCL)** enforces timbre preservation across EN/HI/TE!
2. **Interpolating Unsupervised Style Tokens:** Call `gst.mix_styles` interpolating linearly from Style Token 0 (`1.0 -> 0.0`) into Style Token 3 (`0.0 -> 1.0`) and feed each blend into `SpeakerConditionedDecoder`. Notice smooth shifts in output Mel energy envelopes!
3. **Consent Gate Audit:** Confirm passing `consent_verified=False` into `verify_voice_cloning_consent` aborts synthesis with `PermissionError`, then wire it safely around Telugu/Hindi cross-lingual token sequences from Chapter 10.

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can't a classic multi-speaker lookup table (`nn.Embedding(N_spk, d)`) clone a brand-new user's voice from a 3-second clip without retraining?  
   **A:** A static speaker table only knows speakers fixed inside its index vocabulary during training, whereas an audio-conditioned `SpeakerEncoder` generalizes across vocal-tract features extracted from any short clip at runtime.
2. **Q:** Why does `SpeakerEncoder` compute both attentive **mean** AND **standard deviation** across time frames?  
   **A:** Mean tracks static average vocal-tract formants (timbre identity), while standard deviation captures speaking pitch expressiveness and dynamic articulation spread across phonemes.
3. **Q:** Why does normalizing speaker embeddings onto the unit sphere (`L2 norm = 1`) simplify speaker verification and cloning checks?  
   **A:** Removing magnitude leaves pure angular direction, making cosine similarity (`dot(e_a, e_b)`) scale-invariant against recording volume differences.
4. **Q:** How do Global Style Tokens (`GST`) enable expressive TTS without hand-labeled emotion tags?  
   **A:** An unsupervised reference encoder attends over a fixed bank of learnable basis style tokens via bottlenecked multi-head attention; these latent tokens often correlate with speaking rate, pitch variance, and energy cadence, though their exact acoustic meaning is learned and model-dependent rather than guaranteed semantic emotion labels.
5. **Q:** What happens in cross-lingual cloning (e.g., English prompt $\to$ Telugu speech) without an explicit **Speaker Consistency Loss**?  
   **A:** The synthesizer leans on language-default voices present in Telugu training data, causing timbre drift so the cloned voice stops sounding like the English reference talker.
6. **Q:** Why might an English zero-shot voice cloning model struggle to pronounce Hindi or Telugu accurately even with an audio prompt?  
   **A:** Missing Indic phoneme coverage or wrong G2P frontends (such as omitting Hindi schwa deletion or collapsing Telugu long vowels and retroflex consonants `/ʈ, ɖ/` into flat English alveolars) breaks pronunciation intelligibility regardless of timbre fidelity.
7. **Q:** Why must a production team verify exact TTS checkpoint manifests before assuming `"multilingual"` includes Hindi or Telugu?  
   **A:** Models like `Qwen3-TTS` support 10 specific high-resource languages and omit all Indian languages (`hi`, `te`), requiring explicit verification or selection of Indic-trained checkpoints (`Indic-TTS`, `IndicF5`, `MMS-TTS`).
8. **Q:** What two architectural safeguards belong in every production voice cloning API?  
   **A:** Programmatic speaker-consent authorization before extracting or synthesizing speaker identity, plus embedded provenance watermarking / logging on every generated clip.
9. **Q:** *(Calculation — Attentive Statistics Pooling & SECS)* Given weighted mean $\mu = [1.8, 1.6]$ and weighted standard deviation $\sigma = [\sqrt{0.76}, \sqrt{0.64}] = [0.8718, 0.8000]$, compute the L2 norm of the concatenated vector `stats = [mu; sigma]`, its unit vector $e_{\text{spk}}$, and `SECS` with unit vector $e_{\text{other}} = [0.6, 0.8, 0.0, 0.0]$.  
   **A:** $\|\text{stats}\|_2 = \sqrt{1.8^2 + 1.6^2 + 0.76 + 0.64} = \sqrt{7.20} = \mathbf{2.6833}$. Dividing yields $e_{\text{spk}} = \mathbf{[0.6708, 0.5963, 0.3249, 0.2981]}$, giving $\text{SECS} = 0.6(0.6708) + 0.8(0.5963) = \mathbf{0.8795}$.
10. **Q:** *(Calculation — FiLM Conditioning)* Compute $\tilde{h} = (1 + \gamma) \odot h_{\text{text}} + \beta$ for hidden text vector $h_{\text{text}} = [1.0, -2.0]$, FiLM scale residual $\gamma = [0.5, -0.2]$, and bias shift $\beta = [0.1, 0.4]$.  
    **A:** Channel 0: $(1 + 0.5)(1.0) + 0.1 = \mathbf{1.6}$. Channel 1: $(1 - 0.2)(-2.0) + 0.4 = -1.6 + 0.4 = \mathbf{-1.2}$, yielding $\tilde{h} = \mathbf{[1.6, -1.2]}$.

---

## 8. Verified Primary Sources

- [Style Tokens: Unsupervised Style Modeling, Control and Transfer (Wang et al., 2018 — GST)](https://arxiv.org/abs/1803.09017) — Global Style Token prosody modeling (`gst-2018`)
- [Transfer Learning from Speaker Verification to Multispeaker TTS (Jia et al., 2018 — SV2TTS)](https://arxiv.org/abs/1806.04558) — Zero-shot speaker encoder conditioning (`sv2tts-2018`)
- [ECAPA-TDNN (Desplanques et al., 2020)](https://arxiv.org/abs/2005.07143) — Attentive statistics pooling speaker embeddings (`ecapa-tdnn-2020`)
- [YourTTS (Casanova et al., 2021)](https://arxiv.org/abs/2112.02418) — Cross-lingual zero-shot VITS + Speaker Consistency Loss (`yourtts-2021`)
- [Scaling Speech Technology to 1,000+ Languages (Pratap et al., 2023 — MMS)](https://arxiv.org/abs/2305.13516) — Cross-lingual Indic VITS / adapter TTS (`pratap-mms-2023`)
- [AI4Bharat Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) · [AI4Bharat IndicF5](https://github.com/AI4Bharat/IndicF5) · [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) — Indian-language synthesis ecosystems & manifest audits (`ai4bharat-indic-tts`, `ai4bharat-indicf5`, `qwen3-tts-repo`)
