# Chapter 6 — Self-Supervised Speech Representations: Wav2Vec 2.0, HuBERT, and XLS-R

> **Chapter Goal:** Understand why learning directly from unlabeled speech shattered the low-resource bottleneck, compute the exact **7-layer CNN receptive field and stride arithmetic** on `16 kHz` waveforms by hand, verify a concrete **3-candidate InfoNCE + diversity entropy** trace, compare **Wav2Vec 2.0** vs. **HuBERT**, and probe layer representations ([`labs/part_02/chapter_06_ssl.py`](../../labs/part_02/chapter_06_ssl.py)).  
> **Code Module:** [`src/speech_ai/phase2_asr/ssl_features.py`](../../src/speech_ai/phase2_asr/ssl_features.py)  
> **Architecture Diagram:** [`diagrams/01-wav2vec2-hubert.html`](../../diagrams/01-wav2vec2-hubert.html)  
> **Interactive Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 6, you will understand—first physically and conceptually, then numerically, and finally in pure PyTorch:

1. Why transcribing `10,000` hours manually stalls low-resource ASR—and how **Self-Supervised Learning (SSL)** pretrains deep encoders directly from raw unlabeled speech alone.
2. Why naïve MSE waveform masking fails—and how **contiguous time-span masking** (`~200 ms`) over discrete acoustic codes learns phonetic structure cleanly.
3. Exact `ConvFeatureEncoder` `(5, 2, 2, 2, 2, 2, 2)` output-length & **receptive-field arithmetic** (`400` samples = `25 ms` window sliding every `320` samples = `20 ms`), plus concrete **InfoNCE contrastive loss** & **Gumbel codebook diversity entropy** arithmetic.
4. How **HuBERT** replaces Gumbel/InfoNCE with offline **k-means + masked cross-entropy**, and why **intermediate Transformer layers** often transfer better than top layers for downstream ASR (depending on pretraining domain, language mix, and benchmark).

> **In Plain English (No Math Needed):**
> Typing transcripts for millions of hours of audio is wildly expensive — especially for languages like Hindi and Telugu. **Self-supervised learning** lets a model teach itself how speech *sounds* using **unlabeled** recordings first, just like a baby listening for months before reading.
> - **Wav2Vec 2.0:** Hides short snippets of audio and asks the model to pick the true missing piece from a lineup of distractors.
> - **HuBERT:** Groups similar-sounding chunks into rough clusters ("sound families") and plays fill-in-the-blank over masked stretches.
> - **The payoff:** Once pre-trained on raw audio alone, you can often fine-tune on far less labeled data than training from scratch.

---

## 1. The Labeled Data Bottleneck (Especially Outside English)

Supervised Transformer and Conformer models are extraordinarily hungry: achieving strong WER from scratch takes thousands of hours of human-transcribed audio. While English enjoys massive curated benchmarks, transcribing `1` hour of noisy, multi-accent regional Hindi or Telugu speech accurately takes `5–10` hours of skilled linguist time!

Yet the world holds millions of hours of *unlabeled* broadcasts, lectures, podcasts, and voice clips. **Self-Supervised Speech Representation Learning (SSL)** steals BERT's core intuition: *hide spans of the audio itself and train a deep encoder to deduce what belongs inside the masked gap from context!* In published Wav2Vec 2.0 / HuBERT benchmarks (e.g., LibriSpeech with LM decoding), fine-tuning a CTC linear head on **`10` minutes to `1` hour** of labeled audio reached strong low-resource ASR results—though real-world accuracy still depends heavily on domain match, language coverage, benchmark difficulty, and language-model decoding!

---

## 2. Why Naïve "Fill-in-the-Blank" Fails on Continuous Audio

Text owns a clean discrete alphabet (`"The [MASK] sat on the mat"` $\implies$ `"cat"`). Continuous speech does not! Think about what breaks if you mask `200 ms` inside a `16 kHz` waveform and train via plain MSE sample regression:
- A speaker might vary pitch by `3 Hz`, add faint breath turbulence, or shift glottal pulse phase by `2 ms` inside that gap.
- Minimizing MSE averages across every valid pitch and phase—producing **blurry, smeared energy** while burning model capacity memorizing micro-phase jitter and background hiss rather than phoneme boundaries!

Both breakthroughs in speech SSL—**Wav2Vec 2.0** and **HuBERT**—conquer this trap by **discretizing masked speech targets into finite acoustic units** instead of regressing continuous amplitudes!

<figure class="editorial-fig">
<svg viewBox="0 0 820 206" role="img" aria-labelledby="fig-ch6-mask-title fig-ch6-mask-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch6-mask-title">Time-Span Masking &amp; Two SSL Discretization Paths</title>
  <desc id="fig-ch6-mask-desc">Shows 16 kHz audio downsampled 320x into 20ms latents where 10-frame contiguous spans are replaced by learned mask embeddings, feeding parallel Transformer context recovery against quantized Wav2Vec 2.0 or clustered HuBERT targets.</desc>
  <defs>
    <marker id="ssl-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="ssl-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#ssl-arr)" x1="186" y1="98" x2="216" y2="98"/>
  <line class="ef-edge-accent" marker-end="url(#ssl-arr-acc)" x1="406" y1="98" x2="436" y2="98"/>
  <path class="ef-edge-accent" marker-end="url(#ssl-arr-acc)" d="M 594 74 L 614 74 Q 622 74 622 66 L 622 62 Q 622 54 630 54 L 642 54"/>
  <path class="ef-edge" marker-end="url(#ssl-arr)" d="M 594 122 L 614 122 Q 622 122 622 130 L 622 134 Q 622 142 630 142 L 642 142"/>
  <rect class="ef-card" x="16" y="38" width="170" height="120" rx="8"/>
  <text class="ef-eyebrow" x="101" y="64" text-anchor="middle">1. CONV TOKENIZER</text>
  <text class="ef-title" x="101" y="90" text-anchor="middle">320x Strided CNN</text>
  <text class="ef-body" x="101" y="114" text-anchor="middle">16 kHz raw audio</text>
  <text class="ef-mono" x="101" y="136" text-anchor="middle">➔ 50 Hz (20 ms/step)</text>
  <rect class="ef-card-accent" x="220" y="38" width="186" height="120" rx="8"/>
  <text class="ef-eyebrow-accent" x="313" y="64" text-anchor="middle">2. CONTIGUOUS SPAN</text>
  <text class="ef-title" x="313" y="90" text-anchor="middle">Time-Span Masking</text>
  <text class="ef-body" x="313" y="114" text-anchor="middle">Hide 10-frame spans (~200 ms)</text>
  <text class="ef-mono" x="313" y="136" text-anchor="middle">Blocks trivial interpolation</text>
  <rect class="ef-card" x="440" y="38" width="154" height="120" rx="8"/>
  <text class="ef-eyebrow" x="517" y="64" text-anchor="middle">3. TRANSFORMER</text>
  <text class="ef-title" x="517" y="90" text-anchor="middle">Context Encoder</text>
  <text class="ef-body" x="517" y="114" text-anchor="middle">Infers hidden sound</text>
  <text class="ef-body" x="517" y="132" text-anchor="middle">from neighbor phonemes</text>
  <rect class="ef-card-accent" x="646" y="16" width="158" height="76" rx="8"/>
  <text class="ef-eyebrow-accent" x="725" y="38" text-anchor="middle">WAV2VEC 2.0</text>
  <text class="ef-title" x="725" y="58" text-anchor="middle">Gumbel + InfoNCE</text>
  <text class="ef-mono" x="725" y="76" text-anchor="middle">Contrast true vs K negs</text>
  <rect class="ef-card-link" x="646" y="110" width="158" height="76" rx="8"/>
  <text class="ef-eyebrow-link" x="725" y="132" text-anchor="middle">HUBERT</text>
  <text class="ef-title" x="725" y="152" text-anchor="middle">k-Means + Masked CE</text>
  <text class="ef-mono" x="725" y="170" text-anchor="middle">Predict offline unit IDs</text>
</svg>
<figcaption><strong>Figure 6.1 — Why Contiguous Time-Span Masking Works:</strong> Masking only a single <code>20 ms</code> frame is trivial to interpolate linearly; hiding <code>10</code> consecutive frames (<code>~200 ms</code>) wipes out entire vowels/consonants, forcing the Transformer to learn linguistic and acoustic structure.</figcaption>
</figure>

---

## 3. Wav2Vec 2.0: Contrastive Learning Over Learned Acoustic Codes

Inspect [diagrams/01-wav2vec2-hubert.html](../../diagrams/01-wav2vec2-hubert.html) alongside [`ssl_features.py`](../../src/speech_ai/phase2_asr/ssl_features.py):

### 3.1 Exact 7-Layer Conv Feature Encoder Receptive Field & Stride Arithmetic

Instead of hand-crafted STFT Mel filterbanks, **Wav2Vec 2.0** ([Baevski et al., 2020](https://arxiv.org/abs/2006.11477)) ingests raw `16 kHz` waveforms into [`ConvFeatureEncoder`](../../src/speech_ai/phase2_asr/ssl_features.py) using **unpadded valid 1D convolutions** with kernels `k = (10, 3, 3, 3, 3, 2, 2)` and strides `s = (5, 2, 2, 2, 2, 2, 2)`.

Track output length $L_{\text{out}} = \lfloor (L_{\text{in}} - k) / s \rfloor + 1$ and receptive field $R_l = R_{l-1} + (k_l - 1) \cdot S_{l-1}$ (where cumulative stride $S_0 = 1$, $R_0 = 1$) step-by-step on a **`1.0 s` (`16,000`-sample)** audio tensor:

| Conv Layer | Kernel $k_l$ | Stride $s_l$ | Cumulative Stride $S_l$ | Input Samples $\to$ Output Frames | Receptive Field $R_l$ (Samples / ms) |
|---|---|---|---|---|---|
| **L1 (+GroupNorm)** | `10` | `5` | `5` | `16,000 -> 3,199` | `1 + (10 - 1)·1 = 10` (`0.625 ms`) |
| **L2** | `3` | `2` | `10` | `3,199 -> 1,599` | `10 + (3 - 1)·5 = 20` (`1.250 ms`) |
| **L3** | `3` | `2` | `20` | `1,599 -> 799` | `20 + (3 - 1)·10 = 40` (`2.500 ms`) |
| **L4** | `3` | `2` | `40` | `799 -> 399` | `40 + (3 - 1)·20 = 80` (`5.000 ms`) |
| **L5** | `3` | `2` | `80` | `399 -> 199` | `80 + (3 - 1)·40 = 160` (`10.000 ms`) |
| **L6** | `2` | `2` | `160` | `199 -> 99` | `160 + (2 - 1)·80 = 240` (`15.000 ms`) |
| **L7** | `2` | `2` | **`320`** | `99 ->` **`49`** (`49` frames!) | `240 + (2 - 1)·160 =` **`400`** (`25.000 ms`!) |

Notice that remarkable symmetry: **Wav2Vec 2.0's learned CNN naturally lands on a `25 ms` (`400`-sample) receptive field stepping every `20 ms` (`320` samples)**—nearly matching Chapter 2's classic speech window (`25 ms` width / `20 ms` encoder stride)! Fitting 50 unpadded frames requires `400 + 49 × 320 = 16,080` samples, so `16,000` samples yields `⌊(16,000 − 400)/320⌋ + 1 = 49` frames.

### 3.2 Gumbel-Softmax Codebooks & Concrete InfoNCE Worked Trace

How does Wav2Vec 2.0 create target codes on the *unmasked* CNN latents $z_t$ without pre-clustering?

1. **Product Quantization (`gumbel_vector_quantizer`):** Splits latent features into $G = 2$ parallel codebooks of $V = 320$ entries each ($320 \times 320 = 102{,}400$ distinct composite codes!). Differentiable **Gumbel-Softmax** chooses discrete indices cleanly via straight-through gradients.
2. **InfoNCE Contrastive Objective ([Oord et al., 2018](https://arxiv.org/abs/1807.03748)):** For each masked position $t$, the Transformer outputs context vector $c_t$. Wav2Vec 2.0 asks: *"Out of the **true quantized target $q_t$** plus **$K = 100$ random distractors $\tilde{q}$** drawn from other masked positions in the same utterance, assign highest cosine similarity to $q_t$!"*

   $$\mathcal{L}_{\text{contrastive}} = -\log \frac{\exp(\operatorname{sim}(c_t, q_t)/\kappa)}{\exp(\operatorname{sim}(c_t, q_t)/\kappa) + \sum_{\tilde{q}} \exp(\operatorname{sim}(c_t, \tilde{q})/\kappa)}$$

3. **Codebook Diversity Penalty:** Without a safeguard, the quantizer could lazily map every frame in every sentence to codebook entry #0—making positives and distractors indistinguishable (collapsing InfoNCE loss to random chance $\log(K + 1)$)! Adding negative normalized codebook entropy encourages uniform usage across entries (`diversity_loss`).

#### Worked Numerical Example — InfoNCE & Entropy Collapse (`kappa = 0.1`)

Let context vector $c_t = [1, 0]$, positive quantized target $q_t = [0.8, 0.6]$, and two distractors $\tilde{q}_1 = [0, 1]$, $\tilde{q}_2 = [-0.6, 0.8]$ (all already unit length):
- **Cosine similarities:** $\cos(c_t, q_t) = \mathbf{0.8}$, $\cos(c_t, \tilde{q}_1) = \mathbf{0.0}$, $\cos(c_t, \tilde{q}_2) = \mathbf{-0.6}$.
- **Temperature-scaled logits ($\div \kappa = 0.1$):** $[8.0,\; 0.0,\; -6.0]$.
- **Cross-entropy loss (`infonce_contrastive_loss`):**
  $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{e^{8.0}}{e^{8.0} + e^{0.0} + e^{-6.0}} = \ln\!\bigl(1 + e^{-8.0} + e^{-14.0}\bigr) = \mathbf{0.0003}$$
Now check what happens to the `3`-entry diversity loss $L_{\text{div}} = (\ln 3 - H(\bar{p})) / \ln 3$:
- **Healthy uniform codebook usage** $\bar{p} = [0.33, 0.34, 0.33]$: $H(\bar{p}) = 1.0985$, so $L_{\text{div}} = \mathbf{0.0001}$ (virtually zero penalty!).
- **Collapsed codebook** $\bar{p} = [0.98, 0.01, 0.01]$: $H(\bar{p}) = 0.1119$, so $L_{\text{div}} = (1.0986 - 0.1119) / 1.0986 = \mathbf{0.8981}$ (massive gradient signal forcing codebook revival!).

---

## 4. Layer-by-Layer Tensor Shape Contract (`TinySSLEncoder`)

Trace `wav` of shape `[B=2, 16000]` through [`TinySSLEncoder`](../../src/speech_ai/phase2_asr/ssl_features.py):

| Stage / Operation | Layer / Function | Input Shape | Output Shape | Key Notes |
|---|---|---|---|---|
| **Waveform Expansion** | `wav[:, None, :]` | `[2, 16000]` | `[2, 1, 16000]` | Adds singleton mono channel for `Conv1d` |
| **CNN Tokenizer** | `ConvFeatureEncoder` (7 layers) | `[2, 1, 16000]` | `[2, 49, 64]` | `320×` stride (`50 Hz`), transposed to `[B, T, D]` |
| **Time-Span Masking** | `compute_mask_indices` + `mask_emb` | `[2, 49, 64]` | `[2, 49, 64]` | Contiguous masked frames replaced by learned `mask_emb` |
| **Relative Pos Conv** | `pos_conv(k=15, pad=7, groups=4)` | `[2, 49, 64]` | `[2, 49, 64]` | Grouped `Conv1d` injects local relative position residuals |
| **Transformer Stack** | `2× Pre-LN TransformerEncoderLayer` | `[2, 49, 64]` | `[2, 49, 64]` | Optional `layer_states` returned (`return_all_layers=True`) |
| **Unit Projection** | `unit_head` (`Linear(64, 32)`) | `[2, 49, 64]` | `[2, 49, 32]` | Scores masked positions vs. HuBERT discrete unit IDs |

---

## 5. HuBERT & XLS-R: Simpler Targets and Probing Middle Layers

While Wav2Vec 2.0 pushed speech SSL forward, balancing InfoNCE temperature, Gumbel annealing schedules, and diversity weights proved temperamental. **HuBERT** (*Hidden-Unit BERT*, [Hsu et al., 2021](https://arxiv.org/abs/2106.07447)) replaced online quantization with **offline k-means clustering + plain masked cross-entropy**:
1. **Iteration 1 (Acoustic Bootstrapping):** Cluster Chapter 2 `39`-dim MFCCs with k-means (`K = 100`, [`fit_kmeans_units`](../../src/speech_ai/phase2_asr/ssl_features.py)) to generate discrete pseudo-phoneme targets.
2. **Masked-Only CE Loss ([`hubert_masked_ce_loss`](../../src/speech_ai/phase2_asr/ssl_features.py)):** Predict unit IDs **strictly over masked indices** (`logits[mask_indices]`), ignoring unmasked positions so the Transformer cannot shortcut via identity copying!
3. **Iteration 2 (Self-Bootstrapping):** Cluster *intermediate Transformer hidden states* from Iteration 1 (`K = 500`), refining cluster targets from raw acoustics into crystal-clear phoneme units!

Extending Wav2Vec 2.0 across **`128` languages (`436,000` hours)** created **XLS-R** ([Babu et al., 2021](https://arxiv.org/abs/2111.09296)), providing strong cross-lingual initialization for low-resource Hindi and Telugu CTC fine-tuning (actual downstream WER depends on pretraining language share, domain acoustic match, and LM rescoring).

<details class="quiz-answer">
<summary>Engineering Note — Why Intermediate SSL Transformer Layers Often Beat the Final Layer for ASR</summary>
<div class="quiz-answer-body">

<p>Never assume the final layer (<code>layer -1</code>) of Wav2Vec 2.0 or HuBERT is optimal for every downstream task! Empirically across SUPERB / cross-lingual probing studies:</p>
<ul>
<li><strong>Early Layers (CNN + Layers 1–4):</strong> Retain fine pitch harmonics, microphone channel timbre, and noise—often strongest for <em>Speaker Verification (Ch. 15–16)</em>.</li>
<li><strong>Middle Layers (e.g., Layers 6–18 of 24):</strong> Attenuate speaker/channel variance while peaking in <strong>phonetic linear separability</strong> across many ASR tasks (including multilingual benchmarks—best layer should always be validated or learned!).</li>
<li><strong>Final Layers (21–24):</strong> Re-specialize tightly onto predicting masked discrete pretraining cluster targets (HuBERT/Gumbel IDs), shedding some fine phonetic nuance.</li>
</ul>
<p>Accordingly, fine-tuning recipes often learn a soft weighted sum over all Transformer layer activations (<code>return_all_layers=True</code> in <code>TinySSLEncoder</code>).</p>

</div>
</details>

---

## 6. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase2_asr/ssl_features.py`](../../src/speech_ai/phase2_asr/ssl_features.py) (`ConvFeatureEncoder`, `compute_mask_indices`, `gumbel_vector_quantizer`, `infonce_contrastive_loss`, `fit_kmeans_units`, `hubert_masked_ce_loss`, `TinySSLEncoder`, plus guarded `load_hf_ssl_representations`):

```bash
uv run python labs/part_02/chapter_06_ssl.py --demo
```

---

## 7. Guided Exercises (Concept → Arithmetic → Code)

1. **Verifying Exact `50 Hz` Frame Stride:** Pass a `3.0`-second (`48,000`-sample) tensor through `ConvFeatureEncoder` and check whether formula recursion predicts `149` exact frames (`(48000 - 400)//320 + 1`? Check step-by-step!).
2. **Temperature Sensitivity in InfoNCE:** Recompute Section 3.2's numerical example with $\kappa = 0.5$ vs. $\kappa = 0.02$ in `infonce_contrastive_loss`. Explain why tiny $\kappa$ amplifies gradient sharp spikes on non-normalized vectors.
3. **Why Masked-Only CE Matters:** In `hubert_masked_ce_loss`, verify what happens if unmasked frames enter cross-entropy (loss collapses instantly while masked context accuracy stalls).

---

## 8. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does `ConvFeatureEncoder` downsample `16,000 Hz` waveforms by a total stride of `320` (`5×2×2×2×2×2×2`)?  
   **A:** `16000 / 320 = 50 Hz`, producing one compact latent frame every `20 ms`—slow enough to keep self-attention sequence lengths `T` tractable while providing sub-syllabic temporal granularity (note `20 ms` frame hop is a sampling stride, not a guarantee of `20 ms` phoneme-boundary accuracy!).
2. **Q:** Why would predicting masked raw audio patches with MSE loss produce blurry phonetic features compared to discrete units?  
   **A:** Raw pressure depends on unpredictable phase and micro-pitch jitter; MSE averages across equally valid realizations, whereas discrete quantized units abstract away phase/pitch details cleanly.
3. **Q:** Why must Wav2Vec 2.0 / HuBERT mask **contiguous ~10-frame (`200 ms`) spans** instead of scattered single `20 ms` frames?  
   **A:** Adjacent `20 ms` frames inside vowels look nearly identical, letting the model cheat via trivial neighbor interpolation without learning phonetic coarticulation.
4. **Q:** What catastrophic failure breaks Wav2Vec 2.0 training if you drop the codebook diversity penalty?  
   **A:** **Codebook collapse**: the Gumbel quantizer maps every frame in every sentence onto one shared entry, reducing InfoNCE contrastive classification to uniform chance $\log(K+1)$.
5. **Q:** Contrast how **Wav2Vec 2.0** vs. **HuBERT** creates targets on masked frames.  
   **A:** Wav2Vec 2.0 jointly learns an online Gumbel-Softmax product quantizer via InfoNCE contrastive loss against distractors; HuBERT runs offline k-means clustering (first on MFCCs, then on intermediate Transformer features) and trains via masked cross-entropy.
6. **Q:** Why can middle Transformer layers (`6–18`) outperform the final layer (`24`) when fine-tuning XLS-R on Telugu CTC ASR?  
   **A:** Top layers specialize tightly on reconstructing discrete masked pretraining cluster IDs, whereas middle layers preserve rich, speaker-invariant phonetic distinctions.
7. **Q:** Why did **XLS-R (`128` languages)** transfer dramatically better to Indian languages than English-only Wav2Vec 2.0?  
   **A:** Exposure to universal articulatory variations—retroflexes, aspiration, vowel-length contrasts across dozens of families—populates shared phonological subspaces ready for low-resource Indian CTC heads.
8. **Q:** Why does `hubert_masked_ce_loss` evaluate cross-entropy strictly on `mask_indices`?  
   **A:** Unmasked positions pass their real CNN features directly into the Transformer, so training loss on unmasked positions would memorize identity rather than temporal reasoning.
9. **Q (Numerical):** Compute the exact output length $L_{\text{out}}$ when passing a `32,000`-sample (`2.0 s`, `16 kHz`) tensor through `ConvFeatureEncoder` (`k=(10,3,3,3,3,2,2), s=(5,2,2,2,2,2,2)`).  
   **A:** Step-by-step $\lfloor (L - k)/s \rfloor + 1$: `32000 -> 6399 -> 3199 -> 1599 -> 799 -> 399 -> 199 ->` **`99` frames**! (Notice `L_out = (32000 - 400)//320 + 1 = 99`, since total receptive field is `400` and total stride is `320`!)
10. **Q (Numerical):** Suppose a `2`-entry codebook has average soft usage $\bar{p} = [0.90, 0.10]$. Compute normalized diversity loss $L_{\text{div}} = (\ln 2 - H(\bar{p})) / \ln 2$.  
    **A:** $H(\bar{p}) = -(0.90 \ln 0.90 + 0.10 \ln 0.10) = 0.0948 + 0.2303 = 0.3251$. Dividing gap from $\ln 2 \approx 0.6931$: $L_{\text{div}} = (0.6931 - 0.3251)/0.6931 \approx \mathbf{0.5310}$.

---

## 9. Verified Primary Sources

- [Representation Learning with Contrastive Predictive Coding (Oord et al., 2018)](https://arxiv.org/abs/1807.03748) — InfoNCE contrastive loss underlying speech SSL (`oord-cpc-2018`)
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations (Baevski et al., 2020)](https://arxiv.org/abs/2006.11477) — Conv stem, span masking, Gumbel quantizer, & InfoNCE (`wav2vec2-2020`)
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units (Hsu et al., 2021)](https://arxiv.org/abs/2106.07447) — Offline k-means units & masked BERT loss (`hubert-2021`)
- [XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale (Babu et al., 2021)](https://arxiv.org/abs/2111.09296) — Cross-lingual speech SSL across 128 languages (`xlsr-2021`)
