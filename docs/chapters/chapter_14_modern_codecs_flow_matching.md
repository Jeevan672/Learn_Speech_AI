# Chapter 14 — Modern Generative TTS: Neural Audio Codecs, VALL-E & Flow Matching

> **Chapter Goal:** Explore the two modern revolutions driving zero-shot voice AI—**Discrete Neural Codec Language Models** (**SoundStream / EnCodec RVQ** $\to$ **VALL-E**) and **Optimal-Transport Conditional Flow Matching** (**Matcha-TTS / F5-TTS / IndicF5**)—implementing RVQ bitrates, straight-through gradients, AR+NAR codec prediction, and fast ODE velocity integration from scratch (`labs/part_03/chapter_14_modern_tts.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/modern_tts.py`](../../src/speech_ai/phase3_tts/modern_tts.py)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 14, you will understand—conceptually and in PyTorch code—why TTS converged onto LLM-style tokens and Continuous Flow ODEs:

1. Why single-codebook Vector Quantization fails audio fidelity, and how **Residual Vector Quantization (RVQ)** inside **SoundStream** ([Zeghidour et al., 2021](https://arxiv.org/abs/2107.03312)) and **EnCodec** ([Défossez et al., 2022](https://arxiv.org/abs/2210.13438)) compresses speech hierarchically via $R = f_{\text{frame}} N_q \log_2 V$ bps.
2. How the **Straight-Through Estimator (STE)** passes clean gradients past non-differentiable `argmin` codebook lookups.
3. How **VALL-E** ([Wang et al., 2023](https://arxiv.org/abs/2301.02111)) splits RVQ synthesis into **Autoregressive (AR) Stage-0 prosody** + **Non-Autoregressive (NAR) acoustic detail**.
4. Why **Conditional Flow Matching** ([Lipman et al., 2022](https://arxiv.org/abs/2210.02747)) straightens probability paths so **Matcha-TTS** ([Mehta et al., 2023](https://arxiv.org/abs/2309.03199)) and **F5-TTS / IndicF5** ([Chen et al., 2024](https://arxiv.org/abs/2410.06885); [AI4Bharat IndicF5](https://github.com/AI4Bharat/IndicF5)) synthesize speech in **`4–16` ODE evaluations**—with final naturalness depending jointly on architecture, solver choice, training data, and step count!

> **In Plain English (No Math Needed):**
> Modern voice generators don't have to predict smooth waveforms directly — they borrow **two big ideas** from text LLMs and image generators:
> - **Audio Codecs (RVQ) + VALL-E:** Compress sound into stacked stacks of discrete "audio words" — layer 1 captures the rough shape, and each extra layer fills in finer texture and crispness (like sketching outlines first, then shading).
> - **Flow Matching (OT-CFM):** Start from pure static noise and smoothly steer it along a **straight path** into clear speech in just a handful of steps — think of walking straight across a field instead of zigzagging through a maze!

---

## 1. Discrete Audio Tokenization: Why Residual Vector Quantization (RVQ)?

Suppose you want GPT/Llama-style Transformers to generate speech just like text tokens. Raw `24 kHz` waveforms hold `24,000` continuous samples/sec—far too long and continuous for cross-entropy language modeling!

If you quantize latent encoder vectors using a **single flat codebook** of size `V = 1024`, it only provides `10 bits/frame` (`750 bps` at `75 Hz`)—sounding muffled and robotic! Scaling a single flat codebook to `24 kbps` would require an impossible **$2^{320}$ codebook entries**!

**SoundStream** and **EnCodec** solve quantization exponentially via **cascaded Residual Vector Quantization (`ResidualVectorQuantizer` in [`modern_tts.py`](../../src/speech_ai/phase3_tts/modern_tts.py))**:
1. Codebook #1 quantizes coarse semantics, phoneme identity, and speaker timbre ($e^{(0)}$).
2. Subtract that coarse approximation: compute leftover **residual** $r^{(1)} = z - e^{(0)}$.
3. Codebook #2 quantizes $r^{(1)}$ (`coarse pitch/harmonics`), leaving smaller residual $r^{(2)}$, continuing across $N_q = 4..8$ compact codebooks (`1024` entries each)!

Exact audio bitrate scales multiplicatively with zero exponential table blowup:

$$R = f_{\text{frame}} \cdot N_q \cdot \log_2(V)\;\text{bps}$$

Check our math in [`ResidualVectorQuantizer.bitrate_bps`](../../src/speech_ai/phase3_tts/modern_tts.py): `75 Hz × 4 quantizers × 5 bits (V=32) = 1,500 bps` (and full `24 kHz` EnCodec with `75 Hz × 8 × 10 bits = 6,000 bps`!).

### 1.1 Backpropagating Across Discrete Lookups (Straight-Through Estimator)
Codebook selection uses `argmin`—whose gradient is zero almost everywhere! Two simple lines train the encoder and codebooks cleanly anyway:
- **Forward:** Use exact discrete codebook sum $z_q = z + (q_{\text{sum}} - z).\operatorname{detach}()$, passing true discrete values forward while making the backward Jacobian identity ($\frac{\partial z_q}{\partial z} = I$)!
- **Commitment Loss:** Add $\beta \| r^{(q)} - \operatorname{sg}(e^{(q)}) \|_2^2$ so encoder latents stay tightly anchored near chosen codebook centroids rather than drifting arbitrarily!

### 1.2 Worked Numerical Trace: 3-Stage RVQ Vector Subtraction
Quantize 2D latent vector $z = [1.4, -0.8]$ across three compact codebooks:  
$\text{CB}_1 = [[1.0, -1.0],\,[0.0, 0.0],\,[-1.0, 1.0]]$,  
$\text{CB}_2 = [[0.3, 0.2],\,[0.5, 0.0],\,[-0.3, -0.2]]$,  
$\text{CB}_3 = [[0.1, 0.0],\,[0.0, 0.1],\,[-0.1, 0.0]]$:

| Stage $q$ | Input Residual $r^{(q-1)}$ | Squared Distances $\lVert r - c_k \rVert_2^2$ | Nearest Entry $e^{(q)}$ | Leftover Residual $r^{(q)} = r^{(q-1)} - e^{(q)}$ |
|---|---|---|---|---|
| **Stage 1** | `[1.4, -0.8]` | `[0.20, 2.60, 9.00]` | `idx 0: [1.0, -1.0]` | `[0.4, 0.2]` (`commitment 0.25 × 0.20 = 0.05`) |
| **Stage 2** | `[0.4, 0.2]` | `[0.01, 0.05, 0.65]` | `idx 0: [0.3, 0.2]` | `[0.1, 0.0]` |
| **Stage 3** | `[0.1, 0.0]` | `[0.00, 0.02, 0.04]` | `idx 0: [0.1, 0.0]` | `[0.0, 0.0]` ($\hat{z}_q = e^{(1)} + e^{(2)} + e^{(3)} = [1.4, -0.8]$!) |

At full `24 kHz` EnCodec scale ($f_{\text{frame}} = 75\text{ Hz}$, $N_q = 8$, $V = 1024 \implies \log_2 V = 10$), bitrate is cleanly $75 \times 8 \times 10 = \mathbf{6{,}000\text{ bps}}$ (`6.0 kbps`).

---

## 2. Two Modern Synthesis Paradigms: Codec LMs vs. Flow Matching

### 2.1 VALL-E: Autoregressive Stage-0 + Non-Autoregressive Residual Refinement
Inspect [`CodecLanguageModel`](../../src/speech_ai/phase3_tts/modern_tts.py): running an autoregressive GPT decoder across `8 × T` RVQ tokens sequentially would crawl! **VALL-E** ([Wang et al., 2023](https://arxiv.org/abs/2301.02111)) exploits RVQ's coarse-to-fine hierarchy brilliantly:
- **Stage 1 (Autoregressive AR Decoder):** Generates **only Codebook `q = 0`**, conditioned on `[text_tokens; 3-second_voice_prompt_codes]`. Because `q = 0` determines variable speech duration, breath pauses, intonation, and speaking rhythm, AR modeling shines!
- **Stage 2 (Parallel NAR Decoder):** Given full text + generated `q = 0..k-1` tokens, predicts **all `T` frames of Stage `k = 1..7` in parallel**, rapidly filling crisp vocal timbre and air shimmer!

### 2.2 Conditional Flow Matching: Straight Paths Beat Curved Diffusion
Meanwhile, **Diffusion TTS** models suffered `50–1,000` slow iterative denoising steps walking noisy curved trajectories! In 2022, [Lipman et al. (2022)](https://arxiv.org/abs/2210.02747) introduced **Optimal-Transport Conditional Flow Matching (OT-CFM)**, powering **Matcha-TTS** ([Mehta et al., 2023](https://arxiv.org/abs/2309.03199)) and **F5-TTS** ([Chen et al., 2024](https://arxiv.org/abs/2410.06885); adapted to Indian languages in **AI4Bharat IndicF5**):

Draw a **dead-straight interpolation line** between Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ ($t = 0$) and real Mel frame $x_1$ ($t = 1$):

$$x_t = \bigl(1 - (1 - \sigma_{\min}) t\bigr) x_0 + t\, x_1, \qquad u_t = \frac{dx_t}{dt} = x_1 - (1 - \sigma_{\min}) x_0$$

Notice why `ConditionalFlowMatcher` in [`modern_tts.py`](../../src/speech_ai/phase3_tts/modern_tts.py) trains cleanly and samples blazingly fast:
- **Training (`compute_loss`):** Simply sample random $t \sim \text{Uniform}(0, 1)$, blend `x_t`, and train a neural vector field $v_\theta(x_t, t \mid \text{text/prompt})$ via **pure MSE** toward constant velocity $u_t$! No SDE variance schedules needed!
- **Inference (`sample_ode`):** Because learned Optimal-Transport flows trace near-straight lines in Mel space, Midpoint/Euler ODE integration reaches clean, high-fidelity spectrograms in just **`4–16` steps** (`10×` faster than 100-step DDPM!).

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch14-gen-title fig-ch14-gen-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch14-gen-title">Modern Generative TTS: Discrete RVQ Codec LMs vs. Straight Optimal-Transport Flow Matching</title>
  <desc id="fig-ch14-gen-desc">Top path illustrates EnCodec RVQ discrete tokenization feeding AR Stage-0 plus parallel NAR refinement (VALL-E). Bottom path illustrates Optimal-Transport Conditional Flow Matching transforming Gaussian noise linearly along constant velocity paths in 4 to 16 ODE steps (Matcha-TTS and F5-TTS).</desc>
  <defs>
    <marker id="md-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="md-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#md-arr)" x1="252" y1="54" x2="298" y2="54"/>
  <line class="ef-edge" marker-end="url(#md-arr)" x1="538" y1="54" x2="584" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#md-arr-acc)" x1="252" y1="144" x2="298" y2="144"/>
  <line class="ef-edge-accent" marker-end="url(#md-arr-acc)" x1="538" y1="144" x2="584" y2="144"/>
  <rect class="ef-card" x="16" y="18" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow" x="134" y="38" text-anchor="middle">CODEC LM · STAGE 1</text>
  <text class="ef-title" x="134" y="58" text-anchor="middle">EnCodec / SoundStream RVQ</text>
  <text class="ef-mono" x="134" y="76" text-anchor="middle">Discrete codes (B, N_q, T)</text>
  <rect class="ef-card" x="302" y="18" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow" x="420" y="38" text-anchor="middle">VALL-E PARADIGM</text>
  <text class="ef-title" x="420" y="58" text-anchor="middle">AR q=0 + NAR q=1..N_q</text>
  <text class="ef-mono" x="420" y="76" text-anchor="middle">Prompt + target concatenation</text>
  <rect class="ef-card-link" x="588" y="18" width="216" height="72" rx="8"/>
  <text class="ef-title" x="696" y="52" text-anchor="middle">Sum Codebooks &amp; Decode</text>
  <text class="ef-mono" x="696" y="70" text-anchor="middle">Discrete acoustic fidelity</text>
  <rect class="ef-card-accent" x="16" y="108" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="134" y="128" text-anchor="middle">FLOW MATCHING · OT-CFM</text>
  <text class="ef-title" x="134" y="148" text-anchor="middle">Gaussian Prior x0 ~ N(0,I)</text>
  <text class="ef-mono" x="134" y="166" text-anchor="middle">Linear target u = x1 - x0</text>
  <rect class="ef-card-accent" x="302" y="108" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="420" y="128" text-anchor="middle">MATCHA / F5-TTS / INDICF5</text>
  <text class="ef-title" x="420" y="148" text-anchor="middle">Vector Field v_θ(x_t, t | c)</text>
  <text class="ef-mono" x="420" y="166" text-anchor="middle">Direct ODE Euler/Midpoint</text>
  <rect class="ef-card-link" x="588" y="108" width="216" height="72" rx="8"/>
  <text class="ef-title" x="696" y="142" text-anchor="middle">Crisp Mel in 4–16 Steps</text>
  <text class="ef-mono" x="696" y="160" text-anchor="middle">Straight paths -> Fast ODE!</text>
</svg>
<figcaption><strong>Figure 14.1 — Two Converging Modern Synthesis Paradigms:</strong> Autoregressive neural codec language models capture nuanced long-range phrasing in discrete RVQ space, while Optimal-Transport Flow Matching traces straight ODE paths straight into Mel/waveform decoding in under a dozen forward evaluations.</figcaption>
</figure>

### 2.3 Worked Numerical Trace: 2-Step Euler vs. Midpoint ODE Integration
Test both solvers on ODE $\frac{dx}{dt} = 2t$ from initial condition $x(0) = 0$ over $[0, 1]$ using only **`N = 2` steps** ($\Delta t = 0.5$, true analytic answer $x(1) = \mathbf{1.0}$):

- **1st-Order Euler ($x_{t+\Delta t} = x_t + \Delta t \cdot v(t)$):**
  - Step 0 ($t = 0.0 \to 0.5$): $x_{0.5} = 0.0 + 0.5 \cdot (2 \cdot 0.0) = \mathbf{0.0}$
  - Step 1 ($t = 0.5 \to 1.0$): $x_{1.0} = 0.0 + 0.5 \cdot (2 \cdot 0.5) = \mathbf{0.50}$ (**50% discretization error!**)
- **2nd-Order Midpoint (`sample_ode` default: $x_{t+\Delta t} = x_t + \Delta t \cdot v(x_t + \frac{\Delta t}{2} k_1,\, t + \frac{\Delta t}{2})$):**
  - Step 0 ($t_{\text{mid}} = 0.25$): $x_{0.5} = 0.0 + 0.5 \cdot (2 \cdot 0.25) = \mathbf{0.25}$
  - Step 1 ($t_{\text{mid}} = 0.75$): $x_{1.0} = 0.25 + 0.5 \cdot (2 \cdot 0.75) = 0.25 + 0.75 = \mathbf{1.00}$ (**Exact in 2 steps!**)

<details class="quiz-answer">
<summary>Derivation — Why OT-CFM Regression Is Identical in Expectation to Marginal Flow Matching</summary>
<div class="quiz-answer-body">
<p>Computing the true marginal vector field \(u(x, t)\) directly requires integrating over the entire data distribution \(p_1(x_1)\) (intractable). Lipman et al. (2022) prove that regressing \(v_\theta(x_t, t)\) against the <em>per-sample conditional velocity</em> \(u_t(x \mid x_1) = x_1 - (1 - \sigma_{\min}) x_0\) yields the <strong>exact same parameter gradient</strong> \(\nabla_\theta \mathcal{L}_{\text{CFM}} = \nabla_\theta \mathcal{L}_{\text{FM}}\) while keeping straight constant-velocity lines solvable in 4–16 ODE evaluations.</p>
</div>
</details>

### 2.4 Layer-by-Layer Tensor Shape Contract (`src/speech_ai/phase3_tts/modern_tts.py`)
Running `TinyNeuralCodec(n_quantizers=4, codebook_size=64, dim=32, stride=80)`, `CodecLanguageModel(text_vocab=32, code_vocab=64, n_quantizers=4, d_model=64)`, and `ConditionalFlowMatcher(mel_dim=80, cond_dim=64)`:

| Module & Call | Input Tensors & Shapes | Output Tensors & Exact Shapes | Critical Contract Detail |
|---|---|---|---|
| **`TinyNeuralCodec.forward`** | `wav [2, 1, 800]` | `wav_hat [2, 1, 800]`, `codes [2, 4, 10]`, `commit_loss ()` | `stride = 80` downsamples `800 -> 10` frames across `N_q = 4` discrete codebooks |
| **`CodecLanguageModel.forward_ar`** | `text_ids [2, 6]`, `prev_q0_codes [2, 10]` | `logits_q0 [2, 10, 64]` | Autoregressive cross-entropy over Codebook `0` entries (`V = 64`) |
| **`CodecLanguageModel.forward_nar_stage`** | `text_ids [2, 6]`, `coarse_codes [2, 2, 10]`, `target_stage = 2` | `logits_qk [2, 10, 64]` | Sums stages `0..k-1` and predicts all `T = 10` frames of stage `k` in parallel |
| **`ConditionalFlowMatcher.sample_ode`** | `cond [2, 64, 12]`, `n_steps = 4` | `mel_hat [2, 80, 12]` | Midpoint ODE integrates noise `x_0 [2, 80, 12]` into generated spectrogram |

---

## 3. Common Modern Generative Failure Modes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **RVQ Codebook Collapse** | Audio degrades to muffled `q=0` buzz | Dead centroid vectors never match any residual; apply EMA codebook updates + random reset for idle codes (`usage < 1%`) |
| **AR Codec hallucination / silence stalls** | Endless breath noise at end of VALL-E prompt | Tokenized speech lacks deterministic end timing; pair Classifier-Free Guidance, repetition penalties, or flow-matching infilling (`F5-TTS`) |
| **Euler ODE jitter in 2–4 steps** | Grainy high-frequency texture on few-step CFM | Use 2nd-order **Midpoint ODE** (`k1`, `k2` in `sample_ode`) or Sway time scheduling (`F5-TTS`) concentrating steps near `t -> 0` and `t -> 1` |
| **Too few quantizers in codec (`N_q = 1`)** | Flat metallic voice fidelity | Bitrate falls below `~1–2 kbps`; stack `4–8` RVQ stages with structured quantizer dropout |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/modern_tts.py`](../../src/speech_ai/phase3_tts/modern_tts.py) (`ResidualVectorQuantizer`, `TinyNeuralCodec`, `CodecLanguageModel`, `ConditionalFlowMatcher`) and run the codec + flow matching benchmark lab:

```bash
uv run python labs/part_03/chapter_14_modern_tts.py --demo
```

---

## 5. Guided Exercises (Codebooks → Vector Fields → ODE)

1. **RVQ Bitrate vs. Reconstruction Sweep:** Run `TinyNeuralCodec` adjusting `n_quantizers` in `[1, 2, 4, 8]` on a synthetic formant utterance. Log theoretical `bitrate_bps` and verify residual norm shrinks stage by stage.
2. **Trace VALL-E AR vs. NAR Forward Passes:** Run `CodecLanguageModel.forward_ar` vs `forward_nar_stage` and count sequential dependencies. Explain why NAR uses a fixed `N_q - 1` sequential stage count (independent of sequence length `T`), even though per-stage attention compute still grows with `T`!
3. **CFM Step Count & Midpoint Stability:** Train `ConditionalFlowMatcher.compute_loss` for `150` mini-steps fitting a structured synthetic Mel target `(1, 16, 12)` and sample with `n_steps = 2, 4, 8, 16`. Observe convergence toward target Mel as ODE steps refine.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can't a single flat `1024`-entry Vector Quantizer capture studio-quality `24 kHz` speech?  
   **A:** At `75 Hz`, one `1024`-entry codebook carries only `10 bits/frame` (`750 bps`), far too coarse to store delicate pitch harmonics and consonants cleanly, whereas matching `6–12 kbps` in one codebook would require astronomically large lookup tables.
2. **Q:** How does Residual Vector Quantization (`RVQ`) scale capacity linearly in computation?  
   **A:** Each stage quantizes only the leftover quantization error (`residual = r - e`) from prior stages; summing `N_q = 8` small `1024`-entry lookups yields $2^{80}$ distinct combinations cleanly.
3. **Q:** How do gradients update the convolutional codec encoder despite discrete non-differentiable `argmin` selection?  
   **A:** Using the Straight-Through Estimator (`z_q = z + (q - z).detach()`), forward computation sees exact quantized embeddings while backward pass passes gradients transparently through `z`.
4. **Q:** Why does **VALL-E** use an **autoregressive** Transformer strictly for RVQ Codebook 0 and **non-autoregressive** refinement for Codebooks `1..7`?  
   **A:** Codebook 0 encodes word duration, timing, and semantic structure requiring causal generation; remaining stages fill aligned acoustic fidelity cleanly in parallel once frame boundaries are fixed.
5. **Q:** Calculate the exact discrete bitrate of a codec operating at `50 Hz` frame rate, `N_q = 6` codebooks, and `V = 2048` entries (`log2(2048) = 11`).  
   **A:** $50 \times 6 \times 11 = 3{,}300\text{ bps}$ (`3.3 kbps`).
6. **Q:** Why does **Optimal-Transport Flow Matching** need far fewer sampling steps (`4–16`) than classical DDPM diffusion (`50–1000`)?  
   **A:** Standard diffusion follows curved stochastic variance paths, whereas OT-CFM regresses a constant straight-line velocity vector pointing linearly from noise $x_0$ directly toward data $x_1$.
7. **Q:** How does **F5-TTS / IndicF5** eliminate FastSpeech-style explicit phoneme duration aligners cleanly?  
   **A:** By padding shorter text sequences with filler tokens to match audio prompt/target frame lengths and conditioning a Diffusion Transformer directly inside a text-guided CFM infilling objective.
8. **Q:** Why does second-order Midpoint ODE integration (`k1` at $t$, `k2` at $t + \Delta t/2$) outperform naive Euler stepping at `n_steps = 4`?  
   **A:** Evaluating slope at the midpoint captures mild curvature across wide step sizes $\Delta t = 0.25$ cleanly with much smaller discretization error.
9. **Q:** *(Calculation — 3-Stage RVQ Trace)* Suppose encoder latent $z = [1.4, -0.8]$ picks Stage-1 centroid $e^{(1)} = [1.0, -1.0]$ and Stage-2 centroid $e^{(2)} = [0.3, 0.2]$. Compute Stage-1 commitment penalty with $\beta = 0.25$ (`beta * ||z - e^(1)||_2^2`) AND leftover Stage-2 residual $r^{(2)}$ passed into Stage 3.  
   **A:** Squared distance is $(1.4 - 1.0)^2 + (-0.8 - (-1.0))^2 = 0.16 + 0.04 = 0.20$, giving commitment loss $0.25 \times 0.20 = \mathbf{0.05}$. After subtracting $e^{(1)}$ ($r^{(1)} = [0.4, 0.2]$) and $e^{(2)}$, leftover $r^{(2)} = [0.4 - 0.3,\, 0.2 - 0.2] = \mathbf{[0.1, 0.0]}$.
10. **Q:** *(Calculation — 2-Step ODE Accuracy)* For $\frac{dx}{dt} = 2t$ from $x(0) = 0$ over $[0, 1]$ with step size $\Delta t = 0.5$, compute $x(1)$ via 1st-order **Euler** versus 2nd-order **Midpoint** integration and state Euler's percent error.  
    **A:** Euler yields $x_{0.5} = 0$, $x_{1.0} = 0 + 0.5(1.0) = \mathbf{0.50}$ (`50%` error vs exact `1.0`). Midpoint evaluates at $t = 0.25$ and $t = 0.75$: $x_{0.5} = 0.5(0.5) = 0.25$, $x_{1.0} = 0.25 + 0.5(1.5) = \mathbf{1.00}$ (`0%` error!).

---

## 7. Verified Primary Sources

- [SoundStream: An End-to-End Neural Audio Codec (Zeghidour et al., 2021)](https://arxiv.org/abs/2107.03312) — Convolutional SEANet codec & RVQ (`soundstream-2021`)
- [High Fidelity Neural Audio Compression (Défossez et al., 2022 — EnCodec)](https://arxiv.org/abs/2210.13438) — Multi-scale STFT discriminator & RVQ (`encodec-2022`)
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (Wang et al., 2023 — VALL-E)](https://arxiv.org/abs/2301.02111) — Hierarchical AR+NAR codec modeling (`valle-2023`)
- [Flow Matching for Generative Modeling (Lipman et al., 2022)](https://arxiv.org/abs/2210.02747) — Simulation-free OT-CFM derivation (`flowmatching-2022`)
- [Matcha-TTS (Mehta et al., 2023)](https://arxiv.org/abs/2309.03199) & [F5-TTS (Chen et al., 2024)](https://arxiv.org/abs/2410.06885) & [AI4Bharat IndicF5](https://github.com/AI4Bharat/IndicF5) — Flow-matching TTS across English, Hindi & Telugu (`matcha-tts-2023`, `f5tts-2024`, `ai4bharat-indicf5`)
