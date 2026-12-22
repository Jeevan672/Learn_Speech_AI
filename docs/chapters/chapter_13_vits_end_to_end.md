# Chapter 13 — VITS, Glow-TTS, Normalizing Flows & Monotonic Alignment Search (MAS)

> **Chapter Goal:** Break down the two-stage Mel bottleneck completely—learning how **Glow-TTS** and **VITS** unify acoustic modeling and waveform synthesis end-to-end inside a **Conditional VAE** bridged by **Invertible Affine Flows** and **Monotonic Alignment Search (MAS)** dynamic programming (`labs/part_03/chapter_13_vits.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/vits_pipeline.py`](../../src/speech_ai/phase3_tts/vits_pipeline.py)  
> **Architecture Diagram:** [`diagrams/07-vits.html`](../../diagrams/07-vits.html)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 13, you will understand—both geometrically and in working PyTorch/NumPy DP code:

1. Why two-stage TTS (*Text $\to$ Mel* + *Mel $\to$ Wave*) leaks information and suffers train-test mismatch ("over-smoothed acoustic Mel frames").
2. How a **Conditional Variational Autoencoder (CVAE)** passes high-resolution continuous latent vectors directly into a **HiFi-GAN** waveform generator ([Kim et al., 2021](https://arxiv.org/abs/2106.06103)).
3. How **Invertible Normalizing Flows** (`AffineCouplingFlow`) warp simple factorized Gaussian phoneme priors into complex, expressive multi-modal acoustic distributions with exact log-determinant accounting.
4. How **Monotonic Alignment Search (MAS)** ([Kim et al., 2020](https://arxiv.org/abs/2005.11129)) discovers optimal phoneme-to-frame durations dynamically without any external forced aligner (`MFA`).

> **In Plain English (No Math Needed):**
> Traditional TTS builds speech in two separate stages (*text → spectrogram → sound*), like baking a cake mix in two kitchens — mistakes from kitchen 1 leak into kitchen 2. **VITS** fuses both into **one single end-to-end model** (`text → waveform`).
> - **Three clever pieces:** An internal aligner (**MAS**) automatically finds how long each sound lasts during training; a reversible translator (**Normalizing Flow**) lets the model add natural speaking variation without losing meaning; and a built-in vocoder renders crisp audio directly.
> - **Read your way:** Play with the clickable `4×6` alignment grid below to watch the best path snap together automatically — you can skip the Jacobian equations unless you want the proof!

---

## 1. Eliminating the Two-Stage Mel Bottleneck

Look back at Chapters 11 and 12: first FastSpeech 2 predicts an `80`-bin compressed Mel spectrogram (using L1/MSE loss, which subtly washes out fine phase and harmonic texture), then a separately trained HiFi-GAN vocoder struggles to recover crisp audio from those smoothed predictions!

**VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*, [Kim et al., 2021](https://arxiv.org/abs/2106.06103); [diagrams/07-vits.html](../../diagrams/07-vits.html)) fuses both stages into **one neural pipeline**:
- During **training**, a non-causal **Posterior Encoder** reads high-resolution linear spectrograms $Y$ and samples a rich latent sequence $z \sim q_\phi(z \mid Y)$ straight into an internal **HiFi-GAN waveform generator** (`G(z)`)! Because gradients flow all the way from multi-period waveform critics (`MPD`) and Mel loss right through $z$, the latent space learns exactly what fine phase/harmonic cues the vocoder needs—zero Mel compression loss!
- Yet at **test time**, we obviously do **not** have reference audio $Y$! We only have **text** $c$! VITS resolves that gap by training a **Text Prior** $p_\theta(z \mid c)$ + **Invertible Normalizing Flow** $f_\theta$ + **MAS alignment** to match the audio posterior distribution cleanly!

---

## 2. How Invertible Flows Bridge Simple Text Priors to Rich Speech

Why not just train a vanilla VAE comparing $q(z \mid y)$ directly against a factorized Gaussian text prior $\mathcal{N}(\mu_c, \sigma_c^2)$?
Because a diagonal Gaussian centered per phoneme (`"ah"`) cannot express rich correlations across frequency bins and adjacent syllables! Either the posterior ignores the rigid text prior (*poor pronunciation!*), or the decoder turns stiff and robotic (*destroyed expressiveness!*).

Instead, **VITS** places a bijective **Normalizing Flow $f_\theta$** (`AffineCouplingFlow` in [`vits_pipeline.py`](../../src/speech_ai/phase3_tts/vits_pipeline.py)) right between the audio latent $z$ and the text prior space $z_p = f_\theta(z)$:
- **Training direction (`z -> z_p`):** Split channels `z = [z_0, z_1]` in half, hold `z_0` fixed, compute scale `s(z_0)` and shift `t(z_0)` via Conv1d, and transform $z_{p,1} = z_1 \odot \exp(s(z_0)) + t(z_0)$. Because `z_0` did not change, **`inverse(forward(x))` recovers `x` bit-for-bit (`atol < 1e-5`)** via $z_1 = (z_{p,1} - t(z_0)) \odot \exp(-s(z_0))$!
- **Inference direction (`z_p -> z`):** Sample diverse natural speech latents from simple Gaussians around text prior `z_p ~ N(mu_p, sigma_p^2)` and push them backward through **$f_\theta^{-1}(z_p)$** directly into the HiFi-GAN decoder!

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch13-flow-title fig-ch13-flow-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch13-flow-title">Bidirectional Invertible Coupling Flow &amp; MAS Alignment</title>
  <desc id="fig-ch13-flow-desc">Training transforms audio posterior latent z forward through AffineCouplingFlow to z_p matching text prior mu_p under Monotonic Alignment Search DP. Inference reverses the arrow, sampling z_p from text prior and running f inverse into waveform generation.</desc>
  <defs>
    <marker id="vt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="vt-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge-accent" marker-end="url(#vt-arr-acc)" x1="196" y1="68" x2="306" y2="68"/>
  <line class="ef-edge-accent" marker-end="url(#vt-arr-acc)" x1="510" y1="68" x2="616" y2="68"/>
  <line class="ef-edge" marker-end="url(#vt-arr)" x1="616" y1="138" x2="510" y2="138"/>
  <line class="ef-edge" marker-end="url(#vt-arr)" x1="306" y1="138" x2="196" y2="138"/>
  <rect class="ef-card" x="16" y="34" width="180" height="132" rx="8"/>
  <text class="ef-eyebrow" x="106" y="58" text-anchor="middle">COMPLEX WAVE LATENT</text>
  <text class="ef-title" x="106" y="84" text-anchor="middle">z ~ q(z | Audio)</text>
  <text class="ef-body" x="106" y="108" text-anchor="middle">Feeds HiFi-GAN</text>
  <text class="ef-mono" x="106" y="132" text-anchor="middle">Train: z ──▶ f(z)</text>
  <text class="ef-mono" x="106" y="150" text-anchor="middle">Infer: z = f⁻¹(z_p)</text>
  <rect class="ef-card-accent" x="310" y="34" width="196" height="132" rx="8"/>
  <text class="ef-eyebrow-accent" x="408" y="58" text-anchor="middle">EXACT JACOBIAN BIJECTION</text>
  <text class="ef-title" x="408" y="84" text-anchor="middle">Affine Coupling Flow</text>
  <text class="ef-body" x="408" y="108" text-anchor="middle">Channel split [x0, x1]</text>
  <text class="ef-mono" x="408" y="132" text-anchor="middle">det J = exp(sum s(x0))</text>
  <text class="ef-mono" x="408" y="150" text-anchor="middle">atol &lt; 1e-5 inverse</text>
  <rect class="ef-card-link" x="620" y="34" width="184" height="132" rx="8"/>
  <text class="ef-eyebrow-link" x="712" y="58" text-anchor="middle">SIMPLE TEXT SPACE</text>
  <text class="ef-title" x="712" y="84" text-anchor="middle">z_p ~ N(μ_p, σ_p²)</text>
  <text class="ef-body" x="712" y="108" text-anchor="middle">Aligned cleanly via</text>
  <text class="ef-mono" x="712" y="132" text-anchor="middle">MAS Dynamic Prog</text>
  <text class="ef-mono" x="712" y="150" text-anchor="middle">A* in {0, 1}^{N × T}</text>
</svg>
<figcaption><strong>Figure 13.1 — Invertible Normalizing Flow + MAS Alignment:</strong> Training pushes complex audio posteriors into simple Gaussian text coordinates (<code>top</code>) for KL matching; synthesis samples directly from text coordinates and inverts the flow (<code>bottom</code>) into natural speech.</figcaption>
</figure>

---

## 3. Monotonic Alignment Search (MAS): Alignment via Dynamic Programming

Notice in Figure 13.1: `z_p` has audio frame length `T = 150`, whereas `mu_p` only has phoneme length `N = 14`! How does **Glow-TTS** ([Kim et al., 2020](https://arxiv.org/abs/2005.11129)) and **VITS** know which phoneme `i` generated frame `j` without running an external forced aligner?

Build the `(N × T)` log-likelihood table $L_{i,j} = \log \mathcal{N}\!\bigl(z_{p,j};\, \mu_i, \sigma_i^2\bigr)$ (`gaussian_alignment_log_probs` in [`vits_pipeline.py`](../../src/speech_ai/phase3_tts/vits_pipeline.py)), then ask: *what monotonic hard alignment matrix $A \in \{0, 1\}^{N \times T}$ starts at `(0, 0)`, finishes at `(N-1, T-1)`, never steps backward, and maximizes total log-likelihood $\sum_{i,j} A_{i,j} L_{i,j}$?*

Run exact dynamic programming inside [`monotonic_alignment_search`](../../src/speech_ai/phase3_tts/vits_pipeline.py) under `@torch.no_grad()`:

<details class="quiz-answer">
<summary>Optional Mathematical Detail — Exact MAS Dynamic Programming &amp; Change-of-Variables KL</summary>
<div class="quiz-answer-body">
<p><strong>1. Monotonic Alignment Search (MAS):</strong> Initialize column boundary $Q_{0,j} = \sum_{k=0}^{j} L_{0,k}$ (with $Q_{i,j} = -\infty$ for $j < i$) and fill $i \ge 1, j \ge i$ strictly left-to-right:</p>
$$Q_{i, j} = \max\bigl(Q_{i,\, j-1},\; Q_{i-1,\, j-1}\bigr) + L_{i, j}$$
<p>Backtracking from $(N-1, T-1)$ emits exact binary indicator matrix $A^* \in \{0, 1\}^{N \times T}$ with row sums $d_i = \sum_j A^*_{i,j} \ge 1$ serving directly as training duration targets for the Stochastic Duration Predictor!</p>
<p><strong>2. Change-of-Variables Flow KL:</strong> Transforming $z \sim \mathcal{N}(\mu_q, \sigma_q^2)$ via $z_p = f(z)$ scales density by the Jacobian determinant $|\det (\partial f / \partial z)| = \prod_{c,t} \exp(s_{c,t})$, yielding exact analytical VITS KL loss (implemented in <code>kl_divergence_flow</code>):</p>
$$\mathcal{L}_{\text{kl}} = \mathbb{E}_{z \sim q}\!\left[\log q(z \mid y) - \log p\!\bigl(f(z) \mid c, A^*\bigr) - \sum \log\left|\det \frac{\partial f(z)}{\partial z}\right|\right]$$
</div>
</details>

### 3.1 Worked Numerical Traces: `4 × 6` MAS DP & Bijective Coupling Parity

1. **Exact `4 × 6` MAS Dynamic Program Trace ($N = 4$ phonemes, $T = 6$ audio frames):**  
   Suppose `gaussian_alignment_log_probs` returns the log-likelihood matrix $L \in \mathbb{R}^{4 \times 6}$:

| Phoneme $i$ | $j = 0$ | $j = 1$ | $j = 2$ | $j = 3$ | $j = 4$ | $j = 5$ |
|---|---|---|---|---|---|---|
| **$i = 0$ ($L_{0,j}$)** | `-0.5` | `-0.4` | `-2.0` | `-3.5` | `-4.0` | `-4.5` |
| **$i = 1$ ($L_{1,j}$)** | `-2.5` | `-0.6` | `-0.3` | `-2.2` | `-3.5` | `-4.0` |
| **$i = 2$ ($L_{2,j}$)** | `-4.0` | `-2.8` | `-0.7` | `-0.2` | `-0.4` | `-3.0` |
| **$i = 3$ ($L_{3,j}$)** | `-5.0` | `-4.0` | `-3.0` | `-2.5` | `-0.8` | `-0.2` |

   Running $Q_{i,j} = \max(Q_{i, j-1}, Q_{i-1, j-1}) + L_{i, j}$ left-to-right produces the cumulative score table $Q$:

| State | $j = 0$ | $j = 1$ | $j = 2$ | $j = 3$ | $j = 4$ | $j = 5$ | Backtrack Duration $d_i$ |
|---|---|---|---|---|---|---|---|
| **$i = 0$ ($Q_{0,j}$)** | **`-0.5`** | **`-0.9`** | `-2.9` | `-6.4` | `-10.4` | `-14.9` | **`d_0 = 2`** (`j = 0, 1`) |
| **$i = 1$ ($Q_{1,j}$)** | $-\infty$ | `-1.1` | **`-1.2`** | `-3.4` | `-6.9` | `-10.9` | **`d_1 = 1`** (`j = 2`) |
| **$i = 2$ ($Q_{2,j}$)** | $-\infty$ | $-\infty$ | `-1.8` | **`-1.4`** | **`-1.8`** | `-4.8` | **`d_2 = 2`** (`j = 3, 4`) |
| **$i = 3$ ($Q_{3,j}$)** | $-\infty$ | $-\infty$ | $-\infty$ | `-4.3` | `-2.2` | **`-2.0`** | **`d_3 = 1`** (`j = 5`) |

   Starting at $(3, 5)$ with optimal total score `Q_{3,5} = -2.0`: comparing `Q_{3,4} = -2.2 < Q_{2,4} = -1.8` steps diagonally up to `(2, 4)`; at `(2, 4)`, `Q_{2,3} = -1.4 > Q_{1,3} = -3.4` stays horizontal to `(2, 3)`, then steps up cleanly through `(1, 2)` and `(0, 1)` to `(0, 0)`—yielding $d = [2, 1, 2, 1]$ ($\sum d_i = 6$)!

2. **Exact Affine Coupling Bijection Check:**  
   Take toy scalar split $[x_0, x_1] = [1.0, 2.0]$ with $s(x_0) = 0.5$ and $t(x_0) = 0.3$:
   - **Forward ($z \to z_p$):** $y_0 = 1.0$ (unchanged), $y_1 = 2.0 \cdot e^{0.5} + 0.3 = 2.0 \cdot 1.6487 + 0.3 = \mathbf{3.5974}$, with $\log|\det J| = +0.5$.
   - **Inverse ($z_p \to z$):** $x_0 = y_0 = 1.0$, $x_1 = (3.5974 - 0.3) \cdot e^{-0.5} = \mathbf{2.0000}$, with inverse $\log|\det J^{-1}| = -0.5$ (sums to `0.0`). In `AffineCouplingFlow(channels=4)`, float32 parity yields `max |x - x_rec| = 2.38e-7` and `log_det_fwd = +5.3998, log_det_inv = -5.3998`!

### 3.2 Layer-by-Layer Tensor Shape Contract (`src/speech_ai/phase3_tts/vits_pipeline.py`)
Running `TinyVITS(vocab_size=32, n_mels=80, latent_channels=32, upsample_rates=(5, 4, 4))` with `B = 2, N = 8` phoneme tokens and `T = 12` target frames:

| Stage / Key | Tensor Role | Exact Shape | Notes |
|---|---|---|---|
| **Inputs** | `tokens`, `mel` | `[2, 8]`, `[2, 80, 12]` | Phoneme IDs + target spectrogram frames |
| **`'alignment'`** | Hard MAS binary matrix $A^*$ | `[2, 8, 12]` | Computed under `@torch.no_grad()`, col-sums `= 1`, row-sums $= d_i \ge 1$ |
| **`'durations'`** | Extracted frame durations $d$ | `[2, 8]` | Long/float counts summing to `T = 12` along phoneme dim `N` |
| **`'waveform'`** | Integrated HiFi-GAN `G(z)` | `[2, 1, 960]` | `12 × (5 × 4 × 4 = 80) = 960` audio samples directly inside CVAE! |
| **`'kl_loss'`, `'dur_loss'`** | Variational + duration scalars | `()` (`0`-dim scalars) | e.g., initialized forward loss (`kl_loss = 4.9596`, `dur_loss = 0.2892`) |

---

## 4. Common VITS Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Forgetting Jacobian log-det term inside KL** | Coupling flows stretch to infinity (`s -> ∞`) | Minimizing prior NLL alone shrinks `z_p -> 0` trivially unless `-log_det` penalizes contraction! Always check `affine.forward` inverse + determinant parity |
| **Posterior collapse ($q(z \mid y)$ ignores audio)** | KL = 0, flat robotic buzzing output | Generator ignores `z` or KL weight dominates early; use multi-resolution Mel/STFT + discriminator feature matching alongside balanced KL annealing |
| **Non-zero flow weights at step 0** | Training diverges in first 200 updates | Zero-initialize the final Conv1d layer inside `AffineCouplingFlow` (`identity at init`, `log_det = 0`) |
| **Unbounded `exp(logs)` inside inverse pass** | `NaN` explosion reversing flow at test time | Bound `logs = torch.tanh(raw_s) * 2.0` so both `exp(logs)` and `exp(-logs)` stay strictly finite |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/vits_pipeline.py`](../../src/speech_ai/phase3_tts/vits_pipeline.py) (`AffineCouplingFlow`, `monotonic_alignment_search`, `gaussian_alignment_log_probs`, `kl_divergence_flow`, `TinyVITS`) and run Chapter 13's MAS + VITS lab:

```bash
uv run python labs/part_03/chapter_13_vits.py --demo
```

---

## 6. Guided Exercises (Probability → DP → Code)

1. **Verify Invertibility & Determinant Conservation:** Initialize `AffineCouplingFlow`, perturb weights cleanly, and measure `max(|x - flow(flow(x)[0], reverse=True)[0]|)` plus `log_det_fwd + log_det_inv`. Confirm both vanish to floating-point precision (`< 1e-5`).
2. **Trace MAS Path Shifting:** Construct a `(4 × 12)` synthetic Gaussian log-likelihood table and nudge frame `t = 4` between phoneme 1 and phoneme 2. Observe how `monotonic_alignment_search` switches boundaries crisply while always maintaining monotonic left-to-right durations summing to `12`.
3. **Stochastic Speaking Rate & Sampling Temperature:** Run `TinyVITS.infer` sweeping `length_scale` (`0.8, 1.0, 1.3`) and `noise_scale` (`0.0` deterministic vs `0.667` stochastic). Explain how `noise_scale=0` removes all sampling randomness in VITS!

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** What specific limitation of FastSpeech 2 + HiFi-GAN pipelines does VITS eliminate?  
   **A:** Two-stage feature mismatch—instead of freezing compressed Mel spectrograms as the handoff interface, VITS passes high-dimensional continuous VAE latents straight into an integrated HiFi-GAN waveform decoder.
2. **Q:** Why does VITS insert an invertible Normalizing Flow between the Posterior Encoder and the Text Prior?  
   **A:** Because a simple factorized Gaussian prior per phoneme is too rigid to model correlated multi-formant speech frames; invertible coupling layers transform rich speech latents bijectively into simple prior coordinates without losing exact density computation.
3. **Q:** How does `AffineCouplingFlow` invert nonlinear neural layers *without* computing expensive matrix inverses?  
   **A:** By splitting channels into `[x_0, x_1]` and transforming `x_1` strictly using scale and shift functions computed only from `x_0`; since `y_0 = x_0` stays identical at the output, `s(y_0)` and `t(y_0)` recompute identically to undo the step in $O(1)$.
4. **Q:** Why must `monotonic_alignment_search` run strictly inside `@torch.no_grad()`?  
   **A:** MAS uses non-differentiable `max(...)` backtracking DP to pick discrete integer alignment paths ($A^* \in \{0, 1\}^{N \times T}$); gradients flow smoothly through the log Gaussian likelihood parameters ($\mu_p, \sigma_p$) and flow weights ($z_p$) for that selected path.
5. **Q:** Why must we subtract `log_det` in `kl_divergence_flow`?  
   **A:** By the change-of-variables rule for densities $p_Z(z) = p_{Z_p}(f(z)) \left|\det \frac{\partial f}{\partial z}\right|$, omitting the Jacobian term omits volume expansion/contraction and lets the flow collapse latents to a single point trivially.
6. **Q:** Why do coupling layers clamp `log_scale` with `tanh` and zero-initialize the final convolution?  
   **A:** Zero-initialization makes the flow begin cleanly as an identity map (`log_det = 0`), while `tanh` prevents numerical overflow when exponentiating `-logs` during `reverse=True`.
7. **Q:** What happens at VITS inference time when setting `noise_scale = 0.0`?  
   **A:** Sampling stops (`z_p = mu_p`), locking every repeated synthesis of the same text into identical deterministic pitch and waveform trajectories instead of natural take-to-take variation.
8. **Q:** Where does the Posterior Audio Encoder go during VITS deployment/inference?  
   **A:** It is discarded completely! Only the Text Prior, Duration Predictor, Inverse Flow (`reverse=True`), and HiFi-GAN Generator run at inference time.
9. **Q:** *(Calculation — MAS DP)* Using the recurrence $Q_{i, j} = \max(Q_{i, j-1}, Q_{i-1, j-1}) + L_{i, j}$ on the `4 × 6` table above where `Q_{2,3} = -1.4`, `Q_{1,3} = -3.4`, `L_{2,4} = -0.4`, `Q_{3,4} = -2.2`, and `L_{3,5} = -0.2`, verify `Q_{2,4}`, `Q_{3,5}`, and which predecessor feeds `(3, 5)` during backtracking.  
   **A:** $Q_{2,4} = \max(-1.4, -3.4) + (-0.4) = \mathbf{-1.8}$. Then $Q_{3,5} = \max(Q_{3,4}, Q_{2,4}) + L_{3,5} = \max(-2.2, -1.8) - 0.2 = \mathbf{-2.0}$. Because `-1.8 > -2.2`, backtracking from `(3, 5)` transitions diagonally up to `(2, 4)`, assigning frame `5` to phoneme `3` ($d_3 = 1$).
10. **Q:** *(Calculation — Invertible Flow)* Given an affine coupling layer with $s(x_0) = 0.5$ and $t(x_0) = 0.3$ mapping $[x_0, x_1] = [1.0, 2.0]$ to $[y_0, y_1] = [1.0, 3.5974]$, verify `x_1` explicitly using the inverse formula and state the total forward + inverse `log_det`.  
    **A:** $x_1 = (y_1 - t(y_0)) e^{-s(y_0)} = (3.5974 - 0.3) \times 0.6065 = \mathbf{2.0000}$; total $\log|\det J_{\text{fwd}}| + \log|\det J_{\text{inv}}| = 0.5 + (-0.5) = \mathbf{0.0}$.

---

## 8. Verified Primary Sources

- [Glow-TTS: A Generative Flow for Text-to-Speech via Monotonic Alignment Search (Kim et al., 2020)](https://arxiv.org/abs/2005.11129) — MAS dynamic programming & affine flow TTS (`glowtts-2020`)
- [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (Kim et al., 2021 — VITS)](https://arxiv.org/abs/2106.06103) — End-to-end VAE + Flow + HiFi-GAN (`vits-2021`)
- [One TTS Alignment To Rule Them All (Badlani et al., 2021)](https://arxiv.org/abs/2108.10447) — Comparison of hard MAS vs soft forward-sum alignments (`badlani-tts-align-2021`)
