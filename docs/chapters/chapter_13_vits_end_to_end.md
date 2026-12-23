# Chapter 13 — VITS, Glow-TTS, Normalizing Flows & Monotonic Alignment Search (MAS)

> **Chapter Goal:** Understand *why* older two-stage Text-to-Speech (*text → blurry spectrogram → sound*) sounded subtly muffled, how **VITS** unites everything into **one end-to-end model** using a **reversible translator (Normalizing Flow)** and a **self-aligner (MAS)**, verify flow invertibility (`2.38e-07` error!) in Python, and explore the exact `4×6` MAS dynamic program.  
> **Code Module:** [`src/speech_ai/phase3_tts/vits_pipeline.py`](../../src/speech_ai/phase3_tts/vits_pipeline.py) · **CLI Lab:** [`labs/part_03/chapter_13_vits.py`](../../labs/part_03/chapter_13_vits.py) · **Diagram:** [`diagrams/07-vits.html`](../../diagrams/07-vits.html) · **Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 13, you will be able to:

1. **Beginner:** Explain in plain English why splitting speech synthesis into two separate stages leaks quality loss, what the three friendly pieces of **VITS** do, and why reading the same sentence twice sounds naturally varied.
2. **Intermediate:** Trace **training (`audio → z → z_p`)** vs. **inference (`text → z_p → z → audio`)**, check exact round-trip invertibility of `AffineCouplingFlow` in Python, and inspect `TinyVITS` tensor shapes and failure fixes.
3. **Advanced:** Solve the **`4×6` MAS DP table**, compute the exact Jacobian determinant change-of-variables KL loss, and diagnose posterior collapse.

---

> **A Real-World Moment:**
> Have you noticed how older AI voices sound almost right — clear words, decent pitch — yet subtly **flat, buzzy, or muffled**, like someone speaking through a tinny phone? That robotic sheen often comes from **passing speech through a blurry middle step**: first predicting an averaged spectrogram, then asking a second separate network to guess back the missing crispness.

> **Why This Problem Matters:**
> In Chapters 11 and 12, **two-stage TTS** (*Text → Mel spectrogram*, then *Mel → Waveform*) trained two separate kitchens with different losses. Remember a crucial acoustic fact: **a mel-magnitude spectrogram contains no phase information at all** — phase is discarded during STFT magnitude extraction *before* the acoustic model ever trains. Kitchen #1's L1/MSE regression instead **oversmooths magnitude details** (averaging over equally plausible pitch/harmonic variations into blurry mel frames). Kitchen #2 (the vocoder, trained with adversarial GAN, feature-matching, and multi-resolution spectral losses) must then hallucinate *both* the missing phase *and* the lost fine harmonic texture from those smoothed, compressed mels — creating train-test mismatch whenever predicted mels diverge from ground-truth mels!

> **In Plain English (No Math Needed):**
> - **One unified model:** **VITS** ([Kim et al., 2021](https://arxiv.org/abs/2106.06103)) goes straight from **text → crisp waveform** inside one end-to-end training loop.
> - **Internal Aligner (<abbr class="term-tip" tabindex="0" data-term="MAS" data-def="Monotonic Alignment Search — finds the best left-to-right phoneme-to-frame timing automatically during training without needing an external forced aligner.">MAS</abbr>):** Automatically figures out how many audio slices each sound lasts during training — zero external forced aligner needed.
> - **Reversible Lens (<abbr class="term-tip" tabindex="0" data-term="Normalizing Flow" data-def="A mathematically reversible neural transformation: forward turns complex natural speech into simple building blocks; reverse turns sampled blocks back into expressive speech with zero lost information.">Normalizing Flow</abbr>):** Bridges simple predictable text averages to rich expressive speech — and plays backward effortlessly when generating new audio!

> **Everyday Analogy:**
> Imagine baking a cake in **two separate kitchens** (older TTS): kitchen #1 writes a rough sketch of the cake, and kitchen #2 tries to bake the real thing from that blurry sketch. **VITS** puts everything in **one kitchen** — with a **reversible glass prism**: during training, rich real speech shines forward through the prism into simple rainbow bands aligned with the text; at speaking time, we pick gentle variations along those rainbow bands and shine them **backward** through the exact same prism to produce crisp, natural speech!

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch13-flow-title fig-ch13-flow-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch13-flow-title">Bidirectional Invertible Flow &amp; MAS Alignment in VITS</title>
  <desc id="fig-ch13-flow-desc">Top arrow shows training sending rich audio latent z forward through AffineCouplingFlow to simple text space z_p aligned by MAS. Bottom arrow shows inference reversing f inverse from sampled text priors directly into the built-in HiFi-GAN decoder.</desc>
  <defs>
    <marker id="vt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="vt-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge-accent" marker-end="url(#vt-arr-acc)" x1="196" y1="68" x2="306" y2="68"/>
  <line class="ef-edge-accent" marker-end="url(#vt-arr-acc)" x1="510" y1="68" x2="616" y2="68"/>
  <line class="ef-edge" marker-end="url(#vt-arr)" x1="616" y1="138" x2="510" y2="138"/>
  <line class="ef-edge" marker-end="url(#vt-arr)" x1="306" y1="138" x2="196" y2="138"/>
  <rect class="ef-card" x="16" y="34" width="180" height="132" rx="8"/>
  <text class="ef-eyebrow" x="106" y="58" text-anchor="middle">RICH SPEECH SPACE</text>
  <text class="ef-title" x="106" y="84" text-anchor="middle">Audio Latent (z)</text>
  <text class="ef-body" x="106" y="108" text-anchor="middle">Feeds HiFi-GAN</text>
  <text class="ef-mono" x="106" y="132" text-anchor="middle">Train: z → f(z)</text>
  <text class="ef-mono" x="106" y="150" text-anchor="middle">Speak: z = f⁻¹(z_p)</text>
  <rect class="ef-card-accent" x="310" y="34" width="196" height="132" rx="8"/>
  <text class="ef-eyebrow-accent" x="408" y="58" text-anchor="middle">REVERSIBLE PRISM</text>
  <text class="ef-title" x="408" y="84" text-anchor="middle">Affine Coupling Flow</text>
  <text class="ef-body" x="408" y="108" text-anchor="middle">Exact two-way split</text>
  <text class="ef-mono" x="408" y="132" text-anchor="middle">Error &lt; 1e-6</text>
  <text class="ef-mono" x="408" y="150" text-anchor="middle">No matrix inverse!</text>
  <rect class="ef-card-link" x="620" y="34" width="184" height="132" rx="8"/>
  <text class="ef-eyebrow-link" x="712" y="58" text-anchor="middle">SIMPLE TEXT SPACE</text>
  <text class="ef-title" x="712" y="84" text-anchor="middle">Text Prior (z_p)</text>
  <text class="ef-body" x="712" y="108" text-anchor="middle">Aligned cleanly via</text>
  <text class="ef-mono" x="712" y="132" text-anchor="middle">MAS Search Grid</text>
  <text class="ef-mono" x="712" y="150" text-anchor="middle">d_i ≥ 1 per sound</text>
</svg>
<figcaption><strong>Figure 13.1 — One Unified Kitchen (VITS):</strong> During training (top coral arrows), the reversible flow simplifies rich audio into simple Gaussian text coordinates aligned by MAS. When speaking from text (bottom arrows), the audio encoder disappears — VITS simply reverses the flow straight into its built-in waveform generator!</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see how AffineCouplingFlow reverses cleanly, inspect the 4×6 MAS grid, and run TinyVITS in Python?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Reversible Flows, MAS & Python Code

### 1.1 Why Reversible Splitting Works Without Matrix Inverses

An `AffineCouplingFlow` layer splits latent channels right in half: `z = [x₀, x₁]`.
- **Forward (`z → z_p`):** Leave `x₀` untouched (`y₀ = x₀`). Compute scale `s(x₀)` and shift `t(x₀)` strictly from `x₀`, then transform `y₁ = x₁ · exp(s(x₀)) + t(x₀)`.
- **Inverse (`z_p → z`):** Because `y₀` equals `x₀`, recompute the *exact same* `s(y₀)` and `t(y₀)` and undo `x₁ = (y₁ − t(y₀)) · exp(−s(y₀))`!
- Toy check: `[1.0, 2.0]` with `s = 0.5, t = 0.3` maps forward to `[1.0, 3.5974]` (`log_det = +0.5`), and reverses to `[1.0, 2.0000]` (`log_det = −0.5`, sum = `0.0`)!

### 1.2 Visual Trace of `4×6` Monotonic Alignment Search (`MAS`)

Given a `(4 × 6)` table of phoneme-to-frame log-likelihoods `L[i, j]`, `monotonic_alignment_search` fills the best cumulative score `Q[i, j]` left-to-right and backtracks the winning monotonic alignment (**Figure 13.2**):

<figure class="editorial-illustration">
  <img src="../assets/images/ch13_mas_dp_trace.svg" alt="4x6 Monotonic Alignment Search cumulative score table Q showing optimal coral path ending at -2.0 with durations [2, 1, 2, 1]">
  <figcaption><strong>Figure 13.2 — Exact <code>4×6</code> MAS Cumulative Table:</strong> Computed directly via <code>monotonic_alignment_search(L)</code>. Each cell picks the better of staying on the same phoneme or stepping down diagonally from the previous phoneme, extracting exact integer durations <code>d = [2, 1, 2, 1]</code> with zero external aligner!</figcaption>
</figure>

### 1.3 Try It in Python (Expected Output Verified)

```python
import torch
from speech_ai.phase3_tts.vits_pipeline import AffineCouplingFlow, monotonic_alignment_search

# 1. Verify exact round-trip invertibility + log-determinant conservation
torch.manual_seed(0)
flow = AffineCouplingFlow(channels=4)
with torch.no_grad():
    for p in flow.parameters():
        p.normal_(0, 0.15)
    x = torch.randn(2, 4, 8)
    z, ld_fwd = flow(x, reverse=False)
    x_rec, ld_inv = flow(z, reverse=True)
print(f"Max |x - x_rec|: {(x - x_rec).abs().max():.2e} | ld_fwd={ld_fwd.sum():+.4f} | ld_inv={ld_inv.sum():+.4f}")

# 2. Run MAS on the 4x6 log-likelihood matrix from Figure 13.2
L = torch.tensor([
    [-0.5, -0.4, -2.0, -3.5, -4.0, -4.5],
    [-2.5, -0.6, -0.3, -2.2, -3.5, -4.0],
    [-4.0, -2.8, -0.7, -0.2, -0.4, -3.0],
    [-5.0, -4.0, -3.0, -2.5, -0.8, -0.2],
], dtype=torch.float32)
A = monotonic_alignment_search(L)
print("MAS durations:", A.sum(axis=1).astype(int).tolist(), "| total score:", round(float((A * L.numpy()).sum()), 4))
```

```output
Max |x - x_rec|: 2.38e-07 | ld_fwd=-16.0379 | ld_inv=+16.0379
MAS durations: [2, 1, 2, 1] | total score: -2.0
```

### 1.4 Layer-by-Layer Tensor Shape Contract (`TinyVITS`)

| Stage / Key | Tensor Role | Exact Shape (`B=2, N=8, T=12`) | Notes |
|---|---|---|---|
| **Inputs** | `tokens`, `mel` | `[2, 8]`, `[2, 80, 12]` | Phoneme IDs + target audio features |
| **`'alignment'`** | MAS binary matrix $A^*$ | `[2, 8, 12]` | Computed under `@torch.no_grad()`, col-sums `= 1` |
| **`'durations'`** | Extracted frame counts $d$ | `[2, 8]` | Sums to `T = 12` per utterance |
| **`'waveform'`** | Built-in HiFi-GAN `G(z)` | `[2, 1, 960]` | `12 × (5×4×4 = 80) = 960` audio samples |

### 1.5 Full CLI Lab & Common VITS Failure Fixes

```bash
uv run python labs/part_03/chapter_13_vits.py --demo
```

```output
AffineCouplingFlow Inverse Error │ max |z - f^-1(f(z))| = 2.38e-07
Log-Determinant Conservation     │ max |det_fwd + det_inv| = 0.00e+00
MAS Phoneme Frame Durations      │ [2, 3, 3] (total frames = 8)
TinyVITS Train Pass              │ wav=(1, 1, 960) | kl=1.439 | dur_loss=2.358
TinyVITS End-to-End Inference    │ length_scale=1.15 -> waveform=(1, 1, 320)
```

| Failure Mode | Symptom | Exact Fix |
|---|---|---|
| **Missing Jacobian `-log_det`** | Flow blows up (`s → ∞`) | Always include $-\sum \log \lvert\det J\rvert$ inside KL loss |
| **Posterior collapse** | Robotic flat buzzing (`KL ≈ 0`) | Balance KL annealing with Mel + MPD adversarial losses |
| **Non-zero flow init** | Diverges in first 200 steps | Zero-initialize final Conv1d (`identity at init`, `log_det = 0`) |
| **Unbounded `exp(logs)`** | `NaN` in inverse pass | Clamp `logs = tanh(raw_s) * 2.0` |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal change-of-variables KL derivation and MAS boundary equations?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Exact MAS DP & Change-of-Variables KL

<details class="quiz-answer">
<summary>Formal Derivation — MAS Recurrence &amp; Flow-Transformed Variational KL</summary>
<div class="quiz-answer-body">
<p><strong>1. Monotonic Alignment Search (MAS):</strong> Initialize \(Q_{0,j} = \sum_{k=0}^{j} L_{0,k}\) (with \(Q_{i,j} = -\infty\) for \(j < i\)) and sweep left-to-right under <code>@torch.no_grad()</code>:</p>
$$Q_{i, j} = \max\bigl(Q_{i,\, j-1},\; Q_{i-1,\, j-1}\bigr) + L_{i, j}$$
<p>Backtracking from \((N-1, T-1)\) outputs exact binary alignment \(A^* \in \{0, 1\}^{N \times T}\) with row sums \(d_i \ge 1\).</p>
<p><strong>2. Change-of-Variables Flow KL:</strong> With \(z_p = f(z)\) and \(|\det (\partial f / \partial z)| = \prod_{c,t} \exp(s_{c,t})\):</p>
$$\mathcal{L}_{\text{kl}} = \mathbb{E}_{z \sim q}\!\left[\log q(z \mid y) - \log p\!\bigl(f(z) \mid c, A^*\bigr) - \sum \log\left|\det \frac{\partial f(z)}{\partial z}\right|\right]$$
<p>At inference time, the Posterior Encoder \(q(z \mid y)\) is discarded completely — only Text Prior, Duration Predictor, \(f^{-1}\), and HiFi-GAN remain!</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Open-Source Voices</div>
    <strong>Piper, Coqui &amp; Regional TTS</strong>
    Fast non-autoregressive VITS checkpoints power crisp local voices on laptops, Raspberry Pi, and mobile apps without cloud GPUs.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Expressive Variation</div>
    <strong>Audiobooks &amp; Narration</strong>
    Setting <code>noise_scale &gt; 0</code> samples natural micro-variations in pitch and rhythm across repeated reads.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">No External Aligner</div>
    <strong>Low-Resource Language Training</strong>
    MAS removes the need for pre-trained MFA forced aligners when building new Hindi/Telugu speech datasets.
  </div>
</div>

**Research Maturity:**  
<span class="tier-badge tier-established">Established</span> **Glow-TTS & VITS** ([Kim et al., 2020](https://arxiv.org/abs/2005.11129); [2021](https://arxiv.org/abs/2106.06103)) — production-proven single-stage TTS. · <span class="tier-badge tier-emerging">Emerging Research</span> **Zero-shot codec LMs & Flow Matching** (Ch. 14 &amp; 22).

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>VITS</dt><dd>Single-stage TTS fusing text encoder, normalizing flow, MAS aligner, and HiFi-GAN waveform decoder.</dd></div>
  <div class="glossary-card"><dt>Two-Stage Mismatch</dt><dd>Error gap between smoothed, phase-free predicted mels and the real ground-truth mels a separately trained vocoder expects.</dd></div>
  <div class="glossary-card"><dt>Normalizing Flow</dt><dd>Reversible neural mapping turning rich speech latents into simple Gaussians and back cleanly.</dd></div>
  <div class="glossary-card"><dt>MAS</dt><dd>Dynamic program automatically discovering monotonic phoneme durations without an external aligner.</dd></div>
  <div class="glossary-card"><dt>Jacobian Determinant</dt><dd>Tracks how much a reversible transformation stretches or squeezes probability volume.</dd></div>
  <div class="glossary-card"><dt><code>noise_scale</code></dt><dd>Controls natural take-to-take variation at test time (<code>0.0</code> = deterministic output).</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **One-Kitchen Analogy:** In 2 sentences, explain why training text-to-waveform directly beats training text-to-spectrogram and spectrogram-to-audio separately.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Clickable MAS Grid:** Nudge cells in the interactive `4×6` MAS grid above and watch the winning monotonic path and durations `d_i` snap cleanly to the new highest score.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Verify Flow Round-Trip:** Run Section 1.3's Python snippet and confirm `max |x - x_rec| < 1e-5` and `ld_fwd + ld_inv ≈ 0.0`.
4. <span class="tier-badge tier-advanced">Advanced</span> **Temperature & Pace Sweep:** Run `TinyVITS.infer` with `noise_scale = 0.0` vs. `0.667` and `length_scale = 0.8` vs. `1.3`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** What limitation of FastSpeech 2 + HiFi-GAN does VITS eliminate?  
   **A:** Two-stage feature mismatch — VITS passes high-dimensional continuous latents straight into HiFi-GAN end-to-end.
2. **Q:** Why does VITS insert an invertible Normalizing Flow between Posterior Encoder and Text Prior?  
   **A:** A diagonal Gaussian per phoneme is too rigid for correlated speech; invertible flows bridge simple text priors to expressive speech distributions.
3. **Q:** How does `AffineCouplingFlow` invert nonlinear layers without matrix inverses?  
   **A:** Leaves `y₀ = x₀` unchanged and transforms `x₁` using `s(x₀), t(x₀)`, so reversing simply recomputes the same functions from `y₀`.
4. **Q:** Why must `monotonic_alignment_search` run inside `@torch.no_grad()`?  
   **A:** MAS uses discrete `max` backtracking; gradients flow cleanly through likelihoods and flow weights for the selected path.
5. **Q:** Why must we subtract `log_det` in `kl_divergence_flow`?  
   **A:** Change-of-variables requires tracking volume scaling; omitting it lets the flow collapse latents to a point trivially.
6. **Q:** Why clamp `log_scale` with `tanh` and zero-initialize the final conv?  
   **A:** Zero-init starts as exact identity (`log_det = 0`); `tanh` keeps `exp(-logs)` strictly finite during reversal.
7. **Q:** What happens when `noise_scale = 0.0` at inference time?  
   **A:** Sampling stops (`z_p = mu_p`), locking every synthesis run to identical deterministic speech.
8. **Q:** Where does the Posterior Audio Encoder go at deployment time?  
   **A:** Discarded completely — only Text Prior, Duration Predictor, `f⁻¹`, and HiFi-GAN run!
9. **Q:** *(Calculation)* Given `Q_{2,3}=-1.4, Q_{1,3}=-3.4, L_{2,4}=-0.4, Q_{3,4}=-2.2, L_{3,5}=-0.2`, compute `Q_{2,4}` and `Q_{3,5}`.  
   **A:** $Q_{2,4} = \max(-1.4,-3.4)-0.4 = \mathbf{-1.8}$; $Q_{3,5} = \max(-2.2,-1.8)-0.2 = \mathbf{-2.0}$.
10. **Q:** *(Calculation)* With `s=0.5, t=0.3` mapping `[1.0, 2.0]` → `[1.0, 3.5974]`, verify `x_1` via inverse and total `log_det`.  
    **A:** $x_1 = (3.5974 - 0.3)e^{-0.5} = \mathbf{2.0000}$; total `log_det` $= 0.5 + (-0.5) = \mathbf{0.0}$.

---

> **Chapter Summary & Key Takeaways:**
> - **End-to-end TTS:** VITS merges acoustic modeling and waveform generation into one unified model.
> - **Reversible flows:** Turn simple text guesses into rich expressive speech without losing exact likelihood math.
> - **MAS:** Finds phoneme timings automatically with monotonic dynamic programming — no external aligner required.
> - **Go deeper:** Open **Intermediate** for the `4×6` visual trace & Python parity check, or **Advanced** for the change-of-variables KL proof!

## 7. Further Reading & Verified Research Sources

**Primary Research Papers (Advanced):**
- [Glow-TTS: A Generative Flow for Text-to-Speech via Monotonic Alignment Search (Kim et al., 2020)](https://arxiv.org/abs/2005.11129) — MAS DP & flow TTS (`glowtts-2020`)
- [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (Kim et al., 2021 — VITS)](https://arxiv.org/abs/2106.06103) — End-to-end VAE + Flow + HiFi-GAN (`vits-2021`)
- [One TTS Alignment To Rule Them All (Badlani et al., 2021)](https://arxiv.org/abs/2108.10447) — Hard MAS vs. soft alignment comparison (`badlani-tts-align-2021`)
