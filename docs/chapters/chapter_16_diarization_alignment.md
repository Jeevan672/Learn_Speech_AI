# Chapter 16 — Speaker Diarization, Embeddings & Forced Word Alignment

> **Chapter Goal:** Turn a multi-speaker meeting recording into *"who spoke what, and at which exact millisecond"*—connecting **VAD turn slicing (Ch. 3)**, **anonymous speaker clustering (`SPEAKER_00`, `SPEAKER_01`)**, **forced word alignment (Ch. 4)**, and honest **Diarization Error Rate (`DER`)** evaluation ([`labs/part_04/chapter_16_diarization.py`](../../labs/part_04/chapter_16_diarization.py)).  
> **Code Module:** [`src/speech_ai/phase4_prod/diarization.py`](../../src/speech_ai/phase4_prod/diarization.py) · **Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 16, you will be able to:

1. **Beginner:** Explain in plain English how **speaker diarization** labels *"who spoke when"* (anonymous tags, **not** real names!), how it differs from **ASR** and **forced alignment**, and why **overlapping speech** is hard.
2. **Intermediate:** Trace a real 2-speaker meeting recording from **Audio → Speaker Turns → Transcript → Word Timestamps**, evaluate our baseline with **DER**, and run verified Python diarization.
3. **Advanced:** Derive **Normalized Laplacian Spectral Clustering** with **eigengap estimation**, **Hungarian optimal speaker matching**, and **CTC Viterbi forced alignment** overlap voting.

---

> **A Real-World Moment:**
> Hit record in a quick team stand-up: Alice asks *"Let us check the latency."*, Bob replies *"Agreed, let us test Telugu next."*, and Alice wraps up *"Sounds good."* Run ordinary speech-to-text (Ch. 4–9) and you get one flat wall of text—**no clue who said which sentence, or when!**
>
> **How do Speech AI systems untangle a multi-speaker meeting into a clean, speaker-labelled, word-timestamped script?**

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>Real 2-Speaker Meeting — Alice (<code>Samantha</code>) &amp; Bob (<code>Fred</code>) · 16 kHz mono</strong>
    <span class="audio-demo-meta">6.26 s · 195 KB · macOS ref voices</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch16_two_speaker_meeting.wav">▶ Play Meeting</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch16_two_speaker_meeting.wav">Download <a href="../assets/audio/ch16_two_speaker_meeting.wav">ch16_two_speaker_meeting.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> In call centers, clinical notes, podcasts, and bilingual meetings, knowing *only what was said* isn't enough—mixing up the doctor's instructions with the patient's symptoms, or the agent's policy with the caller's complaint, breaks every downstream summary and analytics step (**Ch. 20**).

> **In Plain English (No Math Needed):**
> Think of this chapter as turning raw meeting audio into a **movie screenplay**:
> - **<abbr class="term-tip" tabindex="0" data-term="Speaker Diarization" data-def="Automatically slicing audio into segments and grouping them by voice similarity to answer 'Who spoke when?' using anonymous labels like SPEAKER_00.">Speaker Diarization</abbr> (*"Who spoke when?"*):** Groups voice clips by how similar they sound into anonymous tags (`SPEAKER_00`, `SPEAKER_01`). **Crucial rule:** diarization alone does *not* know a person's real name (`Alice` vs. `Bob`)!
> - **ASR (*"What was said?"*, Ch. 4–9):** Transcribes spoken audio into text words.
> - **<abbr class="term-tip" tabindex="0" data-term="Forced Alignment" data-def="Given both audio and its known transcript, computing the exact start and end timestamp of every spoken word or phoneme.">Forced Alignment</abbr> (*"Exact millisecond?"*):** Matches each word in the transcript back onto the timeline (`[0.24s–0.62s]`) so words pair cleanly with speaker turns.
> - **<abbr class="term-tip" tabindex="0" data-term="Overlapping Speech" data-def="Moments when two or more people talk at the exact same time; classic single-label clustering misses one speaker during overlaps.">Overlapping Speech</abbr>:** When two people talk at once, simple clustering only picks one winner—production stacks add dedicated Overlap Detection (**EEND / pyannote**).

> **Everyday Analogy *(and Its Limit)*:**
> Imagine sorting shuffled voice-memo sticky notes from a meeting into piles by **handwriting style** (*diarization*: Pile A vs. Pile B), transcribing each note (*ASR*), and stamping exact clock times (*forced alignment*). *(Limit: handwriting piles never reveal a writer's real name unless you match a known sample—and two people writing on top of each other creates one messy pile!)*

### End-to-End Walkthrough on Our Real 2-Speaker Meeting

<figure class="editorial-illustration">
  <img src="../assets/images/ch16_meeting_timeline.svg" alt="Real two-speaker meeting waveform comparing Alice and Bob reference turns against baseline acoustic-stats diarization output (DER 31.9%)">
  <figcaption><strong>Figure 16.1 — Honest Baseline Result on <code>ch16_two_speaker_meeting.wav</code>:</strong> Top = real waveform envelope; middle (<code>REF</code>) = ground-truth turns (<code>Alice</code>, <code>Bob</code>, <code>Alice</code>); bottom (<code>HYP</code>) = output of our repo's default handcrafted acoustic-stats baseline (Mel + F0). It separates long turns cleanly yet makes real mistakes on short/mid turns (<strong><code>DER = 31.9%</code></strong>: <code>MISS = 13.3%</code>, <code>SC = 18.1%</code>, <code>FA = 0.6%</code>)—showing visually why production systems swap in trained neural embeddings like <strong>ECAPA-TDNN</strong>!</figcaption>
</figure>

**Sample End-to-End Speaker-Labelled Output (`Audio → Turns → Transcript → Word Timestamps → Script`):**

```text
[0.15 s – 1.76 s]  SPEAKER_00: "Let us check the latency."
[2.11 s – 4.85 s]  SPEAKER_01: "Agreed, let us test Telugu next."
[5.20 s – 6.11 s]  SPEAKER_00: "Sounds good."   ← baseline mis-clustered short turn as SPEAKER_01!
```

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to build the 4-stage pipeline, inspect component shapes, and compute DER on the real meeting WAV?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Modular Pipeline, Embeddings & Word Alignment

Classic production diarization ([Bredin et al., 2020 — `pyannote.audio`](https://arxiv.org/abs/1911.01255); [Park et al., 2022](https://arxiv.org/abs/2101.09624)) splits the job into four clear stages (connecting directly to **Ch. 3 VAD** and **Ch. 4 CTC**):

1. **VAD (`vad_energy_zcr`, Ch. 3):** Strip pure silence first so noise never forms a phantom `"silence speaker"`.
2. **<abbr class="term-tip" tabindex="0" data-term="Speaker Embedding" data-def="A fixed-length, unit-normalized vector summarizing vocal timbre so two clips from the same voice point in nearly the same direction.">Speaker Embeddings</abbr> (`extract_segment_speaker_embeddings`):** Turn each speech window into a unit-L2 vector (`||e||_2 = 1`). Default `use_acoustic_stats=True` uses a **handcrafted log-Mel + F0 baseline** (great offline demo, sensitive to mic/pitch!); pass `use_acoustic_stats=False` with a trained `SpeakerEncoder` / **`ECAPA-TDNN`** ([Desplanques et al., 2020](https://arxiv.org/abs/2005.07143)) for real production voices.
3. **Spectral Clustering (`spectral_diarization_cluster`):** Group similar embeddings into anonymous clusters `SPEAKER_00`, `SPEAKER_01`, ...
4. **Turn Merging + Word Overlap Voting:** Merge consecutive same-speaker spans (`merge_gap_sec`), run **WhisperX-style CTC forced alignment** ([Bain et al., 2023](https://arxiv.org/abs/2303.00747)), and assign each word `[t0, t1]` to the speaker turn with maximum temporal overlap!

<figure class="editorial-fig">
<svg viewBox="0 0 820 205" role="img" aria-labelledby="fig-ch16-diar-title fig-ch16-diar-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch16-diar-title">Speaker Diarization and Forced Word Alignment Pipeline</title>
  <desc id="fig-ch16-diar-desc">Shows raw meeting audio flowing through VAD segmentation, L2 speaker embeddings, spectral eigengap clustering into speaker turns, while ASR and CTC forced alignment produce timestamped words merged by temporal overlap.</desc>
  <defs>
    <marker id="d16-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="d16-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#d16-arr)" x1="156" y1="74" x2="200" y2="48"/>
  <line class="ef-edge" marker-end="url(#d16-arr)" x1="156" y1="104" x2="200" y2="150"/>
  <line class="ef-edge-accent" marker-end="url(#d16-arr-acc)" x1="396" y1="48" x2="438" y2="48"/>
  <line class="ef-edge" marker-end="url(#d16-arr)" x1="396" y1="150" x2="438" y2="150"/>
  <line class="ef-edge-accent" marker-end="url(#d16-arr-acc)" x1="608" y1="48" x2="652" y2="86"/>
  <line class="ef-edge" marker-end="url(#d16-arr)" x1="608" y1="150" x2="652" y2="114"/>

  <rect class="ef-card" x="16" y="48" width="140" height="84" rx="8"/>
  <text class="ef-eyebrow" x="86" y="70" text-anchor="middle">INPUT WAVEFORM</text>
  <text class="ef-title" x="86" y="92" text-anchor="middle">VAD Segments</text>
  <text class="ef-mono" x="86" y="112" text-anchor="middle">speech windows</text>

  <rect class="ef-card-accent" x="204" y="16" width="192" height="64" rx="8"/>
  <text class="ef-eyebrow-accent" x="300" y="36" text-anchor="middle">TIMBRE BRANCH</text>
  <text class="ef-title" x="300" y="54" text-anchor="middle">L2 Speaker Embeds</text>
  <text class="ef-mono" x="300" y="70" text-anchor="middle">ECAPA / F0+Mel stats</text>

  <rect class="ef-card" x="204" y="118" width="192" height="64" rx="8"/>
  <text class="ef-eyebrow" x="300" y="138" text-anchor="middle">LINGUISTIC BRANCH</text>
  <text class="ef-title" x="300" y="156" text-anchor="middle">ASR Transcript + Logits</text>
  <text class="ef-mono" x="300" y="172" text-anchor="middle">EN / HI / TE words</text>

  <rect class="ef-card-accent" x="442" y="16" width="166" height="64" rx="8"/>
  <text class="ef-title" x="525" y="42" text-anchor="middle">Spectral Cluster</text>
  <text class="ef-mono" x="525" y="62" text-anchor="middle">L_sym + eigengap -&gt; SPK</text>

  <rect class="ef-card" x="442" y="118" width="166" height="64" rx="8"/>
  <text class="ef-title" x="525" y="144" text-anchor="middle">CTC Forced Align</text>
  <text class="ef-mono" x="525" y="164" text-anchor="middle">Viterbi [t0, t1] / word</text>

  <rect class="ef-card-link" x="656" y="44" width="148" height="114" rx="8"/>
  <text class="ef-eyebrow-link" x="730" y="68" text-anchor="middle">MEETING OUTPUT</text>
  <text class="ef-title" x="730" y="92" text-anchor="middle">Speaker-Tagged</text>
  <text class="ef-title" x="730" y="112" text-anchor="middle">Transcript</text>
  <text class="ef-mono" x="730" y="136" text-anchor="middle">max temporal overlap</text>
</svg>
<figcaption><strong>Figure 16.2 — Modular Diarization + Forced Alignment Architecture:</strong> Voice clustering and CTC Viterbi word alignment run in parallel and merge by maximum interval overlap.</figcaption>
</figure>

### 1.1 Component Tensor & Data Contract (`src/speech_ai/phase4_prod/diarization.py`)

| Function / Stage | Input Objects & Shapes | Output Objects & Exact Shapes | Critical Contract |
|---|---|---|---|
| **`extract_segment_speaker_embeddings`** | `audio (20000,)`, `2` segments | `np.ndarray (2, 83)` (`float32`, or `(2, 64)` neural) | Unit-L2 row norm (`40` Mel mean + `40` Mel std + `3` F0 stats) |
| **`spectral_diarization_cluster`** | `embs (N, D)`, `num_speakers` | `list[int]` length `N` | Chronological IDs (`0, 1, ...`), single-speaker guard `>= 0.992` |
| **`diarize_audio`** | `audio (N,)`, `min_segment_sec=0.15` | `list[DiarizationTurn]` | Merges same-speaker gaps `<= merge_gap_sec` |
| **`compute_der`** | `reference_turns`, `hypothesis_turns` | `dict`: `'der'`, `'miss_rate'`, `'false_alarm_rate'`, `'confusion_rate'`, `'speaker_mapping'` | Permutation-invariant optimal assignment (`linear_sum_assignment`) |
| **`forced_align_words`** | `log_probs [T, V]`, transcript, turns | `list[AlignedWord]` | CTC Viterbi word spans + max-overlap speaker attribution |

### 1.2 Try It in Python (Expected Output Verified)

Run our baseline diarizer and Hungarian **DER** scorer directly on `ch16_two_speaker_meeting.wav`:

```python
import soundfile as sf
from speech_ai.phase4_prod.diarization import DiarizationTurn, compute_der, diarize_audio

meeting, sr = sf.read("docs/assets/audio/ch16_two_speaker_meeting.wav", dtype="float32")
ref = [
    DiarizationTurn(0.15, 1.757, "Alice", 1.0),
    DiarizationTurn(2.107, 4.848, "Bob", 1.0),
    DiarizationTurn(5.198, 6.106, "Alice", 1.0),
]
turns = diarize_audio(meeting, sample_rate=sr, num_speakers=2, min_segment_sec=0.25, merge_gap_sec=0.35)
d = compute_der(ref, turns)
print(f"turns={len(turns)}, DER={d['der']:.4f}, MISS={d['miss_rate']:.4f}, FA={d['false_alarm_rate']:.4f}, SC={d['confusion_rate']:.4f}")
print("map:", d["speaker_mapping"])
```

```output
turns=5, DER=0.3194, MISS=0.1331, FA=0.0057, SC=0.1806
map: {'SPEAKER_00': 'Alice', 'SPEAKER_01': 'Bob'}
```

### 1.3 Full CLI Lab & Common Diarization Mistakes

```bash
uv run python labs/part_04/chapter_16_diarization.py --demo
```

- **Mistake 1 — Confusing Diarization With Speaker Identification:** Diarization emits anonymous `SPEAKER_00` / `SPEAKER_01` tags; mapping to real names requires voice enrollment or transcript context.
- **Mistake 2 — Trusting Raw Whisper 30 s Timestamps:** Whisper tokens drift `0.5–1.5 s` across pauses; **WhisperX** solves this with a phoneme CTC forced aligner!
- **Mistake 3 — Skipping Overlap Detection:** Standard clustering labels only one speaker per frame, dropping simultaneous speech unless paired with **EEND / pyannote** overlap heads.
- **Mistake 4 — Evaluating Without Hungarian Matching:** Scoring `SPEAKER_00` literally against `"Alice"` falsely turns a perfect clustering into `100%` Speaker Confusion!

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal Normalized Laplacian proof, 3×3 eigengap hand-trace, and DER > 100% arithmetic?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Spectral Clustering Math, Eigengap & Overlap Attribution

Given $N$ unit-norm embeddings $e_i \in \mathbb{R}^D$, form non-negative cosine affinity $A_{ij} = \max(0, e_i^\top e_j)$. Spectral clustering embeds turns into the first $K$ eigenvectors of the **Normalized Symmetric Graph Laplacian**, straightening curved channel/reverb manifolds into clean orthogonal rays.

<details class="quiz-answer">
<summary>Formal Math: Normalized Laplacian, Eigengap Heuristic &amp; Permutation-Invariant DER</summary>
<div class="quiz-answer-body">

1. **Symmetric Graph Laplacian:** Define degree matrix $D_{ii} = \sum_j A_{ij}$ and compute:
   $$L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$$
2. **Eigengap Heuristic ($K$ Unknown):** Sort eigenvalues $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_N$. Ideal separated graphs with $K$ speaker components have $\lambda_1 \approx \dots \approx \lambda_K \approx 0$ followed by a sharp jump before $\lambda_{K+1}$:
   $$\hat{K} = \operatorname*{arg\,max}_{1 \le k < K_{\max}} (\lambda_{k+1} - \lambda_k)$$
   *(Guard: when $\min_{i,j} \cos(e_i, e_j) \ge 0.992$, return $\hat{K} = 1$ directly so single-speaker files never get split over random eigenvector jitter!)*
3. **Diarization Error Rate (DER):** After finding the optimal 1-to-1 bijection $\pi^\star$ via the Hungarian algorithm maximizing speaker overlap duration:
   $$\text{DER} = \frac{T_{\text{MISS}} + T_{\text{FA}} + T_{\text{SC}}}{T_{\text{ref}}}$$
   where $T_{\text{MISS}}$ counts undetected reference speaker time, $T_{\text{FA}}$ counts speech falsely hypothesized during silence, and $T_{\text{SC}}$ counts frames attributed to the wrong mapped speaker. Notice DER **can exceed 1.0 (100%)** if false alarms during long silences exceed total active speech duration!

</div>
</details>

### 2.1 Worked Numerical Traces: `3 × 3` Laplacian & `DER > 1.0`

1. **Exact `3 × 3` Affinity & Eigengap:** Two turns from Speaker A ($e_0, e_1$) and one from Speaker B ($e_2$) with $\cos(e_0, e_1) = 0.9$, $\cos(e_0, e_2) = \cos(e_1, e_2) = 0.1$, keeping unit self-loops ($\operatorname{diag}(A) = 1.0$):
   $$A = \begin{bmatrix} 1.0 & 0.9 & 0.1 \\ 0.9 & 1.0 & 0.1 \\ 0.1 & 0.1 & 1.0 \end{bmatrix}, \qquad D = \operatorname{diag}(2.0,\; 2.0,\; 1.2)$$
   $$L_{\text{sym}} = \begin{bmatrix} 0.5000 & -0.4500 & -0.0645 \\ -0.4500 & 0.5000 & -0.0645 \\ -0.0645 & -0.0645 & 0.1667 \end{bmatrix}$$
   Eigenvalues $\lambda = [0.0000,\; 0.2167,\; 0.9500]$ give eigengaps $[0.2167,\; \mathbf{0.7333}] \implies \hat{K} = \mathbf{2}$ speakers! *(Note: `spectral_diarization_cluster` zeroes the diagonal for balanced `>= 2`-turn speakers; singleton turns benefit from unit self-loops or explicit `num_speakers`.)*
2. **DER Cases:**
   - **Case A (`15.0%`):** Reference `Alice [0, 2.0]`, `Bob [2.0, 4.0]` ($T_{\text{ref}} = 4.0\text{ s}$); Hypothesis `SPK_01 [0, 1.8]`, `SPK_01 [2.0, 2.2]`, `SPK_00 [2.2, 4.2]` $\implies T_{\text{MISS}} = 0.2, T_{\text{SC}} = 0.2, T_{\text{FA}} = 0.2 \implies \text{DER} = 0.6 / 4.0 = \mathbf{0.1500}$.
   - **Case B (`DER > 1.0`):** `Alice [0, 1.0]` vs `SPK_00 [0, 2.5]` $\implies T_{\text{FA}} = 1.5\text{ s} \implies \text{DER} = 1.5 / 1.0 = \mathbf{1.5000}$ (`150.0%`!).

### 2.2 Word-to-Speaker Overlap Voting

$$\text{speaker}(w) = \operatorname*{arg\,max}_{s \in \text{turns}} \max\bigl(0, \min(t_1^{(w)}, t_1^{(s)}) - \max(t_0^{(w)}, t_0^{(s)})\bigr)$$

Two paradigms power exact word/phone spans: **HMM/GMM Forced Alignment** ([McAuliffe et al., 2017 — MFA](https://doi.org/10.21437/Interspeech.2017-1386)) for TTS duration training (`Ch. 11`), and **CTC Lattice Viterbi Alignment** (`forced_align_words` via `ctc_forced_align`, `Ch. 4`) for fast bilingual transcripts (`EN/HI/TE`).

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Meeting Notes &amp; Subtitles</div>
    <strong>Speaker-Tagged Scripts</strong>
    Powers Zoom/Meet transcripts, podcasts, and bilingual customer-support call reviews.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">TTS Data Prep (Ch. 11)</div>
    <strong>Gold Phone Durations</strong>
    Forced alignment (MFA) extracts exact integer phone durations to train FastSpeech 2!
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 17)</div>
    <strong>Benchmarking Reliably</strong>
    DER is just one metric — next we build full statistical scorecards across WER, CER, MCD &amp; tail latency!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Speaker Diarization</dt><dd>Partitioning audio into anonymous speaker turns (<code>SPEAKER_00</code>, <code>SPEAKER_01</code>) — answers "Who spoke when?"</dd></div>
  <div class="glossary-card"><dt>Speaker Embedding</dt><dd>Unit-L2 vector summarizing voice timbre (e.g., neural <code>ECAPA-TDNN</code> vs. handcrafted Mel+F0 baseline).</dd></div>
  <div class="glossary-card"><dt>Spectral Clustering</dt><dd>Graph-Laplacian clustering separating curved similarity manifolds with eigengap estimation of <code>K</code>.</dd></div>
  <div class="glossary-card"><dt>Hungarian Matching</dt><dd>Optimal 1-to-1 bijection pairing anonymous cluster IDs to reference names before scoring DER.</dd></div>
  <div class="glossary-card"><dt>DER (MISS + FA + SC)</dt><dd>Diarization Error Rate over active reference speech; can exceed <code>100%</code> when false alarms dominate.</dd></div>
  <div class="glossary-card"><dt>Forced Alignment</dt><dd>Mapping known transcript words onto exact acoustic <code>[t0, t1]</code> timestamps via HMM/CTC Viterbi.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Spot the Difference:** Listen to `ch16_two_speaker_meeting.wav` above and compare Figure 16.1's `REF` vs `HYP` rows. Identify in plain English which turn got confused and explain why `SPEAKER_00` isn't `"Alice"`.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Permutation Invariance Audit:** Rename hypothesis labels to `["Cluster_X", "Cluster_Y"]` inside `compute_der` and confirm `der` stays identical thanks to Hungarian matching.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Code-Switched Attribution:** Run `forced_align_words` on `"hello నమస్తే"` across two alternating turns and verify overlap voting assigns each word cleanly.
4. <span class="tier-badge tier-advanced">Advanced</span> **Breaking Single-Speaker Splits:** Add `add_awgn` noise to a single-speaker clip with `num_speakers=None` and observe when spectral eigengap hallucinates a false 2nd speaker.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can raw Diarization Error Rate (DER) exceed `100%` (`> 1.0`)?  
   **A:** DER sums Missed Speech, False Alarms, and Speaker Confusion over active reference speaker duration; if VAD marks long silence stretches as speech (`FA > T_ref`), `DER` exceeds `1.0`.
2. **Q:** Why must `compute_der` run Hungarian bipartite matching before computing Speaker Confusion?  
   **A:** Clustering emits anonymous IDs (`SPEAKER_00`, `SPEAKER_01`), not real names (`Alice`, `Bob`), so literal comparison would falsely flag correct clusterings as 100% confusion.
3. **Q:** Why does VAD run *before* speaker embedding extraction in modular diarization?  
   **A:** Silence segments contain channel hiss rather than vocal timbre; embedding silence introduces outliers that corrupt centroids or create phantom clusters.
4. **Q:** What failure mode occurs if we skip the single-speaker cosine check before applying the eigengap heuristic on $L_{\text{sym}}$?  
   **A:** The argmax over `k >= 1` can split a tight single-speaker graph into 2 sub-clusters when within-speaker similarity varies slightly.
5. **Q:** Why can End-to-End Neural Diarization (**EEND**) outperform clustering pipelines on noisy meetings?  
   **A:** Clustering assigns each frame to a single speaker, missing simultaneous overlapping talkers; EEND outputs multi-label frame probabilities per speaker directly.
6. **Q:** What problem does **WhisperX** solve using phoneme CTC forced alignment?  
   **A:** Whisper attention timestamps drift across pauses; CTC forced alignment pins word boundaries down to acoustic `20 ms` frame accuracy.
7. **Q:** Why is **Montreal Forced Aligner (MFA)** preferred over attention plots when training FastSpeech 2 duration predictors?  
   **A:** Soft attention blurs over neighboring vowels and silences; Viterbi HMM alignment yields discrete integer phone durations needed for length regulation (`Ch. 11`).
8. **Q:** Why are speaker embeddings L2-normalized onto the unit hypersphere before cosine affinity?  
   **A:** Normalization cancels loudness and mic gain so dot products measure vocal angle rather than volume.
9. **Q:** *(Calculation — Laplacian & Eigengap)* Given $L_{\text{sym}}$ with sorted eigenvalues $\lambda = [0.0000,\, 0.2167,\, 0.9500]$, compute the two gaps and $\hat{K}$. Why do zeroed self-loops hurt singleton turns?  
   **A:** Gap 1 = `0.2167`, Gap 2 = **`0.7333`** $\implies \hat{K} = \mathbf{2}$. Zeroed self-loops give isolated nodes degree `0` (`L_sym` diagonal `1.0`), masking the true 2-speaker gap.
10. **Q:** *(Calculation — DER Decomposition)* Reference `Alice [0.0, 1.0 s]` vs. hypothesis `SPK_00 [0.0, 2.5 s]`. Compute `T_MISS`, `T_SC`, `T_FA`, and `DER`.  
    **A:** `T_MISS = 0`, `T_SC = 0`, `T_FA = 1.5 s` $\implies \text{DER} = 1.5 / 1.0 = \mathbf{1.5000}$ (`150%`).

---

> **Chapter Summary & Key Takeaways:**
> - **Diarization ≠ Identity:** Clustering yields anonymous speaker turns (`SPEAKER_00/01`); our real `ch16_two_speaker_meeting.wav` demo (`DER = 31.9%`) shows honestly why handcrafted Mel+F0 stats fall short of neural **ECAPA-TDNN** embeddings.
> - **Parallel Merge:** ASR transcribes *what*, CTC forced alignment finds *when*, and max temporal overlap links every word to its speaker.
> - **Next step:** In **Chapter 17**, we build the complete **evaluation & SLA scorecard** (`WER`, `CER`, `MCD`, `UTMOS`, `RTF`, `p95/p99`)!

## 7. Further Reading & Verified Research Sources

**Accessible Building Blocks & Tools (Beginner–Intermediate):**
- [pyannote.audio (Bredin et al., 2020)](https://arxiv.org/abs/1911.01255) (`bredin-pyannote-2020`) · [WhisperX (Bain et al., 2023)](https://arxiv.org/abs/2303.00747) (`bain-whisperx-2023`)

**Primary Research Papers & Surveys (Advanced):**
- [A Review of Speaker Diarization (Park et al., 2022)](https://arxiv.org/abs/2101.09624) (`park-diarization-review-2022`) · [ECAPA-TDNN (Desplanques et al., 2020)](https://arxiv.org/abs/2005.07143) (`ecapa-tdnn-2020`) · [Montreal Forced Aligner (McAuliffe et al., 2017)](https://doi.org/10.21437/Interspeech.2017-1386) (`mcauliffe-mfa-2017`)
