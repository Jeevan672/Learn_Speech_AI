# Chapter 16 — Speaker Diarization, Embeddings & Forced Word Alignment

> **Chapter Goal:** Turn a single raw meeting or podcast waveform containing multiple speakers into *"who spoke what, and at which exact millisecond"*—implementing VAD turn slicing, **ECAPA-inspired speaker embeddings**, **normalized Laplacian spectral clustering**, permutation-invariant **Diarization Error Rate (DER)** decomposition, and **CTC Viterbi forced alignment** merged onto speaker turns (`labs/part_04/chapter_16_diarization.py`).  
> **Code Module:** [`src/speech_ai/phase4_prod/diarization.py`](../../src/speech_ai/phase4_prod/diarization.py)  
> **Interactive Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 16, you will be able to build and evaluate a complete multi-speaker transcription system:

1. Explain the end-to-end **modular diarization pipeline** ([Bredin et al., 2020 — `pyannote.audio`](https://arxiv.org/abs/1911.01255); [Park et al., 2022](https://arxiv.org/abs/2101.09624)): VAD segmentation $\to$ sliding-window **speaker embeddings** (`ECAPA-TDNN`, [Desplanques et al., 2020](https://arxiv.org/abs/2005.07143)) $\to$ similarity matrix clustering.
2. Derive **Normalized Laplacian Spectral Clustering** with **eigengap estimation** to determine unknown speaker counts automatically—and know why single-speaker audio needs an affinity block check first.
3. Compute and decompose **Diarization Error Rate (DER)** via **Hungarian optimal speaker permutation matching** (`scipy.optimize.linear_sum_assignment`) into **Missed Speech (MISS)**, **False Alarm (FA)**, and **Speaker Confusion (SC)**.
4. Pair ASR with **Forced Alignment** ([McAuliffe et al., 2017 — MFA](https://doi.org/10.21437/Interspeech.2017-1386); [Bain et al., 2023 — WhisperX](https://arxiv.org/abs/2303.00747)) via CTC Viterbi backtracking (`ctc_forced_align`) and overlap voting to attribute every English, Hindi, or Telugu word cleanly to its speaker.

> **In Plain English (No Math Needed):**
> In a podcast or meeting with multiple people, ordinary speech-to-text just dumps one wall of text. **Speaker Diarization** answers **"Who spoke when?"** — like adding speaker name tags to a screenplay.
> - **How it works:** Chop the recording into tiny chunks, summarize what each chunk *sounds like* (a baseline acoustic fingerprint here — production systems use trained neural voice embeddings), and group similar chunks into Speaker A vs. Speaker B clusters.
> - **Forced Alignment:** Once you have the transcript, match each spoken word back to its exact start and end timestamp.

---

## 1. The Diarization Problem: "Who Spoke When?"

ASR models like Whisper or Conformer tell you *what* was said—not *who* said it! On a two-person customer call or bilingual Telugu-English interview, raw ASR merges two speakers into one undifferentiated stream.

Classic production diarization solves this cleanly in four modular stages (implemented in [`diarize_audio`](../../src/speech_ai/phase4_prod/diarization.py)):
1. **Voice Activity Detection (`vad_energy_zcr`):** Drop pure background silence before computing embeddings so silence frames never anchor a phantom "silence speaker."
2. **Segment Descriptor (`extract_segment_speaker_embeddings`):** Distill each speech window into an L2-normalized descriptor (`||e||_2 = 1`). Note the important distinction: by default (`use_acoustic_stats=True`), our offline demo uses a **handcrafted acoustic-feature diarization baseline** (log-Mel mean/std + voiced $F_0$ statistics), which can separate voices cleanly in matched studio demos but can also respond to microphone, pitch, or room noise—it is **not** equivalent to pretrained neural speaker embeddings (`ECAPA-TDNN`, [Desplanques et al., 2020](https://arxiv.org/abs/2005.07143); switch `use_acoustic_stats=False` with a trained `SpeakerEncoder` for neural d-vectors). Single-label clustering also assigns one speaker per turn and does not separate overlapping multi-speaker speech without explicit Overlap Speech Detection (OSD).
3. **Affinity Clustering (`spectral_diarization_cluster`):** Group windows whose cosine similarities sit close together while estimating the number of speakers $K$.
4. **Turn Merging:** Merge consecutive windows assigned to the same anonymous cluster label (`SPEAKER_00`, `SPEAKER_01`) separated by small intra-sentence pauses (`merge_gap_sec`).

> **Why Whisper Alone Struggles on Timestamps:** Whisper predicts chunk-level tokens conditioned on 30-second Mel blocks and can drift by `0.5–1.5 s` across silence boundaries. **WhisperX** ([Bain et al., 2023](https://arxiv.org/abs/2303.00747)) fixes this by running VAD cut-and-merge batching first, transcribing cleanly, and then aligning characters via a lightweight phoneme **CTC forced aligner** before intersecting word intervals against diarization turns!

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
<figcaption><strong>Figure 16.1 — Modular Diarization + Forced Alignment Architecture:</strong> Voice timbre clustering (<code>SPEAKER_00</code>, <code>SPEAKER_01</code>) and CTC Viterbi word alignment execute on parallel branches and join via maximum interval overlap.</figcaption>
</figure>

---

## 2. Spectral Clustering & Eigengap Speaker Counting

Given $N$ unit-norm speech embeddings $e_i \in \mathbb{R}^D$, form the non-negative cosine affinity matrix $A_{ij} = \max(0, e_i^\top e_j)$ with zeros on the diagonal. Why does spectral clustering outperform raw k-means directly on embeddings?

Because clusters in high-dimensional cosine space often sit along **curved sub-manifolds** shaped by channel reverb or mic position! Embedding the nodes into the first $K$ eigenvectors of the **Normalized Symmetric Graph Laplacian** turns connected speaker components into clean orthogonal rays.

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

### 2.1 Worked Numerical Traces: `3 × 3` Normalized Laplacian & DER With `DER > 1.0`

1. **Exact `3 × 3` Cosine Affinity & Eigengap Trace:**  
   Take three unit-norm embeddings ($e_0, e_1$ from Speaker A; $e_2$ from Speaker B) with exact pairwise cosine similarities $\cos(e_0, e_1) = 0.9$, $\cos(e_0, e_2) = \cos(e_1, e_2) = 0.1$, keeping unit self-loops ($\operatorname{diag}(A) = 1.0$) so isolated turns retain positive degree:
   $$A = \begin{bmatrix} 1.0 & 0.9 & 0.1 \\ 0.9 & 1.0 & 0.1 \\ 0.1 & 0.1 & 1.0 \end{bmatrix}, \qquad D = \operatorname{diag}(2.0,\; 2.0,\; 1.2)$$
   Compute $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ elementwise (e.g., $L_{01} = -0.9 / \sqrt{2.0 \cdot 2.0} = -0.45$, $L_{02} = -0.1 / \sqrt{2.0 \cdot 1.2} = -0.0645$, $L_{00} = 1 - 1/2 = 0.5000$, $L_{22} = 1 - 1/1.2 = 0.1667$):
   $$L_{\text{sym}} = \begin{bmatrix} 0.5000 & -0.4500 & -0.0645 \\ -0.4500 & 0.5000 & -0.0645 \\ -0.0645 & -0.0645 & 0.1667 \end{bmatrix}$$
   Its sorted eigenvalues are $\lambda = [0.0000,\; 0.2167,\; 0.9500]$, yielding eigengaps $[\lambda_2 - \lambda_1,\; \lambda_3 - \lambda_2] = [0.2167,\; \mathbf{0.7333}] \implies \hat{K} = \mathbf{2}$ speakers!  
   *(Engineering Note: `spectral_diarization_cluster` zeroes the diagonal `np.fill_diagonal(affinity, 0.0)` following standard affinity thresholding. For balanced turns with `>= 2` segments per speaker that separates cleanly, whereas an isolated singleton turn collapses to degree `0` giving eigenvalue `1.0`—which is why keeping unit self-loops or passing explicit `num_speakers` matters on short 3-segment clips.)*

2. **Hungarian Permutation Matching & DER Decomposition (`compute_der`, `step_sec = 0.01`):**
   - **Case A (Miss + Confusion + False Alarm):** Reference has `Alice [0.0, 2.0 s]` and `Bob [2.0, 4.0 s]` ($T_{\text{ref}} = 4.0\text{ s}$). Hypothesis predicts `SPK_01 [0.0, 1.8 s]`, `SPK_01 [2.0, 2.2 s]`, `SPK_00 [2.2, 4.2 s]`. Hungarian overlap matching locks `SPK_01 -> Alice` (`1.8 s`) and `SPK_00 -> Bob` (`1.8 s`). Then `T_MISS = 0.20 s` (`[1.8, 2.0)`), `T_SC = 0.20 s` (`[2.0, 2.2)` attributed to Alice), and `T_FA = 0.20 s` (`[4.0, 4.2)` during silence), yielding:
     $$\text{DER} = \frac{0.20 + 0.20 + 0.20}{4.0} = 0.05 + 0.05 + 0.05 = \mathbf{0.1500}\;(15.0\%)$$
   - **Case B (Why False Alarms Push `DER > 1.0`):** Suppose Reference has `Alice [0.0, 1.0 s]` ($T_{\text{ref}} = 1.0\text{ s}$), while broken VAD keeps hypothesis `SPK_00` active over `[0.0, 2.5 s]`. Then `T_MISS = 0`, `T_SC = 0`, `T_FA = 1.5 s`, giving $\text{DER} = 1.5 / 1.0 = \mathbf{1.5000}$ (`150.0%`!).

### 2.2 Component Tensor & Data Contract (`src/speech_ai/phase4_prod/diarization.py`)
Running a `1.25 s` 2-speaker waveform (`audio [20,000]` samples at `16 kHz`) with `2` active speech intervals:

| Function / Stage | Input Objects & Shapes | Output Objects & Exact Shapes | Critical Contract |
|---|---|---|---|
| **`extract_segment_speaker_embeddings`** | `audio (20000,)`, `2` segments | `np.ndarray (2, 83)` (`float32`, or `(2, 64)` neural) | Unit-L2 row norm (`40` Mel mean + `40` Mel std + `3` F0 stats) |
| **`spectral_diarization_cluster`** | `embs (N, D)`, `num_speakers` | `list[int]` length `N` (e.g., `[0, 1]`) | Chronological speaker IDs (`0, 1, ...`), single-speaker guard `>= 0.992` |
| **`diarize_audio`** | `audio (20000,)`, `min_segment_sec=0.15` | `list[DiarizationTurn]` (`2` turns) | Merges same-speaker gaps `<= merge_gap_sec` (`0.25 s`) |
| **`compute_der`** | `reference_turns`, `hypothesis_turns` | `dict`: `'der'`, `'miss_rate'`, `'false_alarm_rate'`, `'confusion_rate'`, `'speaker_mapping'` | Permutation-invariant optimal assignment via `linear_sum_assignment` |
| **`forced_align_words`** | `log_probs [4, 3]`, `"a b"`, `2` turns | `list[AlignedWord]` (`a [0.0, 0.4] SPEAKER_00`, `b [0.6, 0.8] SPEAKER_01`) | Groups CTC char frames into words and votes speaker by max temporal overlap |

---

## 3. Forced Alignment & Overlap Speaker Attribution

Two primary paradigms dominate exact timestamp extraction:
- **HMM/GMM Forced Alignment ([McAuliffe et al., 2017 — MFA](https://doi.org/10.21437/Interspeech.2017-1386)):** Aligns known dictionary pronunciations to acoustic frames via Viterbi decoding, generating gold-standard Praat `TextGrid` phone boundaries for TTS duration training (`Ch. 11`).
- **CTC Lattice Forced Alignment (`forced_align_words`):** Runs Viterbi backtracking along the $2U+1$ blank-interleaved character target lattice inside [`ctc_forced_align`](../../src/speech_ai/phase2_asr/streaming.py), collapses contiguous character frames into word spans $[t_0^{(w)}, t_1^{(w)}]$, and assigns:

$$\text{speaker}(w) = \operatorname*{arg\,max}_{s \in \text{turns}} \max\bigl(0, \min(t_1^{(w)}, t_1^{(s)}) - \max(t_0^{(w)}, t_0^{(s)})\bigr)$$

This clean overlap rule handles bilingual segments (`"SPEAKER_00: ఈ model fast ఉంది"` / `"SPEAKER_01: let us check latency"`) reliably at ~10 ms resolution!

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase4_prod/diarization.py`](../../src/speech_ai/phase4_prod/diarization.py) and run the interactive meeting diarization + DER + forced alignment demo:

```bash
uv run python labs/part_04/chapter_16_diarization.py --demo
```

---

## 5. Guided Exercises

1. **Permutation Invariance Audit:** Rename hypothesis clusters from `["SPEAKER_00", "SPEAKER_01"]` to `["Cluster_X", "Cluster_Y"]` inside `compute_der` and confirm DER stays identical (`0.0` for matching intervals) thanks to Hungarian linear assignment.
2. **Breaking Single-Speaker Splits:** Lower `eigengap_min_sim` vs. adding synthetic room noise (`add_awgn`) to a single-speaker conversation and observe when spectral clustering hallucinates a spurious second cluster.
3. **Word Attribution on Code-Switched Speech:** Construct a synthetic CTC probability matrix for `"hello నమస్తే"` spanning two alternating diarization turns and verify `forced_align_words` assigns each word cleanly to its active talker.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can raw Diarization Error Rate (DER) exceed `100%` (`> 1.0`) even though Word Error Rate rarely exceeds `100%` unless insertions explode?  
   **A:** DER sums Missed Speech, False Alarms, and Speaker Confusion over active reference speaker duration; if VAD marks long silence stretches as speech (`FA > T_ref`), `DER = (MISS + FA + SC) / T_ref` exceeds `1.0`.
2. **Q:** Why must `compute_der` run Hungarian bipartite matching before computing Speaker Confusion?  
   **A:** Clustering emits anonymous IDs (`SPEAKER_00`, `SPEAKER_01`), not true names (`Alice`, `Bob`), so scoring without optimal permutation would falsely mark correct clusterings as 100% speaker confusion.
3. **Q:** Why does VAD run *before* speaker embedding extraction in modular diarization?  
   **A:** Silence segments contain channel hiss rather than vocal-tract resonances; embedding silence introduces random outlier points that pull cluster centroids apart or trigger false extra clusters.
4. **Q:** What failure mode happens if we skip the single-speaker cosine check before applying the eigengap heuristic on $L_{\text{sym}}$?  
   **A:** The eigengap argmax over `k >= 1` always searches differences $\lambda_{k+1} - \lambda_k$ and can artificially split a tight single-speaker graph into 2 sub-clusters when within-speaker similarity varies slightly.
5. **Q:** Why can End-to-End Neural Diarization (**EEND**) outperform clustering pipelines on noisy telephone meetings?  
   **A:** Clustering typically assigns each short window to a single speaker, missing simultaneous overlapping talkers; EEND predicts multi-label frame probabilities per speaker directly so overlapped speech gets active predictions for both talkers.
6. **Q:** What problem does **WhisperX** solve using phoneme CTC forced alignment?  
   **A:** Sequence-to-sequence Whisper attention timestamps drift across pauses; aligning predicted words onto a monotonic phoneme CTC lattice pins word boundaries down to acoustic `20 ms` frame accuracy.
7. **Q:** Why is **Montreal Forced Aligner (MFA)** preferred over attention plots when training FastSpeech 2 duration predictors?  
   **A:** Soft attention weights blur over neighboring vowels and fail during silences, whereas Viterbi HMM forced alignment guarantees discrete integer phone-frame durations needed for length regulation (`Ch. 11`).
8. **Q:** Why are speaker embeddings L2-normalized onto the unit hypersphere prior to cosine affinity construction?  
   **A:** Normalization cancels loudness and microphone gain differences so dot products measure purely vocal identity angle rather than volume energy.
9. **Q:** *(Calculation — Laplacian & Eigengap)* Given $L_{\text{sym}}$ with sorted eigenvalues $\lambda = [0.0000,\, 0.2167,\, 0.9500]$, compute the two candidate gaps and the eigengap speaker estimate $\hat{K}$. Why does a singleton speaker split fail if self-loops (`diag(A)`) are zeroed?  
   **A:** Gap 1 is $0.2167 - 0.0000 = 0.2167$; Gap 2 is $0.9500 - 0.2167 = \mathbf{0.7333} \implies \hat{K} = \mathbf{2}$. Without unit self-loops (`diag(A) = 0`), a single isolated node has row sum `0` (`L_sym` diagonal entry `1.0` instead of `0.0`), inflating $\lambda_2 \ge 1.0$ and masking the true `2`-speaker gap.
10. **Q:** *(Calculation — DER Decomposition)* A `1.0 s` active reference clip (`Alice [0.0, 1.0 s]`) is mis-segmented by aggressive VAD into `SPK_00 [0.0, 2.5 s]`. Compute `T_MISS`, `T_SC`, `T_FA`, and total `DER`.  
    **A:** Alice is covered over `[0.0, 1.0]` (`T_MISS = 0`, `T_SC = 0`), while `1.5 s` of background silence `[1.0, 2.5]` gets flagged as false speech (`T_FA = 1.5 s`). Therefore $\text{DER} = (0 + 0 + 1.5) / 1.0 = \mathbf{1.5000}$ (`150%`).

---

## 7. Verified Primary Sources

- [pyannote.audio: neural building blocks for speaker diarization (Bredin et al., 2020)](https://arxiv.org/abs/1911.01255) — Modular neural diarization & VAD building blocks (`bredin-pyannote-2020`)
- [A Review of Speaker Diarization: Recent Advances with Deep Learning (Park et al., 2022)](https://arxiv.org/abs/2101.09624) — Spectral clustering, DER decomposition, and overlap handling survey (`park-diarization-review-2022`)
- [ECAPA-TDNN (Desplanques et al., 2020)](https://arxiv.org/abs/2005.07143) — Speaker verification embedding backbone (`ecapa-tdnn-2020`)
- [WhisperX (Bain et al., 2023)](https://arxiv.org/abs/2303.00747) — VAD batching + CTC forced alignment + diarization fusion (`bain-whisperx-2023`)
- [Montreal Forced Aligner (McAuliffe et al., 2017)](https://doi.org/10.21437/Interspeech.2017-1386) — Phoneme-level GMM/HMM forced alignment (`mcauliffe-mfa-2017`)
