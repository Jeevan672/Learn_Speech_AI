# Chapter 21 — Token-and-Duration Transducers (TDT): Frame-Skipping Streaming ASR

> **Chapter Goal:** Understand *why* classic streaming speech recognizers spend extra decoder evaluations stepping through steady sounds and pauses one frame at a time, how **Token-and-Duration Transducers (TDT)** skip straight over redundant frames safely, where TDT's savings and accuracy trade-offs really lie, and how to build, test, and verify `TDTJointNetwork` in Python (`labs/part_06/chapter_21_tdt.py`).  
> **Code Module:** [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py) · **CLI Lab:** [`labs/part_06/chapter_21_tdt.py`](../../labs/part_06/chapter_21_tdt.py) · **Diagram:** [`diagrams/09-tdt.html`](../../diagrams/09-tdt.html) · **Notebook:** [`notebooks/06_frontier_speech_llms.ipynb`](../../notebooks/06_frontier_speech_llms.ipynb)

---

## Learning Objectives

By the end of Chapter 21, you will be able to:

1. **Beginner:** Explain in plain English how a <abbr class="term-tip" tabindex="0" data-term="TDT" data-def="Token-and-Duration Transducer — a streaming speech recognizer that predicts both the next output symbol and how many audio frames to jump ahead before checking again.">TDT</abbr> improves on <abbr class="term-tip" tabindex="0" data-term="CTC" data-def="Connectionist Temporal Classification — a frame-by-frame speech alignment loss that outputs a symbol or blank on every audio slice without a text-history network.">CTC</abbr> (`2006`) and <abbr class="term-tip" tabindex="0" data-term="RNN-T" data-def="Recurrent Neural Network Transducer — adds a text-history prediction network to CTC-style streaming ASR, but steps forward only one audio frame at a time.">RNN-T</abbr> (`2012`), read the golden rule forbidding `(<blank>, d=0)`, and recognize when TDT helps—or hurts—real products.
2. **Intermediate:** Trace `TDTJointNetwork`'s factored token and duration heads, run verified PyTorch code checking `d_max = 0` RNN-T parity and blank `d = 0` masking, and distinguish **joint-network step reductions** from **end-to-end wall-clock speedups**.
3. **Advanced:** Derive the factored log-space lattice loss `tdt_loss_from_scratch`, explain how under-normalization penalty $\sigma$ biases paths toward larger jumps, and verify the exact `3×3` DP hand-trace (`-log P = 0.7498`).

---

> **A Real-World Moment:**
> Imagine sitting in a noisy railway station or calling a bank helpline with **live captions** running on your phone. Someone says: *"Your train... hmmm... arrives at... platforrrrrm four."* Over 8 seconds, maybe 8 words are spoken—yet there are long pauses, hesitation hums, and stretched vowels in between.
>
> Behind the scenes, an older streaming recognizer checks its neural decoder **every 40 milliseconds**—asking 200 times in a row: *"Did a new letter start yet? Nope. Yet? Nope. Yet? Nope."* On a phone, that redundant decoder work burns battery and adds lag. On a cloud server handling thousands of concurrent calls, it wastes GPU capacity answering *"nothing new"* over and over.

> **Why This Problem Matters:**
> In Chapter 9, **RNN-T** solved CTC's biggest blind spot by adding a text-history network (*"remember what you just wrote"*). Yet RNN-T still advanced audio time by only **one frame per blank decision**—no matter how long a pause or steady vowel lasted. TDT was introduced by Xu et al. (2023) to let the transducer **decide how far to step forward**, cutting redundant decoder calls on stretches where nothing new is happening.

> **In Plain English (No Math Needed):**
> Think of TDT as upgrading an impatient helper into a **smart listener**:
> - **Old helper (RNN-T):** Taps your shoulder every single beat to ask *"new letter yet?"* — even while you're holding *"aaaah"* or taking a breath.
> - **New helper (TDT):** Answers **two quick questions in one glance**: **(1) What did you hear?** and **(2) How many beats can we jump ahead before checking again?**
> - **The honest catch:** Skipping ahead only saves work in the **decoder**, not the acoustic encoder—and if a model guesses *too big* a jump during fast speech, it can clip short syllables. Speedups depend on speaking pace, silence, and hardware, never a fixed guarantee.

> **Everyday Analogy:**
> Imagine proofreading a **picture book** where most pages are blank spacers or hold the same calm background scene. An **RNN-T reader** stops to announce *"still blank"* on every single spacer page. A **TDT reader** glances ahead, says *"next 4 pages are blank—jumping straight to page 7,"* and keeps reading!

---

## 1. The Evolution of Streaming Speech Alignment

Every generation of streaming speech recognition kept what worked from the previous one and tackled one bottleneck:

<figure class="editorial-fig">
<svg viewBox="0 0 820 226" role="img" aria-labelledby="fig-ch21-evo-title fig-ch21-evo-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-evo-title">Evolution of Streaming Speech Alignment: CTC to RNN-T to TDT</title>
  <desc id="fig-ch21-evo-desc">Three timeline cards comparing CTC (2006, frame-by-frame without language memory), RNN-T (2012, adds language memory but steps one frame at a time), and TDT (2023, keeps language memory and jumps multiple frames per decision).</desc>
  <defs>
    <marker id="e21-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="e21-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="8" y="10" width="804" height="206" rx="10"/>
  <line class="ef-edge" marker-end="url(#e21-arr)" x1="258" y1="112" x2="286" y2="112"/>
  <line class="ef-edge-accent" marker-end="url(#e21-arr-acc)" x1="534" y1="112" x2="562" y2="112"/>
  <rect class="ef-card" x="22" y="28" width="236" height="170" rx="8"/>
  <text class="ef-eyebrow" x="140" y="52" text-anchor="middle">2006 · GENERATION 1</text>
  <text class="ef-title" x="140" y="76" text-anchor="middle">CTC (Chapter 4)</text>
  <text class="ef-body" x="140" y="104" text-anchor="middle">Predicts 1 letter or &lt;blank&gt;</text>
  <text class="ef-body" x="140" y="122" text-anchor="middle">on every single audio slice</text>
  <text class="ef-mono" x="140" y="154" text-anchor="middle">Grammar memory: No</text>
  <text class="ef-mono" x="140" y="174" text-anchor="middle">Skip silence: No (+1 step)</text>
  <rect class="ef-card-link" x="290" y="28" width="244" height="170" rx="8"/>
  <text class="ef-eyebrow-link" x="412" y="52" text-anchor="middle">2012 · GENERATION 2</text>
  <text class="ef-title" x="412" y="76" text-anchor="middle">RNN-T (Chapter 9)</text>
  <text class="ef-body" x="412" y="104" text-anchor="middle">Adds a text-history network</text>
  <text class="ef-body" x="412" y="122" text-anchor="middle">for stronger spelling &amp; flow</text>
  <text class="ef-mono" x="412" y="154" text-anchor="middle">Grammar memory: Yes</text>
  <text class="ef-mono" x="412" y="174" text-anchor="middle">Skip silence: No (+1 step)</text>
  <rect class="ef-card-accent" x="566" y="28" width="232" height="170" rx="8"/>
  <text class="ef-eyebrow-accent" x="682" y="52" text-anchor="middle">2023 · GENERATION 3</text>
  <text class="ef-title" x="682" y="76" text-anchor="middle">TDT (This Chapter)</text>
  <text class="ef-body" x="682" y="104" text-anchor="middle">Predicts BOTH what you heard</text>
  <text class="ef-body" x="682" y="122" text-anchor="middle">AND how many frames to skip</text>
  <text class="ef-mono" x="682" y="154" text-anchor="middle">Grammar memory: Yes</text>
  <text class="ef-mono" x="682" y="174" text-anchor="middle">Skip silence: Yes (+d steps)</text>
</svg>
<figcaption><strong>Figure 21.1 — Three Generations of Streaming Speech Recognition:</strong> CTC introduced blank-based alignment without a text memory; RNN-T added a text memory for better linguistic modeling; TDT kept that structure and added learned duration jumps to reduce redundant decoder evaluations.</figcaption>
</figure>

### 1.1 Before vs. After on the Same 10-Frame Audio Clip

Compare classic RNN-T and TDT side-by-side on one tiny **10-frame audio clip** (where frames `0, 1, 2` are `"a"`, frames `3, 4, 5, 6` are silence, and frames `7, 8, 9` are `"b"`):

<figure class="editorial-fig">
<svg viewBox="0 0 820 278" role="img" aria-labelledby="fig-ch21-tl-title fig-ch21-tl-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-tl-title">Before and After Timeline: RNN-T 12 Steps vs TDT 3 Jumps</title>
  <desc id="fig-ch21-tl-desc">Top row shows RNN-T visiting all 10 frames sequentially (12 total joint-network calls, 0 skipped). Bottom row shows TDT with d_max=4 emitting a and jumping 3 frames, skipping the 4-frame pause in one blank jump, and emitting b and jumping 3 frames (3 total calls, 7 of 10 frames skipped, 4.00x fewer joint-network calls).</desc>
  <defs>
    <marker id="tl21-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="12" y="12" width="796" height="106" rx="8"/>
  <text class="ef-eyebrow" x="28" y="34">BEFORE · CLASSIC RNN-T (d_max = 0) — 12 JOINT CALLS · 0 FRAMES SKIPPED</text>
  <rect class="ef-card-link" x="28" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="62" y="68" text-anchor="middle">0: "a"</text>
  <rect class="ef-card" x="102" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="136" y="68" text-anchor="middle">1: Ø</text>
  <rect class="ef-card" x="176" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="210" y="68" text-anchor="middle">2: Ø</text>
  <rect class="ef-card" x="250" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="284" y="68" text-anchor="middle">3: Ø</text>
  <rect class="ef-card" x="324" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="358" y="68" text-anchor="middle">4: Ø</text>
  <rect class="ef-card" x="398" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="432" y="68" text-anchor="middle">5: Ø</text>
  <rect class="ef-card" x="472" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="506" y="68" text-anchor="middle">6: Ø</text>
  <rect class="ef-card-link" x="546" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="580" y="68" text-anchor="middle">7: "b"</text>
  <rect class="ef-card" x="620" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="654" y="68" text-anchor="middle">8: Ø</text>
  <rect class="ef-card" x="694" y="46" width="68" height="36" rx="5"/><text class="ef-mono" x="728" y="68" text-anchor="middle">9: Ø</text>
  <text class="ef-body" x="28" y="102">Stops on every single frame (2 token calls + 10 blank calls = 12 checks to transcribe 2 letters).</text>
  <rect class="ef-zone" x="12" y="132" width="796" height="134" rx="8"/>
  <text class="ef-eyebrow-accent" x="28" y="154">AFTER · TDT (d_max = 4) — 3 JOINT CALLS · 7 OF 10 FRAMES SKIPPED (4.00× FEWER CALLS)</text>
  <path class="ef-edge-accent" marker-end="url(#tl21-arr)" d="M 62 198 Q 173 166 284 196"/>
  <text class="ef-eyebrow-accent" x="173" y="177" text-anchor="middle">SKIP +3</text>
  <path class="ef-edge-accent" marker-end="url(#tl21-arr)" d="M 284 198 Q 432 162 580 196"/>
  <text class="ef-eyebrow-accent" x="432" y="175" text-anchor="middle">SKIP +4</text>
  <path class="ef-edge-accent" marker-end="url(#tl21-arr)" d="M 580 198 Q 682 166 782 196"/>
  <text class="ef-eyebrow-accent" x="681" y="177" text-anchor="middle">EXIT +3</text>
  <rect class="ef-card-accent" x="28" y="200" width="68" height="36" rx="5"/><text class="ef-mono" x="62" y="222" text-anchor="middle">0: "a"</text>
  <rect class="ef-card" x="102" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="136" y="222" text-anchor="middle" opacity="0.65">1 skip</text>
  <rect class="ef-card" x="176" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="210" y="222" text-anchor="middle" opacity="0.65">2 skip</text>
  <rect class="ef-card-link" x="250" y="200" width="68" height="36" rx="5"/><text class="ef-mono" x="284" y="222" text-anchor="middle">3: Ø</text>
  <rect class="ef-card" x="324" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="358" y="222" text-anchor="middle" opacity="0.65">4 skip</text>
  <rect class="ef-card" x="398" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="432" y="222" text-anchor="middle" opacity="0.65">5 skip</text>
  <rect class="ef-card" x="472" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="506" y="222" text-anchor="middle" opacity="0.65">6 skip</text>
  <rect class="ef-card-accent" x="546" y="200" width="68" height="36" rx="5"/><text class="ef-mono" x="580" y="222" text-anchor="middle">7: "b"</text>
  <rect class="ef-card" x="620" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="654" y="222" text-anchor="middle" opacity="0.65">8 skip</text>
  <rect class="ef-card" x="694" y="200" width="68" height="36" rx="5" opacity="0.42"/><text class="ef-mono" x="728" y="222" text-anchor="middle" opacity="0.65">9 skip</text>
  <text class="ef-body" x="28" y="254">Same exact transcript ["a", "b"], evaluated in just 3 joint-network steps (synthetic clip from Section 2.4).</text>
</svg>
<figcaption><strong>Figure 21.2 — Before vs. After on the Same 10-Frame Synthetic Clip:</strong> Classic RNN-T checks every single frame (<code>12</code> joint-network calls). TDT emits <code>"a"</code> and jumps <code>3</code> frames, skips the <code>4</code>-frame pause with one blank jump, and emits <code>"b"</code> and exits—reducing <em>joint-network calls</em> from <code>12</code> down to <code>3</code> (note: the acoustic encoder still processes all 10 frames!).</figcaption>
</figure>

### 1.2 Inside TDT: Two Small Questions Instead of One Giant Table

TDT keeps RNN-T's exact three-part skeleton—**Audio Encoder** (*the ears*), **Prediction Network** (*the memory*), and **Joint Layer** (*the shared thought*)—and simply splits the final output layer into **two small parallel heads**:

<figure class="editorial-fig">
<svg viewBox="0 0 820 206" role="img" aria-labelledby="fig-ch21-tdt-title fig-ch21-tdt-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-tdt-title">Factored TDT Joint Network Architecture</title>
  <desc id="fig-ch21-tdt-desc">Diagram showing Conformer encoder (ears) and LSTM predictor (memory) combining inside TDTJointNetwork into separate Token Head and Duration Head, feeding Blank Skip and Token Step rules.</desc>
  <defs>
    <marker id="tdt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="tdt-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="184" y1="56" x2="232" y2="86"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="184" y1="148" x2="232" y2="116"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="396" y1="86" x2="444" y2="56"/>
  <line class="ef-edge-accent" marker-end="url(#tdt-arr-acc)" x1="396" y1="116" x2="444" y2="148"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="604" y1="56" x2="640" y2="56"/>
  <line class="ef-edge-accent" marker-end="url(#tdt-arr-acc)" x1="604" y1="148" x2="640" y2="148"/>
  <rect class="ef-card" x="16" y="22" width="168" height="68" rx="8"/>
  <text class="ef-eyebrow" x="100" y="42" text-anchor="middle">1 · THE EARS</text>
  <text class="ef-title" x="100" y="62" text-anchor="middle">Audio Encoder</text>
  <text class="ef-mono" x="100" y="79" text-anchor="middle">Current slice f_t</text>
  <rect class="ef-card-link" x="16" y="114" width="168" height="68" rx="8"/>
  <text class="ef-eyebrow-link" x="100" y="134" text-anchor="middle">2 · THE MEMORY</text>
  <text class="ef-title" x="100" y="154" text-anchor="middle">Text Predictor</text>
  <text class="ef-mono" x="100" y="171" text-anchor="middle">Words so far g_u</text>
  <rect class="ef-card-accent" x="232" y="60" width="164" height="84" rx="8"/>
  <text class="ef-eyebrow-accent" x="314" y="82" text-anchor="middle">3 · SHARED THOUGHT</text>
  <text class="ef-title" x="314" y="104" text-anchor="middle">TDT Joint Layer</text>
  <text class="ef-mono" x="314" y="126" text-anchor="middle">Splits 2 questions</text>
  <rect class="ef-card" x="444" y="22" width="160" height="68" rx="8"/>
  <text class="ef-eyebrow" x="524" y="42" text-anchor="middle">4A · WHAT?</text>
  <text class="ef-title" x="524" y="62" text-anchor="middle">Token Head</text>
  <text class="ef-mono" x="524" y="79" text-anchor="middle">4,096 scores</text>
  <rect class="ef-card-accent" x="444" y="114" width="160" height="68" rx="8"/>
  <text class="ef-eyebrow-accent" x="524" y="134" text-anchor="middle">4B · HOW FAR?</text>
  <text class="ef-title" x="524" y="154" text-anchor="middle">Duration Head</text>
  <text class="ef-mono" x="524" y="171" text-anchor="middle">5 scores (0..4)</text>
  <rect class="ef-card" x="640" y="22" width="164" height="68" rx="8"/>
  <text class="ef-eyebrow" x="722" y="42" text-anchor="middle">IF &lt;BLANK&gt;</text>
  <text class="ef-title" x="722" y="62" text-anchor="middle">Jump d ≥ 1</text>
  <text class="ef-mono" x="722" y="79" text-anchor="middle">t += d (no text)</text>
  <rect class="ef-card-link" x="640" y="114" width="164" height="68" rx="8"/>
  <text class="ef-eyebrow-link" x="722" y="134" text-anchor="middle">IF REAL TOKEN</text>
  <text class="ef-title" x="722" y="154" text-anchor="middle">Emit + Jump d ≥ 0</text>
  <text class="ef-mono" x="722" y="171" text-anchor="middle">t += d, u += 1</text>
</svg>
<figcaption><strong>Figure 21.3 — Inside <code>TDTJointNetwork</code>:</strong> One shared hidden vector feeds two separate heads—for a <code>4,096</code>-token vocabulary and <code>5</code> durations (<code>0..4</code>), TDT predicts <code>4,096 + 5 = 4,101</code> scores instead of <code>4,096 × 5 = 20,480</code> combined pairs. This is a deliberate <em>factorization assumption</em> chosen for parameter efficiency.</figcaption>
</figure>

### 1.3 The One Golden Rule (Why Blanks Can Never Jump `0`)

On the decoding grid, moving **down** advances time in the audio recording (`t`), and moving **right** writes the next symbol of the transcript (`u`). Every move must make real forward progress:

<figure class="editorial-fig">
<svg viewBox="0 0 820 202" role="img" aria-labelledby="fig-ch21-rule-title fig-ch21-rule-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-rule-title">Legal vs Forbidden Transitions on the TDT Grid</title>
  <desc id="fig-ch21-rule-desc">Left panel shows valid non-blank token moves (d=0 right for rapid bursts, d=1 or d=2 diagonal to emit and skip frames). Right panel contrasts the forbidden blank d=0 self-loop (infinite freeze) with valid blank d>=1 downward jumps.</desc>
  <defs>
    <marker id="r21-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="r21-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="12" y="12" width="388" height="178" rx="8"/>
  <text class="ef-eyebrow-link" x="28" y="34">REAL TOKEN MOVES · d = 0, 1, 2, ... ALL ALLOWED</text>
  <circle cx="96" cy="76" r="8" class="ef-card-link"/>
  <text class="ef-mono" x="96" y="102" text-anchor="middle">(t, u)</text>
  <line class="ef-edge" marker-end="url(#r21-arr)" x1="106" y1="76" x2="226" y2="76"/>
  <circle cx="236" cy="76" r="6" class="ef-card"/>
  <text class="ef-mono" x="170" y="66" text-anchor="middle">d = 0 (fast burst)</text>
  <text class="ef-mono" x="296" y="80">(t, u+1)</text>
  <line class="ef-edge" marker-end="url(#r21-arr)" x1="104" y1="82" x2="228" y2="120"/>
  <circle cx="236" cy="122" r="6" class="ef-card"/>
  <text class="ef-mono" x="296" y="126">(t+1, u+1)</text>
  <line class="ef-edge-accent" marker-end="url(#r21-arr-acc)" x1="102" y1="84" x2="228" y2="160"/>
  <circle cx="236" cy="164" r="6" class="ef-card-accent"/>
  <text class="ef-eyebrow-accent" x="148" y="150" text-anchor="middle">d = 2 skip!</text>
  <text class="ef-mono" x="296" y="168">(t+2, u+1)</text>
  <rect class="ef-zone" x="420" y="12" width="388" height="178" rx="8"/>
  <text class="ef-eyebrow-accent" x="436" y="34">&lt;BLANK&gt; MOVES · d = 0 IS FORBIDDEN!</text>
  <circle cx="516" cy="82" r="8" class="ef-card-accent"/>
  <path class="ef-edge-accent" stroke-dasharray="4 3" d="M 522 76 C 556 44, 590 76, 526 84" marker-end="url(#r21-arr-acc)"/>
  <text class="ef-title" x="676" y="74" text-anchor="middle">✗ (Ø, d = 0) Loop Trap</text>
  <text class="ef-body" x="676" y="94" text-anchor="middle">No audio used, no text written!</text>
  <line class="ef-edge" marker-end="url(#r21-arr)" x1="516" y1="92" x2="516" y2="152"/>
  <circle cx="516" cy="162" r="6" class="ef-card-link"/>
  <text class="ef-title" x="676" y="138" text-anchor="middle">✓ (Ø, d ≥ 1) Safe Skip</text>
  <text class="ef-body" x="676" y="158" text-anchor="middle">Moves down to (t + d, u)</text>
</svg>
<figcaption><strong>Figure 21.4 — The Golden Rule of the TDT Grid:</strong> Emitting a real token with <code>d = 0</code> is allowed (it advances text <code>u → u+1</code> for rapid bursts inside one <code>40 ms</code> frame). Emitting <code>&lt;blank&gt;</code> with <code>d = 0</code> would stand still at <code>(t, u)</code> forever—so training omits those edges and greedy decoding masks <code>d = 0</code> on blanks.</figcaption>
</figure>

### 1.4 Real-World Use Cases & Choosing the Right Streaming Model

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Mobile &amp; Edge</div>
    <strong>On-Device Voice Keyboards</strong>
    Can lower decoder CPU/battery work when users pause between phrases, though the acoustic encoder still runs on every audio chunk.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Live Telephony</div>
    <strong>Multilingual Call Centers (EN/HI/TE)</strong>
    Useful on hesitation-heavy calls; tune `d_max` carefully per language so fast Hindi or Telugu syllables are never skipped over.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">High Throughput</div>
    <strong>Batch Meeting &amp; Podcast ASR</strong>
    Skipping long silent segments cuts total joint-network evaluations per hour; real GPU wall-clock gains depend on encoder vs. decoder cost share.
  </div>
</div>

| Your Goal | Best Choice | Why |
|---|---|---|
| Fast **live streaming ASR** where decoder steps dominate | **TDT** *(this chapter)* | Retains RNN-T's text-history network while reducing redundant joint-network steps. |
| Simplest baseline with tiny code footprint | **CTC** *(Ch. 4)* | No prediction network or duration head; straightforward frame-wise alignment. |
| Existing legacy pipeline already tuned on RNN-T | **RNN-T** *(Ch. 9)* | Drop-in compatibility (`TDT` with `d_max=0` matches RNN-T loss exactly). |
| **Offline batch transcription** + translation across languages | **Whisper** *(Ch. 5)* | Processes 30-second chunks offline with rich punctuation & prompt control. |

**Research Maturity:** <span class="tier-badge tier-established">Established</span> CTC &amp; RNN-T · <span class="tier-badge tier-established">Production-Adopted</span> TDT ([Xu et al., 2023](https://arxiv.org/abs/2304.06795)) · <span class="tier-badge tier-emerging">Emerging</span> Adaptive/confidence-calibrated multi-frame skipping &amp; unified speech-LLM transducers.

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to see the transition rules, verified PyTorch code, blank masking, and parameter sweeps?</strong> Switch to the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 2. Intermediate Path — Transition Rules, Code & Accuracy Checks

### 2.1 Exact Legal Transition Table

| Emission Type | Allowed Durations | Destination State | Why This Rule Exists |
|---|---|---|---|
| **Non-blank token $y_u$** ($u < U$) | **$d \in \{0, 1, \dots, D_{\max}\}$** | $(t + d,\; u + 1)$ (or exit if $t + d \ge T, u + 1 = U$) | $d = 0$ lets the model emit rapid token bursts inside one slice; $d \ge 1$ skips over the token's spoken length. |
| **Blank symbol $\varnothing$** | **$d \in \{1, \dots, D_{\max}\}$** (`d = 0` omitted!) | $(t + d,\; u)$ (or exit if $t + d \ge T, u = U$) | Allowing $(\varnothing, d=0)$ creates an infinite self-loop $(t, u) \to (t, u)$ consuming neither audio nor text. |
| **RNN-T Special Case ($D_{\max} = 0$)** | Token: $d = 0$; Blank: $d = 1$ | $(t, u+1)$ for token; $(t+1, u)$ for blank | Collapses `tdt_loss_from_scratch` mathematically onto classic RNN-T (`diff = 0.00e+00`). |

### 2.2 Try It in Python (Expected Output Verified)

Notice all three critical checks in this snippet: **(1)** factored vs. Cartesian parameter savings, **(2)** exact `d_max = 0` parity with `rnnt_loss_from_scratch`, and **(3)** how `d = 0` stays inside the duration `softmax` denominator during training even though `(blank, d=0)` is omitted from the transition graph.

```python
import torch
from speech_ai.phase2_asr.streaming import rnnt_loss_from_scratch
from speech_ai.phase6_frontier.tdt import TDTJointNetwork, tdt_loss_from_scratch

# 1. Factored vs Cartesian output head parameter counts (joint_dim=640, V=8192, d_max=4)
joint_dim, vocab_size, d_max = 640, 8192, 4
factored = (joint_dim + 1) * (vocab_size + d_max + 1)
cartesian = (joint_dim + 1) * (vocab_size * (d_max + 1))
print(f"Factored params:  {factored:,} ({factored * 4 / 1e6:.1f} MB FP32)")
print(f"Cartesian params: {cartesian:,} ({cartesian * 4 / 1e6:.1f} MB FP32)")
print(f"Size ratio:       {cartesian / factored:.3f}x smaller head")

# 2. Verify D_max=0 TDT collapses mathematically to classic RNN-T
torch.manual_seed(7)
B, T, U, V = 1, 5, 3, 8
enc = torch.randn(B, T, 16)
pred = torch.randn(B, U + 1, 16)
joint = TDTJointNetwork(enc_dim=16, pred_dim=16, joint_dim=12, vocab_size=V, d_max=0)
tok_logits, dur_logits = joint(enc, pred)
targets = torch.tensor([[1, 2, 3]])
t_lens, u_lens = torch.tensor([T]), torch.tensor([U])

l_tdt = tdt_loss_from_scratch(tok_logits, dur_logits, targets, t_lens, u_lens, blank_id=0, sigma=0.0)
l_rnnt = rnnt_loss_from_scratch(tok_logits, targets, t_lens, u_lens, blank_id=0)
print(f"D_max=0 -> L_TDT={l_tdt.item():.6f}, L_RNNT={l_rnnt.item():.6f}, diff={abs(l_tdt - l_rnnt).item():.2e}")

# 3. Blank d=0 stays in duration softmax denom even though (blank, d=0) is omitted from DAG
dur_probs = torch.softmax(torch.tensor([5.0, 0.0, 0.0]), dim=-1)
print(f"Blank dur probs (d=0,1,2): {[round(p, 4) for p in dur_probs.tolist()]} (DAG keeps d=1,2 -> mass={dur_probs[1:].sum().item():.4f})")
```

```output
Factored params:  5,254,277 (21.0 MB FP32)
Cartesian params: 26,255,360 (105.0 MB FP32)
Size ratio:       4.997x smaller head
D_max=0 -> L_TDT=16.219982, L_RNNT=16.219982, diff=0.00e+00
Blank dur probs (d=0,1,2): [0.9867, 0.0066, 0.0066] (DAG keeps d=1,2 -> mass=0.0133)
```

### 2.3 Full CLI Lab

Inspect the complete implementation in [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py) and run the bundled demo:

```bash
PYTHONPATH=src uv run python labs/part_06/chapter_21_tdt.py --demo
```

```output
D_max=0 |L_TDT - L_RNNT|     |  0.00e+00
D_max=0 Max Grad Diff        |  2.09e-07
3x3 Hand-Trace Loss (-log P) |    0.7498
Greedy Total Frames (T)      |        24
Greedy Joint Steps Taken     |        12
Frames Skipped               |        12
Speedup Ratio vs. RNN-T      |     2.83x
Decoded Tokens: [4, 6, 6, 1, 6, 1, 2, 2, 4, 2]
Durations:      [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
```

### 2.4 Parameter Exploration (`d_max` and `sigma`)

On the exact **10-frame synthetic clip from Figure 21.2** (`"a"` at frames `0..2`, silence at `3..6`, `"b"` at `7..9`):

| `d_max` Setting | Joint Calls | Frames Skipped | Joint-Step Ratio | Predicted Durations | Observation |
|---|---|---|---|---|---|
| **`d_max = 0`** | `12` | `0 / 10` | **`1.00×`** | `[0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1]` | Classic RNN-T: stopped on every single frame. |
| **`d_max = 2`** | `6` | `4 / 10` | **`2.00×`** | `[2, 2, 2, 1, 2, 1]` | Moderate jumps: halved joint-network calls. |
| **`d_max = 4`** | `3` | `7 / 10` | **`4.00×`** | `[3, 4, 3]` | Large jumps: finished in 3 joint-network checks. |

On a fixed random 12-frame batch with `d_max = 2`, sweeping the optional under-normalization constant `sigma` raised the negative log-likelihood slightly: `sigma = 0.00 → 10.1486`, `sigma = 0.02 → 10.2894`, `sigma = 0.05 → 10.5001`.

### 2.5 Tensor Shape Contract (`src/speech_ai/phase6_frontier/tdt.py`)

| Stage / Module | Input Shape | Output Shape | Key Mechanism |
|---|---|---|---|
| **Encoder & Predictor** | `enc [B, T, D_e]`, `tgt [B, U]` | `enc_out [B, T, D_e]`, `pred_out [B, U+1, D_p]` | Causal encoder + SOS-prepended `RNNTPredictor` (`Ch. 9`) |
| **`TDTJointNetwork`** | `enc_out`, `pred_out` | `token_logits [B, T, U+1, V]`, `dur_logits [B, T, U+1, D_max+1]` | Additive $\tanh$ fusion $\to$ factored token + duration heads |
| **`tdt_loss_from_scratch`** | Both logit tensors + lengths | Scalar NLL (`()` or `[B]`) | Log-space DAG DP omitting `(blank, d=0)` when `d_max >= 1` |
| **`tdt_greedy_decode`** | `enc_out [1, T, D_e]` | `TDTDecodeResult` | Slices `dur_logits[..., 1:]` on blank (`step_d = 1` if `d_max == 0`); `t += d, u += 1` on token |

### 2.6 Technical Accuracy Check — Common Misconceptions

| Claim / Trap | Oversimplification | Technically Precise Reality |
|---|---|---|
| **Token–Duration Independence** | "Tokens and durations are physically independent" | $P(v, d \mid t, u) = P_T \cdot P_D$ is a **modeling factorization assumption** chosen to shrink the output projection (`4.997×` smaller at `V=8192, D_max=4`), not a claim that real phonetic durations are independent of token identity. |
| **Blank `d = 0` Handling** | "Just ban `d = 0` in the decoder" | Must stay consistent in **both** places: **(a)** in training (`tdt_loss_from_scratch`), `d = 0` stays inside the `log_softmax(duration_logits)` denominator over `{0..D_max}` while `(blank, d=0)` edges are omitted from the DAG (so probability mass put on forbidden `(blank, d=0)` is naturally penalized!); **(b)** in greedy decoding (`tdt_greedy_decode`), `dur_logits[..., 1:]` is sliced so `step_d >= 1` when `d_max > 0` (`1` when `d_max == 0`). |
| **Speedup Ratio vs. Wall-Clock RTF** | "4× fewer steps = 4× faster ASR" | `TDTDecodeResult.speedup_ratio = (T + U) / steps_taken` counts **joint-network evaluations only**. Because the acoustic encoder (e.g., Conformer) still processes **100% of audio frames**, actual end-to-end wall-clock/RTF speedup is always *smaller* than the joint-step ratio and depends on hardware and encoder size. |
| **Accuracy & Savings Guarantees** | "TDT is universally more accurate and faster" | Neither is guaranteed universally. Gains depend on speaking rate, silence density, language, and tuning `d_max` (and $\sigma$). Aggressive jumps on fast speakers or rapid Hindi/Telugu consonant clusters can skip short syllables and degrade `CER`/`WER`. |
| **Toy vs. Paper Benchmarks** | "Section 2.4 proves real-world speedup" | Our `2.83×` / `4.00×` numbers are **measured on synthetic toy tensors** to verify the DP and decoder logic—not production WER/RTF benchmarks. See [Xu et al. (2023)](https://arxiv.org/abs/2304.06795) for large-scale empirical evaluations. |

### 2.7 Common Engineering Mistakes

1. **Forgetting to guard `max_symbols_per_step`:** Even when `(<blank>, d=0)` is blocked, noisy logits can occasionally repeat non-blank tokens with `d = 0`—always cap emissions per frame and force `t += 1` as a safety valve.
2. **Choosing `d_max` blindly across languages:** Start conservatively (e.g., `d_max = 4` at `40 ms` stride = max `160 ms` jump) and measure `CER`/`WER` separately for English, Hindi, and Telugu before raising it.
3. **Expecting encoder compute to shrink:** Duration skipping only bypasses decoder/joint evaluations; optimize encoder latency separately (e.g., causal chunking, quantization in Ch. 18).

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal factored probability equations, \(\sigma\) under-normalization proof, and the complete 3×3 numerical DP table?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 3. Advanced Path — Formal Math & Worked `3×3` DP Trace

### 3.1 Variable Dictionary & Factored Objective

| Symbol | Plain-English Meaning | Example Value |
|---|---|---|
| $t$ and $T$ | Current audio slice index and total slices in the clip | `t = 0..9` (`T = 10`) |
| $u$ and $U$ | Emitted non-blank token count so far and total target length | `u = 0..2` (`U = 2`) |
| $v$ | Candidate output symbol (letter, subword, or `<blank>`) | `'a'`, `'b'`, or `Ø` |
| $d$ and $D_{\max}$ | Frame jump length and maximum allowed jump | `d ∈ {0, 1, 2, 3, 4}` |
| $z_{t,u}$ | Shared joint representation fusing $f_t$ and $g_u$ | `[640]` floats |
| $P_T(v \mid t, u)$ | Token head distribution (factorized given $z_{t,u}$) | `0.80` for `'a'` |
| $P_D(d \mid t, u)$ | Duration head distribution over `{0..D_max}` | `0.70` for `d = 2` |
| $\sigma$ | Optional log-space under-normalization constant | `0.00` to `0.05` |

Under the factored conditional-independence modeling assumption given shared thought $z_{t,u}$:

$$
\begin{aligned}
P(v, d \mid t, u) &= P_T(v \mid t, u) \cdot P_D(d \mid t, u), \\
P_T &= \operatorname{softmax}(W_T z_{t,u}), \\
P_D &= \operatorname{softmax}(W_D z_{t,u})
\end{aligned}
$$

<details class="quiz-answer">
<summary>Formal Detail — Under-Normalization Penalty \(\sigma\) &amp; Valid Probability Sum</summary>
<div class="quiz-answer-body">
<p>In log space with under-normalization constant \(\sigma \ge 0\) (<a href="https://arxiv.org/abs/2304.06795">Xu et al., 2023</a>):</p>
\[\begin{aligned}
\log P'_T(v \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_T(t,u)\bigr)_v - \sigma, \\
\log P_D(d \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_D(t,u)\bigr)_d
\end{aligned}\]
<p>Setting small \(\sigma \in [0.02, 0.05]\) subtracts \(\sigma\) from <em>every</em> transition along a path of length \(L\), producing a total log-penalty of \(-L\sigma\). Longer step-by-step blank chains pay larger cumulative penalties than multi-frame jumps (\(d \ge 2\)), nudging training toward frame skipping—though overly large \(\sigma\) can hurt calibration and emit premature skips.</p>
<p>Because <code>d = 0</code> remains inside <code>log_softmax(duration_logits)</code> while \((\varnothing, d=0)\) transitions are omitted from the DAG (and overshoot edges terminate cleanly at \(t + d \ge T\)), outgoing transition probability from every active cell \((t, u)\) is bounded by \(1 - P_T(\varnothing \mid t, u)\, P_D(0 \mid t, u) \le 1\). Total probability across all valid terminating alignments therefore stays \(\le 1\) (\(\mathcal{L}_{\text{TDT}} \ge 0\)) with zero cyclic edges.</p>
</div>
</details>

### 3.2 Worked Numerical Hand-Trace: `3 × 3` Frame-Skipping TDT DP Lattice

Hand-compute [`tdt_loss_from_scratch`](../../src/speech_ai/phase6_frontier/tdt.py) on a tiny $T = 3$ frame (`t = 0, 1, 2`), $U = 2$ target `['a', 'b']` (`tgt = [1, 2]`, `blank_id = 0`), $D_{\max} = 2$ ($\mathcal{D} = \{0, 1, 2\}$), $\sigma = 0.0$ lattice:

- **Acoustic Cue at `t = 0, u = 0`:** $P_T = [0.1_{\varnothing}, 0.8_a, 0.1_b]$, $P_D = [0.1_0, 0.2_1, 0.7_2]$. Transition `('a', d=2)` has weight $0.8 \times 0.7 = \mathbf{0.5600}$ ($\log = -0.5798$), jumping straight across `t = 1` into `(2, 1)`.
- **At `(0, 1)`:** $P_T = [0.5, 0.1, 0.4]$, $P_D = [0.2, 0.5, 0.3]$.
- **At `(2, 1)`:** $P_T = [0.1_{\varnothing}, 0.1_a, 0.8_b]$, $P_D = [0.2_0, 0.6_1, 0.2_2]$. Exit transition `('b', d=1)` has weight $0.8 \times 0.6 = \mathbf{0.4800}$ ($\log = -0.7340$).
- **All other `(t, u)` background cells:** $P_T = [0.5_{\varnothing}, 0.25_a, 0.25_b]$, $P_D = [0.2_0, 0.5_1, 0.3_2]$.

| Cell `(t, u)` | All Valid Incoming Paths (Non-blank `d >= 0`, Blank `d >= 1`) | Exact $\exp(\alpha)$ | Log $\alpha(t, u)$ |
|---|---|---|---|
| **`(0, 0)`** | Start state | `1.0000` | `0.0000` |
| **`(0, 1)`** | From `(0,0)` via `('a', d=0)`: $1.0 \times (0.8 \times 0.1)$ | `0.0800` | `-2.5257` |
| **`(0, 2)`** | From `(0,1)` via `('b', d=0)`: $0.08 \times (0.4 \times 0.2)$ | `0.0064` | `-5.0515` |
| **`(1, 0)`** | From `(0,0)` via `(Ø, d=1)`: $1.0 \times (0.1 \times 0.2)$ (`d=0` blank omitted!) | `0.0200` | `-3.9120` |
| **`(1, 1)`** | `(0,0)` via `('a', d=1)` (`0.1600`) + `(0,1)` via `(Ø, d=1)` (`0.0200`) + `(1,0)` via `('a', d=0)` (`0.0010`) | `0.1810` | `-1.7093` |
| **`(1, 2)`** | `(0,1)` via `('b', d=1)` (`0.0160`) + `(0,2)` via `(Ø, d=1)` (`0.0016`) + `(1,1)` via `('b', d=0)` (`0.0090`) | `0.0266` | `-3.6250` |
| **`(2, 0)`** | `(0,0)` via `(Ø, d=2)` (`0.0700`) + `(1,0)` via `(Ø, d=1)` (`0.0050`) | `0.0750` | `-2.5903` |
| **`(2, 1)`** | `(0,0)` via `('a', d=2)` (**`0.5600`**!) + `(1,1)` blank `d=1` (`0.0452`) + `(0,1)` blank `d=2` (`0.0120`) + others (`0.0062`) | **`0.6235`** | `-0.4724` |
| **`(2, 2)`** | `(2,1)` via `('b', d=0)` (`0.0998`) + `(1,1)` via `('b', d=1)` (`0.0226`) + `(0,1)` via `('b', d=2)` (`0.0096`) + `(1,2)` (`0.0067`) + `(0,2)` (`0.0010`) | `0.1396` | `-1.9689` |

**Terminal Accumulation at `(T=3, U=2)`:** Summing every valid exit where $t + d \ge 3$ reaches `u = 2`:
- Direct frame-skip exit `(2, 1) --('b', d=1)--> (3, 2)`: $0.6235 \times 0.4800 = \mathbf{0.2993}$ (`log = -1.2064`)
- Multi-frame exit `(2, 1) --('b', d=2)--> (>=3, 2)`: $0.6235 \times (0.8 \times 0.2) = \mathbf{0.0998}$
- Terminal blanks from `(2, 2)`: $(d=1 \to 0.0349) + (d=2 \to 0.0209) = \mathbf{0.0558}$
- Early `d=2` exits from `t = 1`: `(1,1)` token `'b'` `d=2` (`0.0136`) + `(1,2)` blank `d=2` (`0.0040`) = `0.0176`
- **Total alignment probability:** $P(y \mid x) = 0.2993 + 0.0998 + 0.0558 + 0.0176 = \mathbf{0.4725} \implies \mathcal{L}_{\text{TDT}} = -\ln(0.4725) = \mathbf{0.7498}$!

<details class="quiz-answer">
<summary>Greedy Joint-Step Check on That Exact 3-Frame Lattice</summary>
<div class="quiz-answer-body">
<p>Follow <code>tdt_greedy_decode</code> across the very same <code>3</code> frames:</p>
<ol>
<li>At <code>t = 0</code>: predicts <code>('a', d=2)</code>. Emits <code>'a'</code> and advances straight to <code>t = 2</code> (skipping <code>t = 1</code>).</li>
<li>At <code>t = 2</code>: predicts <code>('b', d=1)</code>. Emits <code>'b'</code> and advances <code>t = 3 &gt;= T</code> &rarr; <strong>Done!</strong></li>
</ol>
<p>Joint-network evaluations: <strong>2 steps</strong> instead of RNN-T's <code>T + U = 5</code> calls (a <strong>2.50&times; joint-step reduction</strong>; remember the encoder still processes all 3 frames!).</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>TDT (Token-and-Duration Transducer)</dt><dd>Streaming transducer predicting both an output symbol and a multi-frame time skip <code>d ∈ {0..D_max}</code>.</dd></div>
  <div class="glossary-card"><dt>Factored Heads</dt><dd>Separate token (<code>W_T</code>) and duration (<code>W_D</code>) linear layers assuming <code>P(v,d) = P_T · P_D</code> given joint vector <code>z</code>.</dd></div>
  <div class="glossary-card"><dt>Blank Self-Loop Trap</dt><dd>Forbidden <code>(&lt;blank&gt;, d=0)</code> transition that advances neither time <code>t</code> nor text index <code>u</code>.</dd></div>
  <div class="glossary-card"><dt>Under-Normalization (σ)</dt><dd>Small constant subtracted from token log-probs per step, nudging paths toward fewer, larger jumps.</dd></div>
  <div class="glossary-card"><dt>Joint-Step Ratio</dt><dd><code>(T + U) / steps_taken</code>; measures decoder evaluations saved, <em>not</em> full encoder + decoder wall-clock RTF.</dd></div>
  <div class="glossary-card"><dt>RNN-T Limit (d_max = 0)</dt><dd>Special case where non-blanks step <code>d=0</code> and blanks step <code>d=1</code>, recovering classic RNN-T exactly.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Explain Without Equations:** In 3 plain sentences, tell a non-technical friend why TDT makes fewer decoder checks than RNN-T during pauses—and why it still doesn't skip the acoustic encoder.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Parameter Experiment (`d_max`):** Modify `labs/part_06/chapter_21_tdt.py` (or the snippet in Section 2.2) to compare `d_max = 0, 1, 2, 4, 6`. Tabulate `steps_taken`, `frames_skipped`, and `speedup_ratio`—where do diminishing returns begin?
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Loop Guard Test (`d = 0` Safety):** Feed degenerate logits forcing a non-blank token with `dur = 0` at every step; confirm `max_symbols_per_step` forces forward progress cleanly instead of hanging.
4. <span class="tier-badge tier-advanced">Advanced</span> **Exact Parity & `sigma` Ablation:** Instantiate `TDTJointNetwork(..., d_max=0)`, copy `token_logits` into `rnnt_loss_from_scratch`, verify `|L_TDT - L_RNNT| < 1e-6` and matching gradients. Then train a tiny aligner for `30` steps with `sigma = 0.0` vs. `sigma = 0.05` and inspect how average predicted blank duration shifts.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can classic RNN-T spend a large share of decoding evaluations running its Joint Network on `<blank>` transitions?  
   **A:** Every encoder frame (`20–40 ms`) advances `t` by only `1` per `<blank>`, so across long vowels, pauses, and silence frames the Joint Network runs once per frame solely to advance `t` without changing text state `g_u`.
2. **Q:** Why does `TDTJointNetwork` use two separate output heads ($W_T$ and $W_D$) instead of one Cartesian head of size $|\mathcal{V}| \times (D_{\max}+1)$?  
   **A:** Using the conditional-independence factorization assumption $P(v, d \mid t, u) = P_T(v \mid t, u) P_D(d \mid t, u)$ shrinks output projection size from $|\mathcal{V}| (D_{\max}+1)$ to $|\mathcal{V}| + (D_{\max}+1)$—a design trade-off for parameter and memory efficiency, not literal physical independence.
3. **Q:** Why MUST `<blank>` transitions disallow duration `d = 0` in **both** TDT training and decoding?  
   **A:** Transition `(t, u) --(blank, d=0)--> (t, u)` advances neither `t` nor `u`, creating an infinite self-loop. Training omits `(blank, d=0)` from the DAG (while keeping `d = 0` in the softmax denominator to penalize forbidden mass), and greedy decoding slices `dur_logits[..., 1:]` on blanks when `d_max > 0`.
4. **Q:** Why MUST non-blank token emissions KEEP `d = 0` allowed?  
   **A:** Subwords or rapid speech bursts can align more than one token to the same `40–80 ms` encoder step (`U > T` bursts); `d = 0` lets `TDTJointNetwork` emit multiple tokens within one frame before skipping forward.
5. **Q:** What happens mathematically to `tdt_loss_from_scratch` when `d_max = 0` and `sigma = 0.0`?  
   **A:** Non-blank emissions only have `d = 0` (`(t, u) -> (t, u+1)`), and blanks take `d = 1` (`(t, u) -> (t+1, u)` with `log P_D(0) = 0`), reducing the lattice recurrence and gradients identically to classic RNN-T.
6. **Q:** What is the purpose—and risk—of logit under-normalization $\sigma$ in TDT training?  
   **A:** Subtracting $\sigma > 0$ from every step's log-probability penalizes paths proportional to total step count $L$, nudging the model toward multi-frame jumps (`d >= 2`). Setting $\sigma$ too large can harm calibration and cause overly aggressive skips that miss short tokens.
7. **Q:** Why does `tdt_greedy_decode` immediately `break` out of its inner token loop when an emitted non-blank has `d >= 1`, even below `max_symbols_per_step`?  
   **A:** A duration $d \ge 1$ physically moves the active acoustic encoder position from $t$ to $t + d$, so further tokens read against the old frame vector $f_t$ would be stale and mis-timed.
8. **Q:** Why is `speedup_ratio = (T + U) / steps_taken` **not** the same as end-to-end ASR wall-clock speedup?  
   **A:** It measures only the reduction in **joint-network/decoder evaluations**. The acoustic encoder still runs over 100% of audio frames, so end-to-end latency/RTF savings are always bounded by how much of total runtime the decoder actually consumes.
9. **Q:** *(Calculation — Joint-Network Step Ratio)* Suppose a `3.0 s` speech clip yields `T = 75` Conformer frames (`40 ms` stride) and `U = 15` target tokens. If TDT takes `15` token steps and `5` blank jumps to cover the `75` frames, compute exact joint-network evaluations vs. RNN-T and the **joint-step ratio**.  
   **A:** RNN-T performs $75 + 15 = \mathbf{90}$ joint-network evaluations. TDT performs only $15 + 5 = \mathbf{20}$, giving a $\frac{90}{20} = \mathbf{4.5\times}$ reduction in *joint-network calls* (actual wall-clock speedup will be smaller once encoder time is included).
10. **Q:** *(Calculation — Factored vs. Cartesian Joint Output Parameter Count)* Compute output projection parameters (weights + bias, with `joint_dim = 640`, $|\mathcal{V}| = 8{,}192$, $D_{\max} = 4$) for factored `TDTJointNetwork` vs. a naive Cartesian `|V| × (D_max + 1)` head.  
    **A:** Factored TDT has $(640 + 1) \times (8{,}192 + 5) = 641 \times 8{,}197 = \mathbf{5{,}254{,}277}$ output parameters (`~21.0 MB` FP32). Naive Cartesian outputs $(640 + 1) \times (8{,}192 \times 5) = 641 \times 40{,}960 = \mathbf{26{,}255{,}360}$ parameters (`~105.0 MB`)—a **`4.997×`** smaller output projection!

---

> **Chapter Summary & Key Takeaways:**
> - **Why TDT exists:** Classic RNN-T checks the joint network once per frame even during steady vowels and pauses.
> - **The core trick:** Factor predictions into a token head and a duration head (`P_T · P_D` assumption) so the decoder decides both *what* it heard and *how far* to jump.
> - **The golden rule:** Real tokens may take `d = 0`, while `<blank>` must always take `d >= 1`—enforced consistently in *both* training loss (omitted from DAG while `d = 0` stays in softmax denominator) and greedy decoding (`dur_logits[..., 1:]` masked).
> - **Honest engineering expectations:** `speedup_ratio` counts decoder steps only (encoder compute stays unchanged), and accuracy/speedup trade-offs depend on speaking rate, language, and tuning `d_max` and `sigma`.
> - **Where to go next:** In Chapter 22 we switch from recognition to **modern speech generation**, exploring CosyVoice ($S^3$) and MaskGCT.

## 7. Further Reading & Verified Research Sources

**Companion Textbook Code & Diagrams (Beginner–Intermediate):**
- [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py) — Factored `TDTJointNetwork`, log-space DP loss, and masked greedy decoder
- [`diagrams/09-tdt.html`](../../diagrams/09-tdt.html) — Visual Atlas architecture diagram of the TDT pipeline

**Primary Research Papers (Advanced):**
- [Xu et al. (2023) — Efficient Sequence Transduction by Jointly Predicting Tokens and Durations (TDT)](https://arxiv.org/abs/2304.06795) (`xu-tdt-2023`)
- [Graves (2012) — Sequence Transduction with Recurrent Neural Networks (RNN-T)](https://arxiv.org/abs/1211.3711) (`graves-rnnt-2012`)
- [Gulati et al. (2020) — Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) (`conformer-2020`)
