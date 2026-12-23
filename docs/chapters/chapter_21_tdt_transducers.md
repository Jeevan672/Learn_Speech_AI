# Chapter 21 — Token-and-Duration Transducers (TDT): Frame-Skipping Streaming ASR

> **Chapter Goal:** Understand *why* modern streaming speech recognizers wasted most of their effort stepping through silence one frame at a time, how **Token-and-Duration Transducers (TDT)** skip straight over steady vowels and pauses safely, when to choose TDT over CTC, RNN-T, or Whisper in real products, and how to build and test `TDTJointNetwork` in Python (`labs/part_06/chapter_21_tdt.py`).  
> **Code Module:** [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py)  
> **Architecture Diagram:** [`diagrams/09-tdt.html`](../../diagrams/09-tdt.html)  
> **Interactive Notebook:** [`notebooks/06_frontier_speech_llms.ipynb`](../../notebooks/06_frontier_speech_llms.ipynb)

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. **Explain in your own words** why classic streaming speech recognizers waste most of their work on repeated sounds and pauses.
2. **Trace the evolution** from CTC (`2006`) to RNN-T (`2012`) to TDT (`2023`) using visual diagrams—and tell which problem each generation solved.
3. **Read and verify** both rules of the TDT transition grid—especially why silence (`<blank>`) must never stay stuck at step `0`.
4. **Understand the intuition behind TDT's math** (with every symbol defined in plain English), plus explore the optional worked `3×3` calculation table whenever you want full rigor.
5. **Run a reproducible Python experiment** comparing `d_max = 0, 2, 4`, and recognize when TDT is the right (or wrong) choice for real-world products.

> **A Real-World Moment:**
> Imagine sitting in a noisy railway station or calling a bank helpline with **live captions** running on your phone. Someone says: *"Your train... hmmm... arrives at... platforrrrrm four."* Over 8 seconds, maybe 8 words are spoken—yet there are long pauses, hesitation hums, and stretched vowels in between.
>
> Behind the scenes, an older streaming recognizer checks its neural decoder **every 40 milliseconds**—asking 200 times in a row: *"Did a new letter start yet? Nope. Yet? Nope. Yet? Nope."* On a phone, that burns battery and adds lag. On a cloud server handling 50,000 calls a minute, that wastes real GPU money answering *"nothing new"* over and over.

> **In Plain English (No Math Needed):**
> Think of TDT as upgrading an impatient helper into a **smart listener**:
> - **Old helper (RNN-T):** Taps your shoulder every single beat to ask *"new letter yet?"* — even while you're holding *"aaaah"* or taking a breath.
> - **New helper (TDT):** Answers **two quick questions in one glance**: **(1) What did you hear?** and **(2) How many beats can we jump ahead before checking again?**
> - **Why it matters:** By jumping straight across steady vowels and quiet pauses, TDT stays just as accurate on live speech while cutting redundant decoder work dramatically—saving battery, latency, and server cost.

---

## 1. Why Does This Problem Matter? (The Evolution of Streaming ASR)

To understand why TDT was invented in 2023, it helps to meet its two grandparents first. Every generation kept what worked from the previous one and removed one frustrating bottleneck.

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
<figcaption><strong>Figure 21.1 — Three Generations of Streaming Speech Recognition:</strong> CTC introduced blank-based alignment without a text memory; RNN-T added a text memory for better accuracy; TDT kept that accuracy and added multi-frame duration jumps to cut redundant work.</figcaption>
</figure>

Here is the everyday bottleneck TDT solves. Suppose a speaker records a **4-second sentence** that turns into **100 tiny audio slices** (each slice is `40 ms` long) containing just **12 word pieces**.

With classic **RNN-T**, the decoder advances time by only **1 slice at a time**. Even if a speaker stretches out an *"aaaah"* for 10 slices or pauses quietly for 15 slices, RNN-T still runs its decoder again on every single one of those 100 slices, plus 12 more times to actually print the word pieces—**112 decoder calls** to write 12 pieces!

That is like flipping through a picture book where 88 pages are blank, yet insisting on stopping to read *"still blank"* out loud on every single page.

---

## 2. Seeing the Difference: RNN-T vs. TDT on the Same Audio Clip

Before looking at any neural network or formula, compare RNN-T and TDT side-by-side on one tiny **10-frame audio clip**:

- Frames `0, 1, 2` contain the sound **`"a"`** (3 slices long).
- Frames `3, 4, 5, 6` are a **quiet pause** (4 slices long).
- Frames `7, 8, 9` contain the sound **`"b"`** (3 slices long).

Watch how many times each decoder has to stop and think:

<figure class="editorial-fig">
<svg viewBox="0 0 820 278" role="img" aria-labelledby="fig-ch21-tl-title fig-ch21-tl-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-tl-title">Before and After Timeline: RNN-T 12 Steps vs TDT 3 Jumps</title>
  <desc id="fig-ch21-tl-desc">Top row shows RNN-T visiting all 10 frames sequentially (12 total joint-network calls, 0 skipped). Bottom row shows TDT with d_max=4 emitting a and jumping 3 frames, skipping the 4-frame pause in one blank jump, and emitting b and jumping 3 frames (3 total calls, 7 of 10 frames skipped, 4.00x fewer calls).</desc>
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
  <text class="ef-body" x="28" y="254">Same exact transcript ["a", "b"], evaluated in just 3 smart steps (matching Section 5's Python run!).</text>
</svg>
<figcaption><strong>Figure 21.2 — Before vs. After on the Same 10-Frame Audio Clip:</strong> Classic RNN-T checks every single frame (<code>12</code> total joint-network calls). TDT emits <code>"a"</code> and jumps <code>3</code> frames, skips the <code>4</code>-frame pause with one blank jump, and emits <code>"b"</code> and exits—cutting joint-network calls from <code>12</code> down to <code>3</code>.</figcaption>
</figure>

Look at what happened: **both decoders produced the exact same transcript `["a", "b"]`**. Nothing about the spoken audio changed—TDT simply refused to waste work checking the 7 quiet or steady frames it already knew belonged to `"a"`, the pause, and `"b"`.

---

## 3. How TDT Works Step by Step

TDT is surprisingly simple under the hood. It uses the exact same three-part skeleton as RNN-T, with **one small split** at the end:

1. **The Acoustic Encoder ("The Ears"):** Reads incoming audio and produces one compact summary vector per `40 ms` audio slice (`Conformer` or similar encoder).
2. **The Prediction Network ("The Memory"):** Looks at the words or letters already written so far—just like a mini language model remembering *"after 'New', maybe 'York' or 'Delhi' is likely."*
3. **The Joint Network ("The Decision Maker"):** Combines what it hears right now with what it has already written into one shared summary thought.
4. **Two Parallel Output Heads (TDT's Big Trick!):** Instead of stuffing every `(token, duration)` pair into one gigantic table, TDT asks **two independent small questions** from that same shared thought:
   - **Token Head:** *"Which symbol did I hear right now?"* (a real letter/subword, or `<blank>` for silence/pause).
   - **Duration Head:** *"How many audio slices should I jump forward?"* (`0, 1, 2, ..., d_max`).
5. **Jump & Repeat:** Move the audio pointer forward by the predicted duration, update text memory *only* if a real token was emitted, and stop once the pointer passes the end of the clip.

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
<figcaption><strong>Figure 21.3 — Inside <code>TDTJointNetwork</code>:</strong> One shared layer feeds two tiny independent output heads—for a 4,096-token vocabulary and 5 durations (<code>0..4</code>), TDT predicts only <code>4,096 + 5 = 4,101</code> scores instead of <code>4,096 × 5 = 20,480</code> combined pairs (nearly <code>5×</code> smaller output layer!).</figcaption>
</figure>

### 3.1 The One Golden Rule (Why Blanks Can Never Jump `0`)

Think of yourself playing a board game with two axes: moving **down** advances time in the audio recording (`t`), and moving **right** writes the next letter of your transcript (`u`).

Every move must make real progress toward the finish line! Figure 21.4 shows the difference between **safe moves** and the **one forbidden trap**:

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
<figcaption><strong>Figure 21.4 — The Golden Rule of the TDT Grid:</strong> Emitting a real token with <code>d = 0</code> is totally fine (it advances text <code>u → u+1</code> to emit rapid consonant clusters or two short subwords inside one <code>40 ms</code> slice). Emitting <code>&lt;blank&gt;</code> with <code>d = 0</code> would keep you standing at the exact same spot <code>(t, u)</code> forever—so both training and decoding forbid it.</figcaption>
</figure>

| Emission Type | Allowed Durations | Destination State | Why This Rule Exists |
|---|---|---|---|
| **Non-blank token $y_u$** ($u < U$) | **$d \in \{0, 1, \dots, D_{\max}\}$** | $(t + d,\; u + 1)$ (or finish if $t + d \ge T, u + 1 = U$) | $d = 0$ lets the model output multiple rapid tokens inside one `40 ms` slice; $d \ge 1$ skips over the token's spoken length. |
| **Blank symbol $\varnothing$** | **$d \in \{1, \dots, D_{\max}\}$** (`d = 0` forbidden!) | $(t + d,\; u)$ (or finish if $t + d \ge T, u = U$) | Allowing $(\varnothing, d=0)$ creates an infinite self-loop $(t, u) \to (t, u)$ consuming neither audio time nor text. |
| **RNN-T Special Case ($D_{\max} = 0$)** | Token: $d = 0$; Blank: $d = 1$ | $(t, u+1)$ for token; $(t+1, u)$ for blank | Collapses TDT mathematically bit-for-bit onto classic RNN-T (`diff < 1e-6`). |

---

## 4. The Math Under the Hood (Intuition First + Variable Dictionary)

If you are reading in **Simple** mode, feel free to glance at the **Variable Dictionary** below and skip straight to Section 5's Python demo. Flip to **Full Math** (or click any button) whenever you want the exact equations.

First, every symbol in one plain-English table:

| Symbol | Plain-English Meaning | Example Value |
|---|---|---|
| $t$ and $T$ | Current audio slice index and total slices in the clip | `t = 0..9` (`T = 10`) |
| $u$ and $U$ | How many tokens we've written so far and total target tokens | `u = 0..2` (`U = 2`) |
| $v$ | A candidate output symbol (a letter, subword, or `<blank>`) | `'a'`, `'b'`, or `Ø` |
| $d$ and $D_{\max}$ | How many frames to jump forward, and the biggest allowed jump | `d ∈ {0, 1, 2, 3, 4}` |
| $z_{t,u}$ | The shared "thought vector" combining audio slice $t$ and text history $u$ | `[640]` numbers |
| $P_T(v \mid t, u)$ | Probability that symbol $v$ was spoken at `(t, u)` | `0.80` for `'a'` |
| $P_D(d \mid t, u)$ | Probability of skipping $d$ frames at `(t, u)` | `0.70` for `d = 2` |
| $\sigma$ | Tiny optional penalty encouraging bigger jumps instead of slow baby steps | `0.00` to `0.05` |

**Question the core equation answers:** *"How likely is it that the model emits symbol $v$ AND skips $d$ frames right now?"* Because TDT treats those two answers as conditionally independent given the shared thought $z_{t,u}$, you simply **multiply** the two probabilities:

$$
\begin{aligned}
P(v, d \mid t, u) &= P_T(v \mid t, u) \cdot P_D(d \mid t, u), \\
P_T &= \operatorname{softmax}(W_T z_{t,u}), \\
P_D &= \operatorname{softmax}(W_D z_{t,u})
\end{aligned}
$$

<details class="quiz-answer">
<summary>Optional Advanced Math — Why Tiny Penalty \(\sigma\) Nudges Bigger Jumps &amp; Keeps Probabilities Valid</summary>
<div class="quiz-answer-body">
<p>In log space with under-normalization constant \(\sigma \ge 0\) (<a href="https://arxiv.org/abs/2304.06795">Xu et al., 2023</a>):</p>
\[\begin{aligned}
\log P'_T(v \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_T(t,u)\bigr)_v - \sigma, \\
\log P_D(d \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_D(t,u)\bigr)_d
\end{aligned}\]
<p>Setting small \(\sigma \in [0.02, 0.05]\) subtracts \(\sigma\) from <em>every</em> step along a path of length \(L\), giving a total log-penalty of \(-L\sigma\). Longer step-by-step blank chains suffer larger cumulative penalties than single multi-frame jumps (\(d \ge 2\)), biasing gradient descent toward aggressive frame skipping without corrupting token calibration!</p>
<p>Furthermore, because excluding \((\varnothing, d=0)\) and terminating overshoot edges cleanly at \(t + d \ge T\) leaves total outgoing probability from every active cell \((t, u)\) strictly \(\le 1 - P_T(\varnothing \mid t, u) P_D(0 \mid t, u) \le 1\), total probability across all valid terminating alignments is guaranteed \(\le 1\) (\(\mathcal{L}_{\text{TDT}} \ge 0\)) with no cyclic edges.</p>
</div>
</details>

### 4.1 Worked Numerical Hand-Trace: `3 × 3` Frame-Skipping TDT DP Lattice

Let us hand-compute [`tdt_loss_from_scratch`](../../src/speech_ai/phase6_frontier/tdt.py) on a tiny $T = 3$ frame (`t = 0, 1, 2`), $U = 2$ target `['a', 'b']` (`tgt = [1, 2]`, `blank_id = 0`), $D_{\max} = 2$ ($\mathcal{D} = \{0, 1, 2\}$), $\sigma = 0.0$ lattice:

- **Acoustic Cue at `t = 0, u = 0`:** Model strongly hears `'a'` lasting **`2` frames**: $P_T = [0.1_{\varnothing}, 0.8_a, 0.1_b]$, $P_D = [0.1_0, 0.2_1, 0.7_2]$.
  Notice its token+duration transition weight for `('a', d=2)` is $0.8 \times 0.7 = \mathbf{0.5600}$ ($\log = -0.5798$), jumping directly across `t = 1` straight into `(2, 1)`!
- **At `(0, 1)`:** $P_T = [0.5, 0.1, 0.4]$, $P_D = [0.2, 0.5, 0.3]$.
- **At `(2, 1)`:** After skipping `t = 1`, model strongly hears final token `'b'` lasting **`1` frame** (`t = 2 -> 3 = T`): $P_T = [0.1_{\varnothing}, 0.1_a, 0.8_b]$, $P_D = [0.2_0, 0.6_1, 0.2_2]$. Transition weight for `('b', d=1)` exiting audio cleanly is $0.8 \times 0.6 = \mathbf{0.4800}$ ($\log = -0.7340$).
- **All other `(t, u)` background cells:** $P_T = [0.5_{\varnothing}, 0.25_a, 0.25_b]$, $P_D = [0.2_0, 0.5_1, 0.3_2]$.

Trace active probabilities $\exp(\alpha(t, u))$ in row-major DAG order (`t = 0, 1, 2`; `u = 0, 1, 2`):

| Cell `(t, u)` | All Valid Incoming Paths (Non-blank `d >= 0`, Blank `d >= 1`) | Exact $\exp(\alpha)$ | Log $\alpha(t, u)$ |
|---|---|---|---|
| **`(0, 0)`** | Start state | `1.0000` | `0.0000` |
| **`(0, 1)`** | From `(0,0)` via `('a', d=0)`: $1.0 \times (0.8 \times 0.1)$ | `0.0800` | `-2.5257` |
| **`(0, 2)`** | From `(0,1)` via `('b', d=0)`: $0.08 \times (0.4 \times 0.2)$ | `0.0064` | `-5.0515` |
| **`(1, 0)`** | From `(0,0)` via `(Ø, d=1)`: $1.0 \times (0.1 \times 0.2)$ (`d=0` blank forbidden!) | `0.0200` | `-3.9120` |
| **`(1, 1)`** | `(0,0)` via `('a', d=1)` (`0.1600`) + `(0,1)` via `(Ø, d=1)` (`0.0200`) + `(1,0)` via `('a', d=0)` (`0.0010`) | `0.1810` | `-1.7093` |
| **`(1, 2)`** | `(0,1)` via `('b', d=1)` (`0.0160`) + `(0,2)` via `(Ø, d=1)` (`0.0016`) + `(1,1)` via `('b', d=0)` (`0.0090`) | `0.0266` | `-3.6250` |
| **`(2, 0)`** | `(0,0)` via `(Ø, d=2)` (`0.0700`) + `(1,0)` via `(Ø, d=1)` (`0.0050`) | `0.0750` | `-2.5903` |
| **`(2, 1)`** | `(0,0)` via `('a', d=2)` (**`0.5600`**!) + `(1,1)` blank `d=1` (`0.0452`) + `(0,1)` blank `d=2` (`0.0120`) + others (`0.0062`) | **`0.6235`** | `-0.4724` |
| **`(2, 2)`** | `(2,1)` via `('b', d=0)` (`0.0998`) + `(1,1)` via `('b', d=1)` (`0.0226`) + `(0,1)` via `('b', d=2)` (`0.0096`) + `(1,2)` (`0.0067`) + `(0,2)` (`0.0010`) | `0.1396` | `-1.9689` |

**Terminal Accumulation at `(T=3, U=2)`:** Summing every valid exit where $t + d \ge 3$ reaches `u = 2`:
- Direct frame-skip exit `(2, 1) --('b', d=1)--> (3, 2)`: $0.6235 \times 0.4800 = \mathbf{0.2993}$ (`log = -1.2064`)
- Multi-frame exit `(2, 1) --('b', d=2)--> (>=3, 2)`: $0.6235 \times (0.8 \times 0.2) = \mathbf{0.0998}$
- Terminal blanks from `(2, 2)`: $(d=1 \to 0.0349)$ $+ (d=2 \to 0.0209)$ $= \mathbf{0.0558}$
- Early `d=2` exits from `t = 1`: `(1,1)` token `'b'` `d=2` (`0.0136`) + `(1,2)` blank `d=2` (`0.0040`) = `0.0176`
- **Total alignment probability:** $P(y \mid x)$ $= 0.2993 + 0.0998$ $+ 0.0558 + 0.0176$ $= \mathbf{0.4725}$ $\implies \mathcal{L}_{\text{TDT}}$ $= -\ln(0.4725)$ $= \mathbf{0.7498}$!

<details class="quiz-answer">
<summary>Greedy Inference Speedup Check on That Exact Example</summary>
<div class="quiz-answer-body">
<p>Follow <code>tdt_greedy_decode</code> across the very same <code>3</code> frames:</p>
<ol>
<li>At <code>t = 0</code>: predicts <code>('a', d=2)</code>. Emits <code>'a'</code>, advances time straight to <code>t = 0 + 2 = 2</code> (skipping <code>t = 1</code> cleanly!).</li>
<li>At <code>t = 2</code>: predicts <code>('b', d=1)</code>. Emits <code>'b'</code>, advances <code>t = 2 + 1 = 3 &gt;= T</code> &rarr; <strong>Done!</strong></li>
</ol>
<p>Joint network calls: <strong>2 steps</strong> instead of RNN-T's <code>T + U = 3 + 2 = 5</code> calls (a <strong>2.50&times; speedup</strong>)!</p>
</div>
</details>

---

## 5. Try It in Python & Explore What Happens When You Change Parameters

Inspect the full implementation in [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py) and run the bundled demo lab:

```bash
PYTHONPATH=src uv run python labs/part_06/chapter_21_tdt.py --demo
```

**Expected Output (actual measured output from this repository):**

```text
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

### Parameter Exploration: How `d_max` and `sigma` Change Behavior

Here is what actually happened when we ran `tdt_greedy_decode` on the exact **10-frame clip from Figure 21.2** (`"a"` at frames `0..2`, silence at `3..6`, `"b"` at `7..9`) across three values of `d_max`:

| `d_max` Setting | Steps Taken | Frames Skipped | Speedup vs. RNN-T | Predicted Durations | What Happened? |
|---|---|---|---|---|---|
| **`d_max = 0`** | `12` | `0 / 10` | **`1.00×`** | `[0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1]` | Classic RNN-T: stopped on every single frame! |
| **`d_max = 2`** | `6` | `4 / 10` | **`2.00×`** | `[2, 2, 2, 1, 2, 1]` | Moderate jumps: cut work in half! |
| **`d_max = 4`** | `3` | `7 / 10` | **`4.00×`** | `[3, 4, 3]` | Big jumps: finished in just 3 checks! |

And on a fixed random 12-frame batch with `d_max = 2`, sweeping `sigma` slightly raised the training loss penalty—pushing gradient descent away from long step-by-step blank chains:
- `sigma = 0.00` → TDT loss = **`10.1486`**
- `sigma = 0.02` → TDT loss = **`10.2894`**
- `sigma = 0.05` → TDT loss = **`10.5001`**

> **Try changing one line yourself:** Run the snippet in the lab with `d_max = 1` vs `d_max = 8`. Notice the real-world trade-off: bigger `d_max` lets the model jump further over long silences, **but** if it guesses too big a jump during fast speech, it can accidentally skip right over a short syllable!

### Tensor Shape Reference (`src/speech_ai/phase6_frontier/tdt.py`)

| Stage / Module | Input Shape | Output Shape | Key Mechanism |
|---|---|---|---|
| **Encoder & Predictor** | `enc [B, T, D_e]`, `tgt [B, U]` | `enc_out [B, T, D_e]`, `pred_out [B, U+1, D_p]` | Causal Conformer encoder + SOS-prepended `RNNTPredictor` (`Ch. 9`) |
| **`TDTJointNetwork`** | `enc_out`, `pred_out` | `token_logits [B, T, U+1, V]`, `dur_logits [B, T, U+1, D_max+1]` | Additive $\tanh$ fusion $\to$ parallel token + duration heads |
| **`tdt_loss_from_scratch`** | Both logit tensors + lengths | Scalar NLL (`()` or `[B]`) | Log-space DAG DP disallowing `(blank, d=0)` |
| **`tdt_greedy_decode`** | `enc_out [1, T, D_e]` | `TDTDecodeResult` | Blank duration strictly over `{1..D_max}` when `D_max > 0` (`1` when `D_max == 0`); `t += d, u += 1` on token |

---

## 6. Real-World Use Cases & When to Choose TDT

Where do engineers actually ship Token-and-Duration Transducers today?

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Mobile &amp; Edge</div>
    <strong>On-Device Voice Keyboards</strong>
    Fast dictation with lower CPU/battery drain because long pauses between spoken phrases are skipped in big leaps instead of firing the decoder 25 times a second.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Live Telephony</div>
    <strong>Multilingual Call Centers (EN/HI/TE)</strong>
    Handles natural hesitations, silence gaps, and caller thinking pauses smoothly while keeping live streaming transcripts responsive for agent-assist tools.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">High Throughput</div>
    <strong>Podcast &amp; Meeting Transcription</strong>
    When transcribing thousands of hours on GPUs, skipping silent segments and long vowels dramatically cuts total decoder evaluations per audio hour.
  </div>
</div>

### Decision Guide: When to Use TDT vs. Something Else

| Your Goal | Best Choice | Why |
|---|---|---|
| Fast, accurate **live streaming ASR** on mobile or cloud | **TDT** *(this chapter)* | Keeps RNN-T's grammar memory while cutting redundant frame evaluations. |
| Simplest, fastest baseline with tiny code footprint | **CTC** *(Ch. 4)* | No prediction network or duration head; very easy to debug and align words. |
| Existing legacy pipeline already tuned on RNN-T | **RNN-T** *(Ch. 9)* | Drop-in compatibility (`TDT` with `d_max=0` matches RNN-T math exactly). |
| **Offline batch transcription** + translation across 99 languages | **Whisper** *(Ch. 5)* | Processes 30-second chunks offline with rich punctuation & prompt control. |

---

## 7. Common Mistakes, Limitations & Research Maturity

**Research Maturity:**  
<span class="tier-badge tier-established">Established</span> **CTC & RNN-T** — battle-tested across billions of devices for over a decade.  
<span class="tier-badge tier-established">Production-Proven</span> **TDT ([Xu et al., 2023](https://arxiv.org/abs/2304.06795))** — already adopted in modern fast ASR families (e.g., streaming/long-form transducer checkpoints).  
<span class="tier-badge tier-emerging">Emerging Research</span> **Very aggressive skipping & unified audio-LLM transducers** — active research explores adaptive skipping rules, better confidence calibration across multi-frame jumps, and tighter integration with speech-LLMs.

### Common Mistakes to Watch Out For

1. **Forgetting to ban `(<blank>, d=0)` during decoding:** If training bans it but greedy decoding still picks `argmax` over `{0..d_max}` on blanks, your decoder can freeze in an infinite loop on silence. (Our `tdt_greedy_decode` strictly slices `dur_logits[..., 1:]` for blanks when `d_max > 0`.)
2. **Setting `d_max` way too high on fast speakers or Indic consonant clusters:** Short Hindi/Telugu syllables can change in `30–60 ms`—too large a skip hurts timing and word boundaries. Start conservatively (`d_max = 4` at `40 ms` stride = max `160 ms` jump) and measure `CER`/`WER` by language!
3. **Treating `max_symbols_per_step` as optional:** Even with clean training, a noisy clip can occasionally cause `d = 0` token loops—always cap symbols emitted per frame and force `t += 1` as a safety valve.
4. **Assuming duration skipping speeds up the encoder too:** Remember! TDT skips redundant **joint-network/decoder** steps. The acoustic encoder (Conformer) still processes the full audio clip once.

---

## 8. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Explain Without Equations:** In 3 simple sentences, explain to a non-technical friend why TDT is faster than RNN-T when someone speaks slowly with lots of pauses.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Parameter Experiment (`d_max`):** Modify `labs/part_06/chapter_21_tdt.py` (or the snippet in Section 5) to test `d_max = 0, 1, 2, 4, 6`. Plot or tabulate `steps_taken` and `frames_skipped`—where do diminishing returns begin?
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Guard Test (`d = 0` Loop Safety):** Feed degenerate logits forcing a non-blank token with `dur = 0` at every step; confirm `max_symbols_per_step` forces forward progress cleanly instead of hanging.
4. <span class="tier-badge tier-advanced">Advanced</span> **Exact Parity & `sigma` Ablation:** Instantiate `TDTJointNetwork(..., d_max=0)`, copy `token_logits` into `rnnt_loss_from_scratch`, verify `|L_TDT - L_RNNT| < 1e-6` and matching gradients. Then train a tiny aligner for `30` steps with `sigma = 0.0` vs. `sigma = 0.05` and inspect how average predicted duration shifts during silence.

---

## 9. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can RNN-T spend over `80%` of decoding compute running its Joint Network on `<blank>` transitions?  
   **A:** Every encoder frame (`20–40 ms`) advances `t` only by `1` per `<blank>`, so across long vowels, pauses, and silence frames the Joint Network executes once per frame solely to advance `t` without changing text state `g_u`.
2. **Q:** Why does TDT use two separate output heads ($W_T$ and $W_D$) instead of a joint Cartesian vocabulary of size $|\mathcal{V}| \times (D_{\max}+1)$?  
   **A:** Assuming conditional independence $P(v, d \mid t, u) = P_T(v \mid t, u) P_D(d \mid t, u)$ reduces output logit count and memory from $|\mathcal{V}| (D_{\max}+1)$ down to $|\mathcal{V}| + (D_{\max}+1)$ while keeping joint backpropagation exact.
3. **Q:** Why MUST `<blank>` transitions disallow duration `d = 0` in TDT training and decoding?  
   **A:** Transition `(t, u) --(blank, d=0)--> (t, u)` advances neither audio time `t` nor text index `u`, creating an infinite self-loop cycle that breaks the acyclic DP ordering and stalls greedy inference forever.
4. **Q:** Why MUST non-blank token emissions KEEP `d = 0` allowed?  
   **A:** Subwords or rapid speech bursts can align more than one token to the same `40–80 ms` encoder step (`U > T` bursts); `d = 0` lets `TDTJointNetwork` emit multiple tokens within one frame before skipping forward.
5. **Q:** What happens mathematically to `tdt_loss_from_scratch` when `d_max = 0` and `sigma = 0.0`?  
   **A:** Non-blank emissions only have `d = 0` (`(t, u) -> (t, u+1)`), and blanks take `d = 1` (`(t, u) -> (t+1, u)` with `log P_D(0) = 0`), reducing the lattice recurrence and gradients identically to classic RNN-T.
6. **Q:** What is the purpose of logit under-normalization $\sigma$ in TDT training?  
   **A:** Subtracting $\sigma > 0$ from every step's log-probability penalizes paths proportional to total step count $L$, nudging the model to prefer multi-frame jumps (`d >= 2`) over slow frame-by-frame blank stepping.
7. **Q:** Why does `tdt_greedy_decode` immediately `break` out of its inner token loop when an emitted non-blank has `d >= 1`, even below `max_symbols_per_step`?  
   **A:** A duration $d \ge 1$ physically moves the active acoustic encoder position from $t$ to $t + d$, so further tokens at the old vector $f_t$ would be stale and mis-timed.
8. **Q:** Compared to CTC (`Ch. 4`), what extra structural capability does TDT retain from RNN-T (`Ch. 9`)?  
   **A:** TDT keeps the autoregressive Prediction Network (`g_u`) conditioned on emitted non-blank token history `y_<u`, preserving language-model conditioning on top of frame-skipping speedups.
9. **Q:** *(Calculation — Multi-Step Joint Call Speedup)* Suppose a `3.0 s` speech utterance produces `T = 75` Conformer frames (`40 ms` stride) and `U = 15` target tokens. Under standard RNN-T vs. TDT emitting every token with average duration `d = 3` and skipping silent pauses in `d = 4` chunks (say `5` blank jumps totaling `20` frames plus `15` tokens covering `55` frames), compute exact joint-network evaluations and speedup ratio.  
   **A:** RNN-T requires $75 + 15 = \mathbf{90}$ joint evaluations (`1` per frame advance + `1` per emitted token). TDT evaluates the Joint Network only $15 + 5 = \mathbf{20}$ times, yielding a $\frac{90}{20} = \mathbf{4.5\times}$ reduction in joint-network calls!
10. **Q:** *(Calculation — Factored vs. Cartesian Joint Output Parameter Count)* Compute output projection parameters (weights + bias, with `joint_dim = 640`, $|\mathcal{V}| = 8{,}192$, $D_{\max} = 4$) for factored `TDTJointNetwork` vs. a naive Cartesian `|V| × (D_max + 1)` head.  
    **A:** Factored TDT has $(640 + 1)$ $\times (8{,}192 + 5)$ $= 641 \times 8{,}197$ $= \mathbf{5{,}254{,}277}$ output parameters (`~21.0 MB` FP32). Naive Cartesian outputs $(640 + 1)$ $\times (8{,}192 \times 5)$ $= 641 \times 40{,}960$ $= \mathbf{26{,}255{,}360}$ parameters (`~105.0 MB`)—saving **`4.997×`** memory and final linear FLOPs per `[B, T, U+1]` lattice evaluation!

---

> **Chapter Summary & Key Takeaways:**
> - **Why TDT exists:** Classic RNN-T wastes most of its decoder calls stepping one frame at a time through steady vowels and pauses.
> - **The core trick:** Predict *what token* you heard and *how many frames to jump* using two small independent heads instead of one giant combined table.
> - **The golden rule:** Real tokens may jump `d = 0` (to burst multiple letters in one slice), while `<blank>` must always jump `d >= 1` (to prevent infinite loops).
> - **Practical takeaway:** Setting `d_max = 0` recovers classic RNN-T exactly; picking a moderate `d_max` (like `4`) cuts joint-network work dramatically on mobile keyboards, live call centers, and batch transcription pipelines.
> - **Where to go next:** In Chapter 22 we flip from speech recognition to **modern speech generation**, seeing how CosyVoice and MaskGCT decouple *what is said* from *who is speaking*.

## 10. Verified Primary Sources

- [Xu et al. (2023) — Efficient Sequence Transduction by Jointly Predicting Tokens and Durations (TDT)](https://arxiv.org/abs/2304.06795) (`xu-tdt-2023`)
- [Graves (2012) — Sequence Transduction with Recurrent Neural Networks (RNN-T)](https://arxiv.org/abs/1211.3711) (`graves-rnnt-2012`)
- [Gulati et al. (2020) — Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) (`conformer-2020`)
