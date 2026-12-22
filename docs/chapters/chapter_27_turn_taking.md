# Chapter 27 — Turn-Taking, Semantic Endpointing & Barge-In State Machines

> **Chapter Goal:** Move beyond naive silence-timeout VAD (`Ch. 3`) into **human-like conversational timing**—building a causal **Voice Activity Projection (`VAP`)** predictor ([Ekstedt & Skantze, 2022](https://arxiv.org/abs/2205.09812)), an explicit **7-state barge-in & backchannel state machine** with monotonic `turn_id` stale-chunk dropping, and a **speculative parallel tool scheduler** (`labs/part_08/chapter_27_turn_taking.py`).  
> **Code Module:** [`src/speech_ai/phase8_agents/turn_taking.py`](../../src/speech_ai/phase8_agents/turn_taking.py)

---

## Learning Objectives

By the end of Chapter 27, you can engineer responsive conversational timing for live voice agents:

1. Explain why fixed energy-VAD silence timers (`500 ms`) both **cut off hesitant speakers mid-sentence** and **feel sluggish on crisp yes/no answers**.
2. Build a causal **Voice Activity Projection (`VoiceActivityProjector`)** predicting future dual-speaker voice activity across `4` lookahead horizons (`0–2000 ms`) with exact `0.0` future leakage.
3. Implement an event-driven **`TurnTakingStateMachine`** separating short **backchannels** (`"mm-hmm"`, `<= 250 ms`) from true **barge-in interruptions** (`>= 300 ms`) using monotonic `turn_id` cancellation epochs.
4. Quantify how **speculative parallel tool execution + filler acknowledgement** (`SpeculativeToolScheduler`) slashes perceived tool-call TTFB by **`550 ms`**.

> **In Plain English (No Math Needed):**
> Nothing feels more robotic than an assistant that cuts you off when you pause to think — or keeps blabbering after you interrupt! Good **turn-taking** relies on two simple ideas:
> - **Voice Activity Projection (VAP):** Instead of guessing only *"is it silent right now?"*, predict whether the person is *about to finish* or just pausing mid-thought (like watching a conversation partner breathe in).
> - **Backchannel vs. Barge-In:** Short nods like *"uh-huh"* or *"haan"* mean *"keep talking"*; real interruptions cancel the old reply instantly using a **turn ID** so stale audio never leaks out late.

---

## 1. Beyond Basic VAD: Hold vs. Yield Turn-Taking

In natural conversation, median human turn-gap latency sits around `200–300 ms`—faster than a naive `700 ms` silence VAD can even decide the user finished! Worse, syntactic/prosodic cues distinguish two completely different `400 ms` silences:
- **Hold Pause (`low p_eot`):** *"I want to book a flight to... [400 ms silence]"* — rising/flat level pitch + incomplete syntax signals the user **still holds the floor**. Interrupting here is infuriating!
- **Turn Yield (`high p_eot`):** *"What's the weather in Hyderabad today? [300 ms silence]"* — falling/interrogative pitch + complete clause signals **agent turn immediately**!

**Voice Activity Projection (VAP)** ([Ekstedt & Skantze, 2022](https://arxiv.org/abs/2205.09812)) and generative spoken-dialogue models ([dGSLM, Nguyen et al., 2022](https://arxiv.org/abs/2203.16502)) predict *who will speak over future time bins* directly from causal dual-channel context:

<figure class="editorial-fig">
<svg viewBox="0 0 820 206" role="img" aria-labelledby="fig-ch27-fsm-title fig-ch27-fsm-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch27-fsm-title">Event-Driven Turn-Taking, Backchannel &amp; Barge-In State Machine</title>
  <desc id="fig-ch27-fsm-desc">Seven-state conversational FSM showing IDLE to USER_SPEAKING to HOLD_PAUSE gated by VAP p_eot, committing ENDPOINT_COMMIT to AGENT_THINKING and AGENT_SPEAKING, ignoring short backchannels while cancelling stale turn_id chunks on sustained barge-in.</desc>
  <defs>
    <marker id="v27-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="v27-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#v27-arr)" x1="120" y1="62" x2="156" y2="62"/>
  <line class="ef-edge" marker-end="url(#v27-arr)" x1="304" y1="62" x2="340" y2="62"/>
  <line class="ef-edge-accent" marker-end="url(#v27-arr-acc)" x1="484" y1="62" x2="520" y2="62"/>
  <line class="ef-edge" marker-end="url(#v27-arr)" x1="674" y1="62" x2="704" y2="62"/>
  <path class="ef-edge" marker-end="url(#v27-arr)" d="M 412 94 Q 320 128 230 94"/>
  <path class="ef-edge-accent" marker-end="url(#v27-arr-acc)" d="M 744 96 L 744 150 L 580 150"/>
  <path class="ef-edge-accent" marker-end="url(#v27-arr-acc)" d="M 400 150 L 230 150 L 230 94"/>
  <rect class="ef-card" x="16" y="32" width="104" height="60" rx="8"/>
  <text class="ef-title" x="68" y="67" text-anchor="middle">IDLE</text>
  <rect class="ef-card-link" x="156" y="32" width="148" height="60" rx="8"/>
  <text class="ef-title" x="230" y="58" text-anchor="middle">USER_SPEAKING</text>
  <text class="ef-mono" x="230" y="76" text-anchor="middle">turn_id++</text>
  <rect class="ef-card" x="340" y="32" width="144" height="60" rx="8"/>
  <text class="ef-title" x="412" y="58" text-anchor="middle">HOLD_PAUSE</text>
  <text class="ef-mono" x="412" y="76" text-anchor="middle">VAP p_eot gate</text>
  <rect class="ef-card-accent" x="520" y="32" width="154" height="60" rx="8"/>
  <text class="ef-title" x="597" y="58" text-anchor="middle">ENDPOINT_COMMIT</text>
  <text class="ef-mono" x="597" y="76" text-anchor="middle">-&gt; THINKING</text>
  <rect class="ef-card-link" x="704" y="32" width="100" height="60" rx="8"/>
  <text class="ef-title" x="754" y="58" text-anchor="middle">AGENT</text>
  <text class="ef-mono" x="754" y="76" text-anchor="middle">SPEAKING</text>
  <rect class="ef-card-accent" x="400" y="122" width="180" height="56" rx="8"/>
  <text class="ef-title" x="490" y="148" text-anchor="middle">INTERRUPTED</text>
  <text class="ef-mono" x="490" y="166" text-anchor="middle">Flush TTS; turn_id++</text>
  <text class="ef-mono" x="738" y="190" text-anchor="end">Short &lt;=250 ms backchannel ignored</text>
</svg>
<figcaption><strong>Figure 27.1 — Turn-Taking &amp; Barge-In State Machine:</strong> Combining semantic <code>p_eot</code> pauses with monotonic <code>turn_id</code> epochs eliminates race conditions where late LLM/TTS chunks play after a user interrupts.</figcaption>
</figure>

---

## 2. Worked Numerical Hand-Traces

### 2.1 Binary-Bin VAP Entropy Calculation

Suppose `VoiceActivityProjector` outputs 8 independent future-activity probabilities `[0.1, 0.2, 0.8, 0.9, 0.5, 0.5, 0.1, 0.9]` across `4` user + `4` agent horizons:
- Each binary bin contributes $h(p) = -\bigl(p\log_2 p + (1-p)\log_2(1-p)\bigr)$ bits (`h(0.5) = 1.0000`, `h(0.1) = h(0.9) = 0.4690`, `h(0.2) = h(0.8) = 0.7219`).
- Total entropy $= 3(0.4690) + 2(0.7219) + 2(1.0000) + 1(0.4690) = 4(0.4690) + 2(0.7219) + 2.0000 = \mathbf{5.3198\text{ bits}}$ (max possible = `8.0` bits under total uncertainty!).

### 2.2 Serial vs. Speculative Parallel Tool Latency (`SpeculativeToolScheduler`)

When a user asks *"Check my flight status"*, compare blocking serial tool execution against playing a short acknowledgement (*"Let me check that for you"*) **while** the tool executes concurrently:

| Stage | Serial Blocking Path (`ms`) | Speculative Parallel Path (`ms`) |
|---|---|---|
| **LLM Tool Decision** | `120.0 ms` | `120.0 ms` |
| **Tool Execution (`480 ms`)** | `+480.0 ms` (dead air!) | Runs concurrently under filler audio! |
| **Filler TTS Synthesis** | `—` | `+140.0 ms` (**first audio plays at `260 ms`!**) |
| **Final LLM TTFT + TTS TTFB** | `+150.0 + 60.0 ms` | Finishes inside `140 + 900 ms` filler (`0.0 ms` dead air!) |
| **Perceived Time-to-First-Audio** | **`810.0 ms`** | **`260.0 ms`** (**`550.0 ms` faster!**) |

<details class="quiz-answer">
<summary>Concurrency Bug Warning — Why Barge-In Needs Monotonic <code>turn_id</code> Epochs</summary>
<div class="quiz-answer-body">
<p>In async voice agents, cancelling an HTTP/LLM stream is <em>never</em> instantaneous: in-flight TTS audio packets from Turn 1 regularly arrive <code>40–120 ms</code> after the user started interrupting Turn 2. Gating every outgoing audio frame with <code>fsm.accept_chunk(chunk_turn_id)</code> (checking exact equality with monotonic <code>self.turn_id</code>) guarantees stale Turn 1 packets are dropped deterministically with zero ghost overlap.</p>
</div>
</details>

---

## 3. Component Contract Table (`phase8_agents/turn_taking.py`)

| Class / Enum | Inputs | Outputs | Key Guarantee |
|---|---|---|---|
| **`VoiceActivityProjector`** | `[B, T, D]` features | `user_future_probs`, `agent_future_probs [B, T, 4]`, `p_eot`, `entropy_bits` | Causal mask guarantees `0.0` future leakage |
| **`TurnTakingStateMachine`** | `time_ms`, `frame_ms`, `user_speaking`, `p_eot` | `TurnEvent` or `None` | Distinguishes `<=250 ms` backchannel vs. `>=300 ms` barge-in; increments `turn_id` |
| **`SpeculativeToolScheduler`** | Stage latencies (`ms`) | `serial_ttfb_ms`, `speculative_first_audio_ms`, `dead_air_after_filler_ms` | Quantifies exact perceived TTFB saved |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase8_agents/turn_taking.py`](../../src/speech_ai/phase8_agents/turn_taking.py) and run the lab demo:

```bash
uv run python labs/part_08/chapter_27_turn_taking.py --demo
```

---

## 5. Guided Exercises

1. **Dynamic Hold vs. Yield Endpointing:** Run `TurnTakingStateMachine` with `500 ms` of user silence twice—once with `p_eot = 0.85` (commits at `350 ms`!) and once with `p_eot = 0.20` (holds safely until `800 ms`!).
2. **Causality Check on `VoiceActivityProjector`:** Perturb `frame_feats[:, 6:, :]` with `+50.0` noise and verify `max(|p_eot[:, :6] - p_eot_alt[:, :6]|) == 0.0`.
3. **Stale Audio Cancellation:** Trigger a `350 ms` barge-in during `AGENT_SPEAKING` and assert `accept_chunk(old_turn_id) is False` while `accept_chunk(new_turn_id) is True`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why do fixed `700 ms` VAD silence timeouts feel unnatural in live dialogue?  
   **A:** Humans turn-take in `~200–300 ms`; `700 ms` feels sluggish after crisp answers yet still prematurely cuts off speakers taking `1.0 s` thinking pauses mid-clause.
2. **Q:** What does `VoiceActivityProjector` predict that standard energy VAD cannot?  
   **A:** Future voice activity across multiple upcoming time horizons (`0–2 s`) for both speakers, distinguishing true turn yields from mid-sentence hesitations.
3. **Q:** Why must a voice agent distinguish short backchannels (`"yeah"`, `"hmm"`) from true barge-in?  
   **A:** Interrupting and flushing TTS whenever a listener gives encouraging feedback creates jarring stop-start responses; short overlaps (`<= 250 ms`) should let the agent continue smoothly.
4. **Q:** What bug occurs if you omit monotonic `turn_id` epoch checks during barge-in cancellation?  
   **A:** In-flight network/TTS chunks from the cancelled previous turn can play out right on top of the user's new turn or after the interruption.
5. **Q:** Why does `TurnTakingStateMachine` return `None` while sitting inside `HOLD_PAUSE` before `needed_ms` elapses?  
   **A:** No transition occurs until either the user resumes speaking (`-> USER_SPEAKING`) or accumulated silence crosses the dynamic `p_eot`-gated threshold (`-> ENDPOINT_COMMIT`).
6. **Q:** How does speculative parallel tool calling reduce perceived latency without actually speeding up the external API?  
   **A:** It overlaps slow tool execution underneath a short natural acknowledgement phrase, cutting dead air between end-of-user-speech and first audible feedback.
7. **Q:** When should a speculative tool call *not* be launched before endpoint commit?  
   **A:** For destructive or non-idempotent side effects (sending emails, payments, deletions) that cannot be safely rolled back if the user changes intent or continues speaking.
8. **Q:** How do `dGSLM` and `Moshi` (`Ch. 23`) differ from a modular `VAP + FSM` controller?  
   **A:** End-to-end dual-stream models learn overlaps and backchannels implicitly inside neural weights, whereas modular `VAP + FSM` gives deterministic, auditable cancellation and tool-calling control.
9. **Q:** *(Calculation — Dynamic Endpoint Threshold)* With `min_silence_ms = 350`, `hold_extension_ms = 450`, and `eot_threshold = 0.65`, at what silence duration does `TurnTakingStateMachine` commit for `p_eot = 0.80` vs. `p_eot = 0.30`?  
   **A:** For `p_eot = 0.80 >= 0.65`: commits at **`350 ms`**. For `p_eot = 0.30 < 0.65`: waits `350 + 450 =` **`800 ms`**.
10. **Q:** *(Calculation — Speculative Tool Dead Air)* If `tool_exec_ms = 700`, `llm_final_ttft_ms = 200`, `tts_ttfb_ms = 100`, `filler_tts_ms = 150`, and `filler_audio_ms = 600`, compute `dead_air_after_filler_ms`.  
    **A:** Total final answer ready $= 700 + 200 + 100 = 1{,}000\text{ ms}$; filler covers $150 + 600 = 750\text{ ms}$, leaving **`250.0 ms`** of dead air after the filler finishes.

---

## 7. Verified Primary Sources

- [Ekstedt & Skantze (2022) — Voice Activity Projection: Self-supervised Learning of Turn-taking Events](https://arxiv.org/abs/2205.09812) (`vap-2022`)
- [Nguyen et al. (2022) — Generative Spoken Dialogue Language Modeling (dGSLM)](https://arxiv.org/abs/2203.16502) (`dgslm-2022`)
- [Défossez et al. (2024) — Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037) (`moshi-2024`)
