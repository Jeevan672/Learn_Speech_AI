# Chapter 28 — Live Transport, WebRTC, Jitter Buffers, Memory & Agent Orchestration

> **Chapter Goal:** Engineer the **network, audio-transport, memory, and orchestration layer** beneath production voice agents—comparing **WebRTC/Opus** ([RFC 8825](https://datatracker.ietf.org/doc/rfc8825/), [RFC 6716](https://datatracker.ietf.org/doc/rfc6716/)), **WebSockets** ([RFC 6455](https://datatracker.ietf.org/doc/rfc6455/)), and **SIP/PSTN** ([RFC 3261](https://datatracker.ietf.org/doc/rfc3261/), [RFC 3550](https://datatracker.ietf.org/doc/rfc3550/)), tracing **RFC 3550 adaptive jitter estimation**, bounding multi-turn memory, and simulating a full live conversation (`labs/part_08/chapter_28_voice_agent.py`).  
> **Code Module:** [`src/speech_ai/phase8_agents/voice_agent.py`](../../src/speech_ai/phase8_agents/voice_agent.py)

---

## Learning Objectives

By the end of Chapter 28, you can design resilient end-to-end live voice agent infrastructure:

1. Explain why **WebRTC (`SRTP/UDP + Opus`)** beats **WebSockets (`TCP/TLS`)** under real-world cellular/Wi-Fi packet loss (**head-of-line blocking**), and when **SIP/RTP** trunks are required for phone calls.
2. Compute exact **wire-level packet bitrate** including `IP + UDP + RTP` / `TCP + TLS + WS` headers and trace **RFC 3550 EWMA jitter estimation** step by step across reordered and late-dropped packets.
3. Build a bounded **`ConversationMemoryWindow`** keeping pinned system instructions + recent exact turns + summary compaction across long calls.
4. Assemble a complete **mouth-to-ear latency budget** (`VoiceAgentLatencyBudget`) and execute a deterministic multi-turn orchestration trace (`VoiceAgentOrchestrator`).

> **In Plain English (No Math Needed):**
> Even the smartest AI feels broken if the audio lags, crackles, or drops words over Wi-Fi. This final chapter builds the **plumbing that keeps live voice calls smooth**:
> - **WebRTC vs. WebSockets vs. Phone (SIP):** WebRTC rides fast UDP lanes built for live voice calls; WebSockets use reliable TCP lanes (simpler, but hiccups can stall audio).
> - **Jitter Buffer:** Packets arrive slightly unevenly over the internet — a small smart cushion smooths out timing gaps without adding sluggish delay.
> - **Bounded Memory & Latency Budget:** Summarize older turns so long calls stay fast, and budget every single millisecond from *your mouth to the agent's ear and back*.

---

## 1. Real-Time Audio Transport: WebRTC vs. WebSockets vs. SIP/RTP

Under clean localhost Wi-Fi, TCP WebSockets and UDP WebRTC feel identical. Drop **`2%` of packets** on a train or weak 4G tower and TCP breaks immediately: TCP refuses to deliver packet `#102` until lost packet `#101` retransmits (`+120–300 ms` stall = **head-of-line blocking**). In real-time speech, a `20 ms` missed frame played late is *worse* than concealing it cleanly and moving on!

| Transport Stack | Codec | Packetization | Audio Bitrate | Wire Bitrate (with Headers) | Head-of-Line Blocking | Typical Use |
|---|---|---|---|---|---|---|
| **WebRTC (SRTP/UDP)** ([RFC 8825](https://datatracker.ietf.org/doc/rfc8825/)) | **Opus** ([RFC 6716](https://datatracker.ietf.org/doc/rfc6716/)) | `20 ms` | `24.0 kbps` | **`40.0 kbps`** | **No** (drops/PLC) | Browser & mobile live agents |
| **WebSocket (TCP/TLS)** ([RFC 6455](https://datatracker.ietf.org/doc/rfc6455/)) | PCM16 `16 kHz` | `40 ms` | `256.0 kbps` | **`269.2 kbps`** | **Yes** (TCP retransmit stalls) | Server-to-server & simple demos |
| **SIP / PSTN Trunk (RTP)** ([RFC 3261](https://datatracker.ietf.org/doc/rfc3261/) / [RFC 3550](https://datatracker.ietf.org/doc/rfc3550/)) | G.711 `mu`-law `8 kHz` | `20 ms` | `64.0 kbps` | **`80.0 kbps`** | **No** (UDP/RTP) | Telephony & contact centers |

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch28-orch-title fig-ch28-orch-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch28-orch-title">Live Voice Agent Transport &amp; Orchestration Architecture</title>
  <desc id="fig-ch28-orch-desc">Client microphone audio traverses WebRTC Opus or SIP RTP into an adaptive jitter buffer, Turn-Taking FSM, streaming ASR, memory-compacted LLM, chunked TTS, and stale-chunk gate returning down WebRTC SRTP playout.</desc>
  <defs>
    <marker id="o28-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="o28-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#o28-arr)" x1="168" y1="68" x2="206" y2="68"/>
  <line class="ef-edge" marker-end="url(#o28-arr)" x1="364" y1="68" x2="402" y2="68"/>
  <line class="ef-edge-accent" marker-end="url(#o28-arr-acc)" x1="560" y1="68" x2="598" y2="68"/>
  <path class="ef-edge-accent" marker-end="url(#o28-arr-acc)" d="M 702 104 L 702 148 L 364 148"/>
  <path class="ef-edge" marker-end="url(#o28-arr)" d="M 206 148 L 92 148 L 92 104"/>
  <rect class="ef-card" x="16" y="34" width="152" height="68" rx="8"/>
  <text class="ef-eyebrow" x="92" y="56" text-anchor="middle">CLIENT EDGE</text>
  <text class="ef-title" x="92" y="78" text-anchor="middle">WebRTC / SIP</text>
  <text class="ef-mono" x="92" y="94" text-anchor="middle">Opus + AEC</text>
  <rect class="ef-card-link" x="206" y="34" width="158" height="68" rx="8"/>
  <text class="ef-eyebrow-link" x="285" y="56" text-anchor="middle">TRANSPORT</text>
  <text class="ef-title" x="285" y="78" text-anchor="middle">Jitter Buffer</text>
  <text class="ef-mono" x="285" y="94" text-anchor="middle">Reorder + PLC</text>
  <rect class="ef-card" x="402" y="34" width="158" height="68" rx="8"/>
  <text class="ef-eyebrow" x="481" y="56" text-anchor="middle">TURN CONTROL</text>
  <text class="ef-title" x="481" y="78" text-anchor="middle">FSM + Streaming ASR</text>
  <text class="ef-mono" x="481" y="94" text-anchor="middle">turn_id epoch</text>
  <rect class="ef-card-accent" x="598" y="34" width="206" height="68" rx="8"/>
  <text class="ef-eyebrow-accent" x="701" y="56" text-anchor="middle">BRAIN &amp; MEMORY</text>
  <text class="ef-title" x="701" y="78" text-anchor="middle">LLM + Compacted Ctx</text>
  <text class="ef-mono" x="701" y="94" text-anchor="middle">Tools + Guardrails</text>
  <rect class="ef-card-accent" x="206" y="122" width="158" height="52" rx="8"/>
  <text class="ef-title" x="285" y="146" text-anchor="middle">Chunked TTS</text>
  <text class="ef-mono" x="285" y="164" text-anchor="middle">Stale turn_id drop</text>
</svg>
<figcaption><strong>Figure 28.1 — End-to-End Live Voice Agent Stack:</strong> UDP/SRTP transport paired with adaptive playout buffering, epoch-gated turn control, and bounded memory keeps interactive latency stable under real packet jitter.</figcaption>
</figure>

---

## 2. Worked Numerical Hand-Traces

### 2.1 RFC 3550 EWMA Jitter Estimation & Packet Reordering (`AdaptiveJitterBuffer`)

RFC 3550 updates interarrival jitter $J$ via $J_i = J_{i-1} + \frac{|D(i-1,i)| - J_{i-1}}{16}$ where $D(i-1,i) = (\text{arr}_i - \text{send}_i) - (\text{arr}_{i-1} - \text{send}_{i-1})$. Trace 4 arriving `20 ms` Opus packets:

| Arrival Order | Packet `seq` | `send_ms` | `arr_ms` | Transit `arr - send` | `|D|` (`ms`) | Updated `J` (`ms`) | Buffer Action |
|---|---|---|---|---|---|---|---|
| 1 | `0` | `0` | `20` | `20` | `—` | `0.000` | `buffered` |
| 2 | `1` | `20` | `45` | `25` | `5` | $0 + 5/16 = \mathbf{0.313}$ | `buffered` |
| 3 | `3` *(out of order!)* | `60` | `80` | `20` | `5` | $0.313 + 4.687/16 = \mathbf{0.605}$ | `buffered` |
| 4 | `2` *(reordered)* | `40` | `85` | `45` | `25` | $0.605 + 24.395/16 = \mathbf{2.130}$ | `buffered` (`reordered=1`) |

Popping `seq = 0, 1, 2, 3` delivers **all 4 packets cleanly in order** (`plc_concealments = 0`). Pushing a late duplicate of `seq = 1` at `arr = 120 ms` (`transit = 100`, `|D| = 55`) returns **`late_drop`**, increments `late_drops = 1`, and raises `rfc3550_jitter_ms` to **`5.434 ms`**!

### 2.2 Full End-to-End Mouth-to-Ear Latency Budget (`VoiceAgentLatencyBudget`)

Compare **total mouth-to-ear latency** (including transport & endpointing!) against compute-only model TTFB:

| Stage | Budget (`ms`) | Share of Total | Primary Lever |
|---|---|---|---|
| **Mic Packetization** (`Opus`) | `20.0 ms` | `2.4%` | `20 ms` frame size |
| **Uplink Network** (`1-way`) | `25.0 ms` | `3.0%` | Regional edge PoP |
| **Adaptive Jitter Buffer** | `40.0 ms` | `4.8%` | Tune to `2 × J` |
| **Endpoint Wait** (`Ch. 27`) | **`350.0 ms`** | **`42.4%`** | **Largest single lever!** (`VAP` / semantic EOT) |
| **Streaming ASR Finalization** | `70.0 ms` | `8.5%` | Causal Conformer/TDT (`Ch. 9, 21`) |
| **LLM Time-to-First-Token** | `180.0 ms` | `21.8%` | Prompt caching & compact memory |
| **Chunked TTS First Byte** | `95.0 ms` | `11.5%` | Sentence-chunked streaming (`Ch. 18, 20`) |
| **Downlink + Playback Buffer** | `25.0 + 20.0 ms` | `5.5%` | Co-located media relay |
| **Total Mouth-to-Ear** | **`825.0 ms`** | `100%` | Illustrative cascaded budget (full-duplex `Ch. 23` removes endpoint wait!) |

---

## 3. Component Contract Table (`phase8_agents/voice_agent.py`)

| Class / Function | Responsibility | Key Outputs / Invariants |
|---|---|---|
| **`compare_transport_protocols`** | Quantitative WebRTC / WS / SIP profile table | `audio_kbps`, `wire_kbps` (incl. headers), `head_of_line_blocking` |
| **`AdaptiveJitterBuffer`** | Out-of-order reassembly, late drops, PLC | `rfc3550_jitter_ms`, `late_drops`, `reordered_packets`, `plc_concealments` |
| **`ConversationMemoryWindow`** | Bounded rolling multi-turn context | Preserves pinned `system_prompt` + compact summary + recent exact turns |
| **`VoiceAgentLatencyBudget`** | End-to-end mouth-to-ear breakdown | Sums transport + endpoint + model stages transparently |
| **`VoiceAgentOrchestrator`** | Links `TurnTakingStateMachine` + memory + audio gate | Demo proves backchannel ignored, barge-in increments `turn_id`, stale chunk dropped |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase8_agents/voice_agent.py`](../../src/speech_ai/phase8_agents/voice_agent.py) and run the lab demo:

```bash
uv run python labs/part_08/chapter_28_voice_agent.py --demo
```

---

## 5. Guided Exercises

1. **Packet-Loss Concealment Check:** Push packets `seq = 0, 2, 3` into `AdaptiveJitterBuffer` (dropping `seq = 1`) and confirm `pop_next()` returns `(1, "<PLC>", True)` with `plc_concealments == 1`.
2. **Memory Compaction Stress Test:** Append `20` long turns into `ConversationMemoryWindow(max_tokens=60)` and verify `current_tokens()` stays bounded while `compacted_turns` climbs.
3. **Wire Bitrate Overhead at `10 ms` vs. `20 ms` Opus:** Compute `TransportProfile(..., packetization_ms=10.0).wire_bitrate_kbps`—explain why halving packetization doubles header tax from `16 kbps` to `32 kbps`!

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does TCP-based WebSocket streaming stall under `2%` cellular packet loss while WebRTC/UDP stays smooth?  
   **A:** TCP enforces strict ordered reliable delivery (*head-of-line blocking*), stalling newer audio frames behind retransmissions of stale lost packets; UDP/SRTP drops or conceals lost frames via PLC and keeps real-time playout moving.
2. **Q:** Why is `endpoint_wait_ms` often the single largest latency slice in a cascaded voice agent?  
   **A:** Even fast `70 ms` ASR + `180 ms` LLM + `95 ms` TTS must wait `~350–700 ms` of silence before concluding the user finished speaking—totaling over `40%` of mouth-to-ear latency.
3. **Q:** What does RFC 3550 jitter measure mathematically?  
   **A:** An exponentially weighted moving average (`gain = 1/16`) of absolute differences in packet transit time (`arrival - send`) between consecutive packets.
4. **Q:** Why must `AdaptiveJitterBuffer` discard packets whose sequence number is below `_next_seq`?  
   **A:** Their playout window has already passed (already concealed via PLC or skipped); inserting them late would glitch or rewind live audio.
5. **Q:** What is the purpose of pinning the `system_prompt` separately inside `ConversationMemoryWindow`?  
   **A:** Rolling window eviction must never drop core persona, language, safety, or tool-calling instructions during a long `30`-minute call.
6. **Q:** Why is Acoustic Echo Cancellation (AEC) critical on mobile speakers without headphones in full-duplex agents?  
   **A:** Without AEC, the agent's own TTS loudspeaker output leaks back into the microphone, triggering false self-interruption loops (`barge-in` on itself!).
7. **Q:** When should a production voice agent still support SIP/RTP trunks alongside WebRTC?  
   **A:** Whenever connecting to traditional PSTN phone numbers, IVR menus, or enterprise contact centers that terminate calls over SIP.
8. **Q:** What happens to `wire_bitrate_kbps` if you shrink Opus packet size from `20 ms` (`50 pkt/s`) to `10 ms` (`100 pkt/s`) keeping `24 kbps` audio payload?  
   **A:** Fixed `40`-byte `IP+UDP+RTP` headers (`320 bits/pkt`) double from `16 kbps` to `32 kbps`, pushing total wire bitrate from `40 kbps` up to `56 kbps`.
9. **Q:** *(Calculation — Opus `20 ms` Header Overhead)* Verify `wire_bitrate_kbps` for `24 kbps` Opus at `20 ms` packets with `40`-byte `IP+UDP+RTP` headers.  
   **A:** `50 pkt/s`. Payload $= 24{,}000 / 8 / 50 = 60\text{ B/pkt}$. Total $= 60 + 40 = 100\text{ B/pkt} = 800\text{ bits/pkt}$. Wire rate $= 800 \times 50 / 1000 = \mathbf{40.0\text{ kbps}}$.
10. **Q:** *(Calculation — Mouth-to-Ear Delta)* In `VoiceAgentLatencyBudget` (`825.0 ms` total), if a semantic `VAP` model trims `endpoint_wait_ms` from `350 ms` to `150 ms` and you switch to a co-located region cutting uplink+downlink from `50 ms` to `20 ms`, what is the new total mouth-to-ear latency?  
    **A:** $825.0 - (350 - 150) - (50 - 20) = 825.0 - 200 - 30 = \mathbf{595.0\text{ ms}}$.

---

## 7. Verified Primary Sources

- [IETF RFC 8825 — Overview: Real-Time Protocols for Browser-Based Applications (WebRTC)](https://datatracker.ietf.org/doc/rfc8825/) (`rfc-8825-webrtc`)
- [IETF RFC 6716 — Definition of the Opus Audio Codec](https://datatracker.ietf.org/doc/rfc6716/) (`rfc-6716-opus`)
- [IETF RFC 3550 — RTP: A Transport Protocol for Real-Time Applications](https://datatracker.ietf.org/doc/rfc3550/) (`rfc-3550-rtp`)
- [IETF RFC 6455 — The WebSocket Protocol](https://datatracker.ietf.org/doc/rfc6455/) (`rfc-6455-websocket`)
- [IETF RFC 3261 — SIP: Session Initiation Protocol](https://datatracker.ietf.org/doc/rfc3261/) (`rfc-3261-sip`)
