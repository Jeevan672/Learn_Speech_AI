# Chapter 10 — Text Normalization, Phonemes, Graphemes & English / Hindi / Telugu G2P

> **Chapter Goal:** Start the Text-to-Speech (TTS) journey right at the beginning: turn messy real-world text (`"Dr. Rao paid $25 at 98.5% in 16 kHz"`) into unambiguous sound symbols across **English**, **Hindi**, and **Telugu**—using pure-Python text normalization, ARPAbet stress lexicons, two-pass Hindi schwa deletion, and Telugu vowel-preserving *akṣara* phonology ([`labs/part_03/chapter_10_frontend.py`](../../labs/part_03/chapter_10_frontend.py)).  
> **Code Module:** [`src/speech_ai/phase3_tts/text_frontend.py`](../../src/speech_ai/phase3_tts/text_frontend.py) · **Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 10, you will be able to:

1. **Beginner:** Explain in plain English why TTS cannot simply read raw letters out loud, hear why **vowel length changes meaning in Telugu** (*పలు* vs. *పాలు*), and trace the full `Text → Normalized Words → Sounds → IDs` front end.
2. **Intermediate:** Run `normalize_english_text`, trace **two-pass Hindi schwa deletion** (`कमल` vs. `कमला` vs. `नमकीन`), run Telugu *akṣara* G2P, and tokenize mixed `en/hi/te` text into one `PhonemeVocabulary`.
3. **Advanced:** Design deterministic O(L) rule-based G2P fallbacks without NLTK runtime crashes, handle Unicode `NFC` *nukta* exclusions (`U+0958`), and diagnose front-end vs. acoustic error sources.

---

> **A Real-World Moment:**
> Imagine your banking app reading an SMS alert out loud: **`"Dr. Rao paid $25.4 at 98.5% in 16 kHz."`** If a naive computer tries pronouncing raw typed characters, it says *"D-R dot Rao paid dollar two five dot four..."*—and even worse, in **Telugu**, mixing up a short vowel and a long vowel turns **`పలు`** (*"many"*) straight into **`పాలు`** (*"milk"*)!

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>Listen to the Real Telugu Vowel-Length Minimal Pair — <code>"పలు · పాలు"</code></strong>
    <span class="audio-demo-meta">16 kHz · mono · 1.10 s (34 KB) · reference TTS voice</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch10_telugu_palu_vs_paalu.wav">▶ Hear Minimal Pair (1.1 s)</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch10_telugu_palu_vs_paalu.wav">
    Your browser does not support embedded audio. Download <a href="../assets/audio/ch10_telugu_palu_vs_paalu.wav">ch10_telugu_palu_vs_paalu.wav</a>.
  </audio>
  <div class="audio-demo-meta" style="margin-top:0.35rem;">Listen closely to the first syllable: <strong>1. పలు</strong> (short <em>a</em> = "many") vs. <strong>2. పాలు</strong> (long <em>aː</em> = "milk"). Our front end preserves <code>a</code> vs. <code>aː</code> explicitly for Chapter 11's Duration Predictor!</div>
</div>

> **Why This Problem Matters:**
> Chapters 10–15 form **one connected TTS pipeline**: **`Text → [Ch. 10] Phonemes → [Ch. 11] Mel Spectrogram → [Ch. 12] Waveform`** (and then unified end-to-end **VITS** in Ch. 13, modern codecs/flows in Ch. 14, and **Voice Cloning** in Ch. 15!). Every mistake in Chapter 10 ripples forward into the final audio—no acoustic model can fix a word you told it to pronounce wrong.

> **In Plain English (No Math Needed):**
> Before a voice synthesizer speaks a single sound, a **Text Front End** does two simple jobs:
> - **Step 1 — <abbr class="term-tip" tabindex="0" data-term="Text Normalization" data-def="Rewriting shorthand, numbers, dates, units, and currency symbols into exact spoken words (e.g., '$25' → 'twenty five dollars').">Text Normalization</abbr>:** Rewrite numbers, symbols, and abbreviations into the exact words a human says aloud (`"$25"` → `"twenty five dollars"`).
> - **Step 2 — <abbr class="term-tip" tabindex="0" data-term="G2P (Grapheme-to-Phoneme)" data-def="Converting written spelling (graphemes) into explicit pronunciation units (phonemes) so acoustic models hear unambiguous sounds.">G2P</abbr> (Letters → Sounds):** Spelling hides pronunciation—English `"tough"` and `"though"` don't rhyme, Hindi silently drops certain `"a"` sounds (*कमल* → *"kamal"*), and Telugu keeps every vowel length sharp (*పలు* vs. *పాలు*).

> **Everyday Analogy:**
> Think of a **news anchor's teleprompter editor**. Before the anchor goes live on air, the editor expands shorthand notes (`"Dr. Rao · $25 · 16 kHz"` → *"Doctor Rao · twenty five dollars · sixteen kilohertz"*) and adds phonetic guides next to tricky foreign or regional names so the anchor reads smoothly on the very first take!

### The Complete Pure-Python EN / HI / TE Frontend Pipeline

<figure class="editorial-fig">
<svg viewBox="0 0 820 192" role="img" aria-labelledby="fig-ch10-fe-title fig-ch10-fe-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch10-fe-title">Multilingual TTS Text Frontend Pipeline</title>
  <desc id="fig-ch10-fe-desc">Raw text undergoes Unicode NFC normalization and English number/symbol expansion, then routes per script across English ARPAbet lexicon/fallback, Hindi Devanagari schwa-deletion G2P, and Telugu akṣara phonology into a unified PhonemeVocabulary ID sequence.</desc>
  <defs>
    <marker id="fe-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="fe-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#fe-arr)" x1="176" y1="96" x2="206" y2="96"/>
  <path class="ef-edge" marker-end="url(#fe-arr)" d="M 358 66 L 386 66 L 386 42 L 414 42"/>
  <line class="ef-edge-accent" marker-end="url(#fe-arr-acc)" x1="358" y1="96" x2="414" y2="96"/>
  <path class="ef-edge" marker-end="url(#fe-arr)" d="M 358 126 L 386 126 L 386 150 L 414 150"/>
  <path class="ef-edge" marker-end="url(#fe-arr)" d="M 618 42 L 642 42 L 642 82 L 664 82"/>
  <line class="ef-edge-accent" marker-end="url(#fe-arr-acc)" x1="618" y1="96" x2="664" y2="96"/>
  <path class="ef-edge" marker-end="url(#fe-arr)" d="M 618 150 L 642 150 L 642 110 L 664 110"/>
  <rect class="ef-card" x="16" y="42" width="160" height="108" rx="8"/>
  <text class="ef-eyebrow" x="96" y="66" text-anchor="middle">1. NORMALIZE</text>
  <text class="ef-title" x="96" y="90" text-anchor="middle">NFC + Verbalize</text>
  <text class="ef-body" x="96" y="112" text-anchor="middle">Numbers, units, Dr.</text>
  <text class="ef-mono" x="96" y="132" text-anchor="middle">$25 ➔ 25 dollars</text>
  <rect class="ef-card" x="210" y="42" width="148" height="108" rx="8"/>
  <text class="ef-eyebrow" x="284" y="66" text-anchor="middle">2. SCRIPT ROUTE</text>
  <text class="ef-title" x="284" y="90" text-anchor="middle">Word Dispatch</text>
  <text class="ef-body" x="284" y="112" text-anchor="middle">te-en / hi-en mix</text>
  <text class="ef-mono" x="284" y="132" text-anchor="middle">Unicode script spans</text>
  <rect class="ef-card" x="418" y="16" width="200" height="52" rx="8"/>
  <text class="ef-title" x="518" y="38" text-anchor="middle">EN: ARPAbet + Rules</text>
  <text class="ef-mono" x="518" y="56" text-anchor="middle">IY1, ER0, silent-e fallback</text>
  <rect class="ef-card-accent" x="418" y="70" width="200" height="52" rx="8"/>
  <text class="ef-title" x="518" y="92" text-anchor="middle">HI: Schwa Deletion G2P</text>
  <text class="ef-mono" x="518" y="110" text-anchor="middle">कमल /kəməl/ · कमला /kəmlɑː/</text>
  <rect class="ef-card" x="418" y="124" width="200" height="52" rx="8"/>
  <text class="ef-title" x="518" y="146" text-anchor="middle">TE: Akṣara Phonology</text>
  <text class="ef-mono" x="518" y="164" text-anchor="middle">పలు vs పాలు · అక్క geminate</text>
  <rect class="ef-card-link" x="668" y="42" width="136" height="108" rx="8"/>
  <text class="ef-eyebrow-link" x="736" y="66" text-anchor="middle">3. VOCAB ID</text>
  <text class="ef-title" x="736" y="90" text-anchor="middle">Token Tensor</text>
  <text class="ef-body" x="736" y="112" text-anchor="middle">Feeds Ch. 11!</text>
  <text class="ef-mono" x="736" y="132" text-anchor="middle">[14, 9, 27, 2]</text>
</svg>
<figcaption><strong>Figure 10.1 — Pure-Python EN/HI/TE Frontend Pipeline:</strong> Raw text enters Stage 1 (<code>NFC</code> + number/currency verbalization). Stage 2 splits mixed sentences by Unicode script so English uses ARPAbet, Hindi runs two-pass schwa deletion, and Telugu preserves vowel quantity and geminates. Stage 3 packs everything into integer IDs ready for Chapter 11's acoustic model. Removing Stage 2 breaks Indic pronunciation immediately!</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see the Hindi two-pass schwa-deletion diagram, worked English trace, and verified Python code?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Normalization, Schwa Rules & Python Code

### 1.1 English Normalization & ARPAbet Lexicons (Pure Python by Default)

Ordered expansion in [`normalize_english_text`](../../src/speech_ai/phase3_tts/text_frontend.py) prevents half-expanded outputs:
1. Currency prefixes (`$25` $\to$ `"twenty five dollars"`, `₹500` $\to$ `"five hundred rupees"`), percentages (`98.5%` $\to$ `"98.5 percent"`), decimals (`98.5` $\to$ `"ninety eight point five"`), then integers (`16` $\to$ `"sixteen"`).
2. Abbreviations handling trailing punctuation (`"Dr. Rao ... 16 kHz."` $\to$ `"doctor rao ... sixteen kilohertz."`).

North American TTS follows **CMUdict ARPAbet** ([CMUdict repo](https://github.com/cmusphinx/cmudict)), tagging every vowel with stress (`0` unstressed, `1` primary, `2` secondary): `"synthesis"` $\to$ `S IH1 N TH AH0 S AH0 S`. Here [`english_text_to_phonemes`](../../src/speech_ai/phase3_tts/text_frontend.py) runs **100% pure Python** (`87`-word embedded lexicon + greedy digraph / silent-`e` fallback), keeping `espnet-g2p-en` ([PyPI](https://pypi.org/project/espnet-g2p-en/)) strictly optional.

| Stage | Input Fragment | Exact Intermediate / Output | Rule Applied |
|---|---|---|---|
| **1. Normalize** | `"Dr. Rao paid $25.4 at 98.5% in 16 kHz"` | `"doctor rao paid twenty five point four dollars at ninety eight point five percent in sixteen kilohertz"` | Expand `Dr.`, reorder `$`, expand `%`, `16`, and `kHz` |
| **2. Lexicon** | `"doctor"`, `"twenty"`, `"kilohertz"` | `['D','AA1','K','T','ER0']`, `['T','W','EH1','N','T','IY0']`, `['K','IH1','L','AH0','HH','ER2','T','S']` | Exact ARPAbet with lexical stress (`0, 1, 2`) |
| **3. OOV Fallback** | `"rao"` *(not in core lexicon)* | `['R', 'AE1', 'AA1']` | Greedy digraph/vowel rule fallback |
| **4. Vocab IDs** | `71` English phonemes | `ids = [5, 6, 7, ...]` | `5` specials (`<pad>..<pau>`) + dynamic IDs |

### 1.2 Hindi Two-Pass Schwa Deletion vs. Telugu Vowel Retention

*(Note: Our pure-Python `hindi_word_to_phonemes` and `telugu_word_to_phonemes` are pedagogical rule-based baselines—production front ends handle loanwords, sandhi, and exceptions with full lexicons or neural G2P.)*

<figure class="editorial-illustration">
  <img src="../assets/images/ch10_schwa_two_pass.svg" alt="Hindi two-pass schwa deletion comparing kamal and kamlaa alongside Telugu vowel retention palu vs paalu">
  <figcaption><strong>Figure 10.2 — Why One "Indic Rule" Breaks Immediately:</strong> Hindi drops word-final schwa first (Pass 1), then deletes medial <code>ə</code> strictly in open <code>VC_əCV</code> syllables (Pass 2)—so <code>कमल</code> stays <code>/kəməl/</code> while <code>कमला</code> becomes <code>/kəmlɑː/</code>. Telugu (right) has <strong>zero</strong> word-final schwa deletion and preserves short vs. long vowel quantity (<code>పలు</code> vs. <code>పాలు</code>)!</figcaption>
</figure>

| Devanagari Word | Meaning | No-Deletion Expansion | Pass 1 (Word-Final Drop) | Pass 2 (`VC_əCV` Drop) | Final Output |
|---|---|---|---|---|---|
| **`कमल`** | *lotus* | `['k','ə','m','ə','l','ə']` | Drops final `ə` on `ल` | Keeps medial `ə` (`ल` vowelless) | `['k','ə','m','ə','l']` |
| **`कमला`** | *Kamala* | `['k','ə','m','ə','l','ɑː']` | Keeps `ɑː` | Drops medial `ə` (`VC_əCV`) | `['k','ə','m','l','ɑː']` |
| **`नमकीन`** | *salty* | `['n','ə','m','ə','k','iː','n','ə']` | Drops final `ə` on `न` | Drops medial `ə` (`की` is `iː`) | `['n','ə','m','k','iː','n']` |
| **`सत्य`** | *truth* | `['s','ə','t̪','j','ə']` | Protects final `ə` after *halant* | No medial drop | `['s','ə','t̪','j','ə']` |

### 1.3 Try It in Python (Expected Output Verified)

```python
from speech_ai.phase3_tts.text_frontend import (
    normalize_english_text, hindi_word_to_phonemes,
    telugu_word_to_phonemes, multilingual_text_to_phonemes, PhonemeVocabulary,
)

print("EN norm:", normalize_english_text("Dr. Rao paid $25.4 at 98.5% in 16 kHz."))
for w in ["कमल", "कमला", "नमकीन", "सत्य"]:
    print(f"HI {w}:", hindi_word_to_phonemes(w))
for w in ["పలు", "పాలు", "అక్క"]:
    print(f"TE {w}:", telugu_word_to_phonemes(w))
mix = multilingual_text_to_phonemes("Dr. Rao తెలుగులో ₹500")
v = PhonemeVocabulary(); ids = v.encode(mix)
print(f"Mixed len={len(mix)} vocab={len(v)}")
```

```output
EN norm: doctor rao paid twenty five point four dollars at ninety eight point five percent in sixteen kilohertz.
HI कमल: ['k', 'ə', 'm', 'ə', 'l']
HI कमला: ['k', 'ə', 'm', 'l', 'ɑː']
HI नमकीन: ['n', 'ə', 'm', 'k', 'iː', 'n']
HI सत्य: ['s', 'ə', 't̪', 'j', 'ə']
TE పలు: ['p', 'a', 'l', 'u']
TE పాలు: ['p', 'aː', 'l', 'u']
TE అక్క: ['a', 'k', 'k', 'a']
Mixed len=34 vocab=29
```

### 1.4 Full CLI Lab & Contract Table

```bash
uv run python labs/part_03/chapter_10_frontend.py --demo
```

| Pipeline Stage | Function | Input | Output | Notes |
|---|---|---|---|---|
| **1. Normalize** | `normalize_english_text` | `str` | Normalized `str` | Abbreviations, `$`/`₹` reordering, decimals, units |
| **2. Script Router** | `multilingual_text_to_phonemes` | Mixed `en/hi/te` `str` | `list[str]` | Routes Latin/Devanagari/Telugu + `<sp>`/`<pau>` |
| **3. Indic G2P** | `hindi_word_to_phonemes` / `telugu_word_to_phonemes` | NFC word `str` | `list[str]` IPA | 2-pass schwa (`hi`) vs. full vowel retention (`te`) |
| **4. Vocab Encoding** | `PhonemeVocabulary.encode` | `list[str]` | `list[int]` | Feeds `[B, N]` `LongTensor` into Chapter 11! |

### 1.5 Common Text-Frontend Failure Modes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Deleting Hindi schwas left-to-right** | `"कमल"` turns into `"kaml"` | Always drop word-final schwa first (Pass 1) before checking medial `VC_əCV` (Pass 2) |
| **Applying Hindi schwa deletion to Telugu** | `"కల"` clips into `"kal"` | Telugu never deletes word-final short `/a/`—dispatch scripts separately |
| **Raw `25%` or `$5` into model** | Model stutters or skips symbol | Always verbalize symbols, decimals, and currencies via `normalize_english_text` |
| **Missing `<sp>` / `<pau>` markers** | Words run together without pauses | Emit boundary markers so Ch. 11's Duration Predictor models micro-pauses |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the O(L) OOV termination detail and linguistic references on Hindi schwa deletion?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Rule-Based Complexity & Linguistic Edge Cases

<details class="quiz-answer">
<summary>Deep Dive — How Pure-Python Rule-Based English Fallback Guarantees O(L) Termination</summary>
<div class="quiz-answer-body">
<p><code>_rule_based_oov_g2p(word)</code> strips non-alphabetic characters, treats trailing silent <code>e</code> specially on longer words (e.g., <code>"make" &rarr; ['M', 'AE1', 'K']</code>), and scans longest-match two-letter digraphs first (<code>th, ch, sh, ph, ng, ee, oo, ea, ai, ou</code>) before single-letter graphemes so pointer <code>i</code> always advances strictly right by <code>+1</code> or <code>+2</code>, guaranteeing O(L) termination without NLTK tagger dependencies.</p>
</div>
</details>

- **Unicode *nukta* hygiene:** `hindi_word_to_phonemes` normalizes via `unicodedata.normalize("NFC", ...)` so precomposed `U+0958` and decomposed `U+0915 + U+093C` (`क़` $\to$ `/q/`) behave identically.
- **Telugu *virama* geminates:** `U+0C4D` strips the first consonant's inherent vowel (`అక్క` $\to$ `['a', 'k', 'k', 'a']`), preserving double-consonant closure duration for Chapter 11's acoustic model.

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Banking &amp; Alerts</div>
    <strong>Clean Number &amp; Currency Reading</strong>
    Deterministic normalization prevents neural TTS from misreading amounts (`"₹500"`), percentages, or phone codes.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Indian Voices</div>
    <strong>Script-Accurate HI &amp; TE Speech</strong>
    Separating Hindi schwa deletion from Telugu vowel length prevents robotic accents and meaning reversals.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Zero-Dep Edge TTS</div>
    <strong>Portable Browser &amp; Mobile Apps</strong>
    Pure-Python lexicons + rule fallbacks ship cleanly without crashing on missing OS-level `espeak-ng` or NLTK downloads.
  </div>
</div>

**Research Maturity:** <span class="tier-badge tier-established">Established</span> WFST / rule-based TN, CMUdict ARPAbet, and Hindi schwa deletion are decades-proven production foundations, supplemented by neural G2P models for rare loanwords.

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Text Normalization (TN)</dt><dd>Converts numbers, currencies, units, and abbreviations into exact spoken words.</dd></div>
  <div class="glossary-card"><dt>G2P</dt><dd>Grapheme-to-Phoneme conversion mapping written spelling to unambiguous pronunciation symbols.</dd></div>
  <div class="glossary-card"><dt>ARPAbet</dt><dd>North American English phonetic alphabet tagging vowels with lexical stress (<code>0, 1, 2</code>).</dd></div>
  <div class="glossary-card"><dt>Schwa Deletion</dt><dd>Modern Hindi rule dropping inherent <code>/ə/</code> word-finally and in open <code>VC_əCV</code> slots.</dd></div>
  <div class="glossary-card"><dt>Akṣara</dt><dd>Brahmi-derived syllable unit carrying an inherent vowel unless changed by a mātrā or virama.</dd></div>
  <div class="glossary-card"><dt>Geminate</dt><dd>Doubled consonant (like Telugu <code>అక్క</code> <em>akka</em>) requiring longer acoustic closure.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Minimal Pair Listening:** Play `ch10_telugu_palu_vs_paalu.wav` above and describe in your own words why dropping vowel-length markers confuses listeners in Telugu.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Two-Pass Schwa Trace:** Run `hindi_word_to_phonemes` on `"नमक"`, `"नमकीन"`, `"कमल"`, `"कमला"`, and `"सत्य"`. Explain why Pass 2 keeps `ə` in `"नमक"` yet drops it in `"नमकीन"`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Mixed Code-Switch Dispatch:** Pass `"meeting start అయింది कल 10 am"` into `multilingual_text_to_phonemes` and verify every script switches parser cleanly without losing `<sp>` tags.
4. <span class="tier-badge tier-advanced">Advanced</span> **Add a Unit Rule:** Extend `normalize_english_text` locally to handle `"ms"` vs. `"kHz"` and write unit tests covering trailing punctuation edge cases.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can raw-character TTS fail unpredictably on text like `"$12.50"` or `"Dr. Rao"` even after thousands of epochs of training?  
   **A:** Spoken readings invert token order (`"$"` moves after the digits as `"dollars"`), expand `"12"` vs `"50"` contextually, and disambiguate `"Dr."` (`Doctor` vs `Drive`); deterministic Text Normalization resolves those edge cases cleanly beforehand.
2. **Q:** Why do ARPAbet phoneme dictionaries attach digits `0`, `1`, and `2` to vowels?  
   **A:** Lexical stress governs duration, pitch accents, and vowel reduction—differentiating stressed syllables (`IY1`) from weak unstressed schwas (`AH0`).
3. **Q:** Why would running `g2p-en` unguarded break fresh Python installations on clean machines?  
   **A:** `g2p-en` invokes NLTK's `averaged_perceptron_tagger_eng` dynamically, throwing lookup errors offline unless pre-cached; keeping a pure-Python core lexicon + orthographic rules guarantees zero-crash execution.
4. **Q:** Explain why Hindi `"कमल"` retains two schwas (`/k ə m ə l/`) while `"कमला"` drops one (`/k ə m l ɑː/`).  
   **A:** Word-final `ल` drops its inherent schwa first, leaving `ल` without a following vowel in `"कमल"` (blocking medial deletion on `म`), whereas long vowel `ा` in `"कमला"` keeps `ल` vocalic so `म`'s schwa deletes in `VC_əCV`.
5. **Q:** Why should a Hindi schwa-deletion rule NOT run after a consonant cluster marked with *halant* (`्`, e.g., `"सत्य"`)?  
   **A:** Deleting another vowel right after an existing cluster creates heavy unpronounceable 3-consonant coda pileups.
6. **Q:** How does Telugu differ fundamentally from Hindi regarding final short vowels?  
   **A:** Telugu preserves every written short vowel including word-final `/a/` (`కల` $\to$ `/k a l a/`) and contrasts short vs. long vowels (`పలు` vs `పాలు`) plus doubled virama geminates (`అక్క`).
7. **Q:** Why must text normalization run Unicode `NFC` cleanly before Hindi Devanagari G2P?  
   **A:** So precomposed compatibility forms and decomposed *nukta* consonants (like `क़`: `U+0958` vs `U+0915 + U+093C`) canonicalize consistently before consonant lookup.
8. **Q:** Why is `espnet-g2p-en` / `espeak-ng` kept strictly optional in this textbook?  
   **A:** Core textbook workflows remain pure Python and platform-independent (especially across macOS, Linux containers, and CI) without requiring OS-level C packages while still allowing optional plug-ins when installed.
9. **Q:** *(Calculation / Trace)* Starting from `hindi_word_to_phonemes("नमकीन", apply_schwa_deletion=False) = ['n','ə','m','ə','k','iː','n','ə']` (`8` phonemes), trace Pass 1 and Pass 2. How many phonemes remain and which indices are deleted?  
   **A:** `6` phonemes remain (`['n', 'ə', 'm', 'k', 'iː', 'n']`). Pass 1 deletes the word-final `-ə` (index `7`, leaving consonant `n` coda), and Pass 2 deletes the medial `ə` on `म` (index `3`) because `की` (`k + iː`) forms an open vocalic `VC_əCV` context—dropping `8 -> 6` phonemes.
10. **Q:** *(Calculation / Accounting)* A fresh `PhonemeVocabulary()` starts with `5` special tokens (`<pad>, <bos>, <eos>, <sp>, <pau>`). Encoding `"Dr. Rao తెలుగులో ₹500"` (`34` tokens in sequence) leaves `len(vocab) = 29`. How many *distinct* phoneme/boundary symbols appeared in that mixed `te-en` utterance?  
    **A:** Exactly `29 - 5 = 24` unique symbols plus up to the `5` built-ins actually seen—specifically since `ids` runs up to `28` starting at `0..4`, `24` unique new phoneme symbols (`IDs 5..28`) were dynamically registered alongside `<sp>` (ID `3`), totaling `25` distinct symbols present across the `34`-token sequence.

---

> **Chapter Summary & Key Takeaways:**
> - **Clean input = clean speech:** Text Normalization expands numbers, currencies, and units *before* any neural model runs.
> - **Respect language phonology:** English needs stress, Hindi needs two-pass schwa deletion, and Telugu preserves every vowel length and geminate!
> - **Next in the TTS Pipeline:** In **Chapter 11**, we turn these clean phoneme IDs into **Mel spectrograms** (the "sheet music") with Tacotron 2 and FastSpeech 2!

## 7. Further Reading & Verified Research Sources

**Lexicons & Tools (Beginner–Intermediate):**
- [CMU Pronouncing Dictionary (CMUdict)](https://github.com/cmusphinx/cmudict) (`cmudict-repo`) · [espnet-g2p-en on PyPI](https://pypi.org/project/espnet-g2p-en/) (`espnet-g2p-en`) · [AI4Bharat Indic-TTS Repository](https://github.com/AI4Bharat/Indic-TTS) (`ai4bharat-indic-tts`)

**Primary Research Papers (Advanced):**
- [Schwa-Deletion in Hindi Text-to-Speech Synthesis (Narasimhan, Sproat, & Kiraz, 2004)](https://doi.org/10.1023/B:IJST.0000037075.71599.62) (`narasimhan-hindi-schwa-2004`)
- [A Diachronic Approach for Schwa Deletion in Indo Aryan Languages (Choudhury et al., 2004)](https://aclanthology.org/W04-0103/) (`choudhury-hindi-schwa-2004`)
