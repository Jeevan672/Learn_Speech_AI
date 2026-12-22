# Chapter 10 — Text Normalization, Phonemes, Graphemes & English / Hindi / Telugu G2P

> **Chapter Goal:** Build the linguistic front end that bridges messy real-world text (`"Dr. Rao paid $25 at 98.5% in 16 kHz"`) into unambiguous pronunciation units across **English**, **Hindi**, and **Telugu**—implementing rule-based text normalization, ARPAbet lexicon + fallback G2P, Hindi schwa deletion, and Telugu vowel-preserving *akṣara* phonology in pure Python (`labs/part_03/chapter_10_frontend.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/text_frontend.py`](../../src/speech_ai/phase3_tts/text_frontend.py)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 10, you will understand—first linguistically and then in clean Python code:

1. Why neural TTS trained directly on raw characters breaks silently on numbers (`"2026"` vs `"$25"`), units (`"16 kHz"`), abbreviations (`"Dr."`), and English spelling irregularities (`"read"`, `"through"` vs `"though"`).
2. How **ARPAbet** encodes English phonemes plus **lexical stress (`0, 1, 2`)** ([CMUdict](https://github.com/cmusphinx/cmudict)), and why our workspace uses pure-Python lookup + orthographic rules by default (keeping optional `espnet-g2p-en` / `espeak-ng` decoupled from NLTK runtime pitfalls).
3. Why Devanagari **Hindi G2P requires context-sensitive schwa deletion** (`कमल` $\to$ *kamal*, `कमरा` $\to$ *kamrā*, [Choudhury et al., 2004](https://aclanthology.org/W04-0103/)) while Dravidian **Telugu preserves word-final vowels, vowel quantity, and geminates** (`పలు` *palu* vs. `పాలు` *pālu*, `అక్క` *akka*).
4. How script-aware dispatch tokenizes mixed **`te-en` / `hi-en` code-switched sentences** into one unified `PhonemeVocabulary`.

> **In Plain English (No Math Needed):**
> Text-to-Speech (TTS) systems cannot read raw typed sentences straight out loud. Imagine a robot literally reading `"Dr. Rao paid $25 at 98.5%"` character by character!
> - **Step 1 — Text Normalization:** Turn shorthand, numbers, and symbols into spoken words (*"Doctor Rao paid twenty-five dollars..."*).
> - **Step 2 — G2P (Letters → Sounds):** Spelling hides pronunciation. In English, `"cough"` and `"though"` don't rhyme. In Hindi, the trailing `"a"` sound often drops silently (*कमल* → *"kamal"*, not *"kamala"*). In Telugu, short vs. long vowels (*పలు* vs. *పాలు*) change the word's meaning completely — so our front end preserves vowel length carefully.

---

## 1. Why Raw Characters Fool Neural Speech Models

Feed `"Dr. St. paid $25.4 in 16 ms"` directly into a character-based TTS decoder and watch three ambiguities collide:
- **Context-dependent abbreviations:** `"St."` at `"St. Jude"` is `"Saint"`, whereas `"Main St."` is `"Street"`; `"Dr."` is `"Doctor"`, yet `"120 ms"` is `"one hundred twenty milliseconds"`.
- **Non-linear numbers & symbols:** `"$25"` reads `"twenty five dollars"`—notice how the `"$"` prefix jumps *after* the number when spoken aloud!
- **English orthographic chaos (`OOV` traps):** `"read"` sounds like `/R IY1 D/` today and `/R EH1 D/` yesterday; `"tough"`, `"though"`, `"through"` share `ough` yet rhyme differently!

Even modern Transformer TTS engines still rely on **Text Normalization (TN)** first so acoustic models never waste capacity memorizing currency formatting rules from scarce audio hours.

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
  <text class="ef-mono" x="518" y="110" text-anchor="middle">कमल /kəməl/ · कमरा /kəmrɑː/</text>
  <rect class="ef-card" x="418" y="124" width="200" height="52" rx="8"/>
  <text class="ef-title" x="518" y="146" text-anchor="middle">TE: Akṣara Phonology</text>
  <text class="ef-mono" x="518" y="164" text-anchor="middle">పలు vs పాలు · అక్క geminate</text>
  <rect class="ef-card-link" x="668" y="42" width="136" height="108" rx="8"/>
  <text class="ef-eyebrow-link" x="736" y="66" text-anchor="middle">3. VOCAB ID</text>
  <text class="ef-title" x="736" y="90" text-anchor="middle">Token Tensor</text>
  <text class="ef-body" x="736" y="112" text-anchor="middle">Acoustic Encoder</text>
  <text class="ef-mono" x="736" y="132" text-anchor="middle">[14, 9, 27, 2]</text>
</svg>
<figcaption><strong>Figure 10.1 — Pure-Python EN/HI/TE Frontend Architecture:</strong> Converting raw text to normalized phonemes removes orthographic ambiguity before neural acoustic modeling, while separating Hindi schwa syncope cleanly from Telugu vowel retention.</figcaption>
</figure>

---

## 2. English Normalization & ARPAbet Lexicons (Pure Python by Default)

Notice inside [`normalize_english_text`](../../src/speech_ai/phase3_tts/text_frontend.py) how ordered expansion avoids half-expanded outputs:
1. Expand currency prefixes (`$25` $\to$ `"twenty five dollars"`, `₹500` $\to$ `"five hundred rupees"`), percentages (`98.5%` $\to$ `"98.5 percent"`), then verbalize decimals (`98.5` $\to$ `"ninety eight point five"`) and integers (`16` $\to$ `"sixteen"`).
2. Expand abbreviations handling trailing punctuation cleanly (`"Dr. Rao ... 16 kHz."` $\to$ `"doctor rao ... sixteen kilohertz."`).

For **Grapheme-to-Phoneme (G2P)** conversion, North American TTS follows **CMUdict ARPAbet** ([CMUdict repo](https://github.com/cmusphinx/cmudict)), tagging every vowel with stress (`0` unstressed, `1` primary, `2` secondary): e.g., `"synthesis"` $\to$ `S IH1 N TH AH0 S AH0 S`. Why does stress matter to speech? Unstressed vowels drop pitch and duration into reduced `/ə/` (*schwa*), shaping natural English rhythm immediately!

> **Engineering Choice — Zero Runtime Dependency Traps:**  
> Legacy PyPI packages like `g2p-en` crash silently in fresh environments unless manual NLTK `averaged_perceptron_tagger_eng` data downloads succeed, and `phonemizer` requires system-level `espeak-ng` binaries. Here [`english_text_to_phonemes`](../../src/speech_ai/phase3_tts/text_frontend.py) runs **100% pure Python** using an `87`-word embedded core lexicon (`ENGLISH_CORE_LEXICON`) + greedy digraph / silent-`e` orthographic fallback (`_rule_based_oov_g2p`), with `try_espnet_g2p` ([espnet-g2p-en](https://pypi.org/project/espnet-g2p-en/)) strictly opt-in!

---

## 2.1 Worked Algorithmic Trace: English Normalization & OOV Fallback

Watch how `normalize_english_text` + `english_text_to_phonemes` step through `"Dr. Rao paid $25.4 at 98.5% in 16 kHz"`:

| Stage | Input Fragment | Exact Intermediate / Output | Rule Applied |
|---|---|---|---|
| **1. Normalize Symbols & Units** | `"Dr. Rao paid $25.4 at 98.5% in 16 kHz"` | `"doctor rao paid twenty five point four dollars at ninety eight point five percent in sixteen kilohertz"` | Expand `Dr.`, move `$` prefix after decimal `"25.4"`, expand `%`, cardinal `16`, and `kHz` |
| **2. Lexicon Lookup (`ENGLISH_CORE_LEXICON`)** | `"doctor"`, `"twenty"`, `"kilohertz"` | `['D','AA1','K','T','ER0']`, `['T','W','EH1','N','T','IY0']`, `['K','IH1','L','AH0','HH','ER2','T','S']` | Exact ARPAbet phonemes preserving primary (`1`), secondary (`2`), and unstressed (`0`) stress |
| **3. OOV Rule-Based Fallback** | `"rao"` *(not in core lexicon)* | `['R', 'AE1', 'AA1']` *(via `_rule_based_oov_g2p`)* | Lowercase orthographic digraph/vowel scan assigns `AE1` (`a`) + `AA1` (`o`) cleanly |
| **4. Vocab Encoding (`PhonemeVocabulary`)** | `71` English phonemes (above utterance) | `ids = [5, 6, 7, 8, 9, 10, ...]` (`len = 71`) | `5` reserved specials (`<pad>..<pau>`) + incremental dynamic token registration |

<details class="quiz-answer">
<summary>Deep Dive — How Pure-Python Rule-Based English Fallback Avoids Infinite Loops</summary>
<div class="quiz-answer-body">
<p><code>_rule_based_oov_g2p(word)</code> strips non-alphabetic characters, treats trailing silent <code>e</code> specially on longer words (e.g., <code>"make" &rarr; ['M', 'AE1', 'K']</code>), and scans longest-match two-letter digraphs first (<code>th, ch, sh, ph, ng, ee, oo, ea, ai, ou</code>) before single-letter graphemes so pointer <code>i</code> always advances strictly right by <code>+1</code> or <code>+2</code>, guaranteeing O(L) termination without NLTK tagger dependencies.</p>
</div>
</details>

---

## 3. Hindi vs. Telugu G2P: Why One "Indic Rule" Breaks Immediately

Both Devanagari (**Hindi**) and **Telugu** descend from the ancient **Brahmi *akṣara*** writing system: every bare consonant symbol inherently carries a default short vowel unless modified by a vowel *mātrā* (`ा, ి, ా`) or silenced by a virama/*halant* (`्` / `్`).

Yet treating Hindi and Telugu with the exact same pronunciation parser causes comical robotic errors because **their phonology diverged sharply**:

### 3.1 Hindi Schwa Deletion Baseline (Choudhury et al., 2004; Narasimhan et al., 2004)
*(Note: Our pure-Python `hindi_word_to_phonemes` and `telugu_word_to_phonemes` functions below are pedagogical rule-based baselines—production multilingual front ends handle compound loanwords, sandhi, and morphological exceptions with full pronunciation lexicons or neural G2P.)*

Spoken Modern Hindi routinely **deletes** written inherent schwas `/ə/` in specific prosodic slots ([Choudhury et al., 2004](https://aclanthology.org/W04-0103/); [Narasimhan et al., 2004](https://doi.org/10.1023/B:IJST.0000037075.71599.62)). Tracing why `hindi_word_to_phonemes` runs **two ordered passes** reveals the exact linguistic rule:
1. **Pass 1 — Word-Final Deletion:** Polysyllabic consonant-ending stems drop their written final schwa: `कमल` (`kə-mə-lə`) loses final `-ə` on `ल`, while preserving the final `-ə` after halant clusters (`सत्य` stays `/sət̪jə/` so it doesn't strand an unpronounceable consonant).
2. **Pass 2 — Medial Open-Syllable Deletion (`VC_əCV`):** Inspect each interior consonant carrying an inherent schwa **strictly after Pass 1**:
   - In **`कमल`** ("lotus"): final `ल` *already* lost its vowel in Pass 1, so medial `म` sees **no vowel** on `ल` and **keeps** its schwa $\implies$ `/k ə m ə l/` (*kamal*)!
   - In **`कमला`** ("Kamala") and **`कमरा`** ("room"): final `ला` / `रा` carries explicit long vowel `ɑː`! Therefore medial `म` sees an open `VC_əCV` frame and **deletes** its schwa $\implies$ **`/k ə m l ɑː/`** (*kamlā*) and **`/k ə m r ɑː/`** (*kamrā*)!

Also remember Chapter 8's Unicode rule: `hindi_word_to_phonemes` runs `unicodedata.normalize("NFC", ...)` and handles *nukta* diacritics (`क़` $\to$ `/q/`, `ज़` $\to$ `/z/`, `फ़` $\to$ `/f/`) cleanly whether fed as precomposed `U+0958` or `U+0915 + U+093C`.

#### Worked Two-Pass Hindi Schwa-Deletion Trace Table

| Devanagari Word | Meaning | No-Deletion Expansion (`apply_schwa_deletion=False`) | Pass 1 (Word-Final Drop) | Pass 2 (`VC_əCV` Open-Syllable Drop) | Final Output (`hindi_word_to_phonemes`) |
|---|---|---|---|---|---|
| **`कमल`** | *lotus* | `['k', 'ə', 'm', 'ə', 'l', 'ə']` | Drops final `ə` on `ल` | `म` sees vowelless coda `ल` $\implies$ **keeps** `ə` | `['k', 'ə', 'm', 'ə', 'l']` |
| **`कमला`** | *Kamala* | `['k', 'ə', 'm', 'ə', 'l', 'ɑː']` | No trailing schwa (`ला` has `ɑː`) | `म` sees vocalic `ला` (`VC_əCV`) $\implies$ **drops** `ə` | `['k', 'ə', 'm', 'l', 'ɑː']` |
| **`नमकीन`** | *salty* | `['n', 'ə', 'm', 'ə', 'k', 'iː', 'n', 'ə']` | Drops final `ə` on `न` | `म` sees vocalic `की` (`iː`) $\implies$ **drops** `ə` | `['n', 'ə', 'm', 'k', 'iː', 'n']` |
| **`सत्य`** | *truth* | `['s', 'ə', 't̪', 'j', 'ə']` | Preceding `त्` had *halant* $\implies$ **protects** final `ə` | No medial schwa after `t̪` cluster | `['s', 'ə', 't̪', 'j', 'ə']` |

### 3.2 Telugu *Akṣara* Vowel & Geminate Preservation
Unlike Hindi, **Telugu (`తెలుగు`) has zero historical word-final schwa deletion!**
- **`కల`** ("dream") always pronounces its final short `/a/` (**`['k', 'a', 'l', 'a']`**, never *kal*).
- **Short vs. Long Vowel Contrast:** Swapping **`పలు`** (*palu*, "many" $\to$ `['p', 'a', 'l', 'u']`) for **`పాలు`** (*pālu*, "milk" $\to$ `['p', 'aː', 'l', 'u']`) preserves exact duration contrast (`a` vs `aː`) directly in the phoneme sequence fed to Chapter 11's Duration Predictor!
- **Geminate Consonant Clusters:** A Telugu *virama* (`్`, `U+0C4D`) strips the first consonant's vowel cleanly (**`అక్క`** $\to$ `['a', 'k', 'k', 'a']`), preserving doubled stop closure time naturally!

### 3.3 Mixed `te-en` / `hi-en` Script Dispatch & Tensor Contract

Passing `"Dr. Rao తెలుగులో ₹500"` into `multilingual_text_to_phonemes` produces `34` boundary-aware tokens combining English normalization + ARPAbet, `<sp>` markers, and Telugu *akṣara* IPA (`['D','AA1','K','T','ER0','<sp>','R','AE1','AA1','<sp>','t̪','e','l','u','ɡ','u','l','oː','<sp>','F','AY1','V','HH','AH1','N','D','R','AH0','D','R','UW1','P','IY0','Z']`):

| Pipeline Stage | Module / Function | Input Type & Example | Exact Output Type / Shape | Notes |
|---|---|---|---|---|
| **1. Text Normalize** | `normalize_english_text` | `str` (`"Dr. Rao paid $25.4..."`) | Normalized `str` | Deterministic abbreviations, currency suffix reordering, units |
| **2. Script Router** | `multilingual_text_to_phonemes` | Mixed `en` + `hi` + `te` `str` | `list[str]` (len `L = 34` above) | Regex/Unicode range routes Latin vs Devanagari vs Telugu spans + `<sp>`/`<pau>` |
| **3. Indic G2P** | `hindi_word_to_phonemes` / `telugu_word_to_phonemes` | NFC-normalized word `str` | `list[str]` IPA symbols | 2-pass schwa deletion (`hi`) vs full vowel retention (`te`) |
| **4. Vocab Encoding** | `PhonemeVocabulary.encode` | `list[str]` (`34` mixed tokens) | `list[int]` (`len = 34`, `vocab = 29` after dynamic add) | Precedes PyTorch `[B, N]` `LongTensor` fed to Ch. 11 acoustic encoders |

---

## 4. Common Text-Frontend Failure Modes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Deleting Hindi schwas left-to-right** | `"कमल"` turns into `"kaml"` | Checking medial `म` before dropping final `ल` misses that `ल` is now vowelless; always drop word-final schwa first (Pass 1) |
| **Applying Hindi schwa deletion to Telugu** | `"కల"` turns into clipped `"kal"` | Telugu never deletes word-final short `/a/`—dispatch Devanagari and Telugu to dedicated phonology functions |
| **Raw `25%` or `$5` into model** | Model stutters or skips symbol | Always verbalize symbols, decimals, and prefix currencies (`$5` $\to$ `five dollars`) via `normalize_english_text` |
| **Missing `<sp>` word boundaries & `<pau>`** | Words run together without micro-pauses | Emit `<sp>` between words and `<pau>` on punctuation so duration models place breath pauses properly |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/text_frontend.py`](../../src/speech_ai/phase3_tts/text_frontend.py) and run Chapter 10's pure-Python multilingual frontend lab:

```bash
uv run python labs/part_03/chapter_10_frontend.py --demo
```

---

## 6. Guided Exercises (Linguistics → Algorithm → Code)

1. **Test Schwa Deletion Context Sensitivity:** Compare `hindi_word_to_phonemes` across `"नमक"`, `"नमकीन"`, `"कमल"`, `"कमला"`, and `"सत्य"`. Explain why Pass 2 preserves the schwa in `"नमक"` yet drops it cleanly in `"नमकीन"` (after adding vowel `ी`).
2. **Trace Minimal Pairs in Telugu & English:** Encode `["పలు", "పాలు"]` and `["read", "live"]` through `PhonemeVocabulary`. How do vowel length markers (`aː`) and ARPAbet stress markers (`1` vs `0`) protect pronunciation fidelity compared to raw characters?
3. **Mixed `te-en` & `hi-en` Dispatcher:** Pass `"meeting start అయింది कल 10 am"` into `multilingual_text_to_phonemes` and verify every script segment switches parser without losing word-boundary tags.

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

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

## 8. Verified Primary Sources

- [CMU Pronouncing Dictionary (CMUdict)](https://github.com/cmusphinx/cmudict) — North American English ARPAbet & stress dataset (`cmudict-repo`)
- [espnet-g2p-en on PyPI](https://pypi.org/project/espnet-g2p-en/) — Maintained g2p-en fork (fixes NLTK tagger compatibility) (`espnet-g2p-en`)
- [Schwa-Deletion in Hindi Text-to-Speech Synthesis (Narasimhan, Sproat, & Kiraz, 2004)](https://doi.org/10.1023/B:IJST.0000037075.71599.62) — Foundational Hindi schwa-deletion phonology for TTS (`narasimhan-hindi-schwa-2004`)
- [A Diachronic Approach for Schwa Deletion in Indo Aryan Languages (Choudhury et al., 2004)](https://aclanthology.org/W04-0103/) — Hindi schwa-deletion phonology & computational rules (`choudhury-hindi-schwa-2004`)
- [AI4Bharat Indic-TTS Repository](https://github.com/AI4Bharat/Indic-TTS) — Hindi & Telugu production TTS architecture references (`ai4bharat-indic-tts`)
