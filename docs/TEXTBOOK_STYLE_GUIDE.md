# Speech AI From Scratch — Modern Textbook Style Guide

This guide defines the editorial, visual, pedagogical, and technical standard used to upgrade every chapter of *Speech AI From Scratch* from dense technical notes into a **modern, beginner-friendly, visually rich 3-level textbook**—without sacrificing research rigor or verified code.

## Core Principle

> **Teach the concept before presenting its complexity.**  
> Intuition before equations. Visual understanding before dense prose. Real-world use cases before edge-case proofs. Every formula and proof stays intact inside **Beginner | Intermediate | Advanced** progressive disclosure.

---

## 1. The 14-Step Chapter Blueprint (3 Progressive Levels)

Every chapter follows this consistent reading flow across **Beginner**, **Intermediate**, and **Advanced** reading levels:

1. **Relatable Real-World Story (`> **A Real-World Moment:**`)** — Open with a concrete everyday situation (a phone call, train announcement, voice keyboard, podcast, call center) before introducing terminology.
2. **Why This Problem Matters (`> **Why This Problem Matters:**`)** — Show the practical cost of ignoring it (labeling cost, battery drain, lag, cloud cost, wrong captions, robotic voices, dropped calls).
3. **In Plain English (`> **In Plain English (No Math Needed):**`)** — Explain the big idea in 2–4 friendly sentences and 3 short takeaways with zero unexplained jargon.
4. **Everyday Analogy (`> **Everyday Analogy:**`)** — Map the technical mechanism onto a familiar physical object or human habit (e.g., flipbooks, helpers, musical scores, book margins).
5. **Visual Explanations (3–4 Diagrams per Chapter)** — Never rely on one lone box chart. Include:
   - An **Evolution / Comparison** visual (e.g., `GMM–HMM vs. CTC`, `CTC → RNN-T → TDT`, or *Before vs. After* timelines).
   - A **Concept / Architecture** diagram explaining *how* the pieces talk to each other.
   - A **Mathematical / Step-by-Step** visual (e.g., legal vs. illegal jumps, gradient consensus, attention patterns, causal vs. leaky windows).
   - Every diagram must be introduced, accurately labelled, and explained in the surrounding text.
6. **Step-by-Step Technical Explanation** — Walk through the algorithm in numbered plain-English steps before bringing in symbols.
7. **Mathematics With Intuition & Variable Dictionary** — Before any equation, state what question it answers in one sentence. Right beside/below it, define every variable in a clean **Plain-English Variable Dictionary** table.
8. **Worked Numerical Example** — Put heavy `Worked Numerical Trace` sections and formal proofs inside the collapsible **Optional Math** layer (auto-open in **Advanced**).
9. **Inline Python Walkthrough + Expected Output** — Include one short, copy-pasteable `15–30` line ` ```python ` snippet plus a ` ```output ` block captured directly from running the code (auto-open in **Intermediate** & **Advanced**), plus a **Parameter Exploration** table showing *what changes when you tune X*.
10. **Interactive Experiment** — Browser widget (where available) plus the exact `uv run python labs/... --demo` CLI command and measured output.
11. **Practical Real-World Use Cases & Decision Table** — Concrete industries/products paired with a clear **"When to Use vs. When to Pick Something Else"** table.
12. **Common Mistakes, Limitations & Research Maturity** — Flag real-world traps and tag techniques as **`Established`** vs. **`Emerging Research`**.
13. **Multi-Tier Exercises (`Beginner · Intermediate · Advanced`) & 10-Question Quiz** — Include conceptual (no-code), hands-on parameter experiments, and coding/research challenges, plus worked quiz answers (`Optional Calculation` badges preserved).
14. **Chapter Summary & Split Further Reading** — Close with a scannable **Key Takeaways** card (`> **Chapter Summary & Key Takeaways:**`) and verified sources split into **Accessible Tutorials & Courses** vs. **Primary Research Papers** (`docs/citations.json`).

---

## 2. Diagram Conventions (Light & Dark Mode Safe)

All inline textbook SVGs sit inside `<figure class="editorial-fig">` with an accessible `<title>` and `<desc>` and use the shared CSS classes in `scripts/site_assets/textbook.css` (zero hard-coded light-only colors):

| Class | Role |
|---|---|
| `.ef-zone` | Soft grouping region (drawn first, behind edges/cards) |
| `.ef-card` / `.ef-card-accent` / `.ef-card-link` | Neutral, focal/warning, and state/secondary cards |
| `.ef-eyebrow` / `.ef-eyebrow-accent` / `.ef-eyebrow-link` | Uppercase monospace category labels |
| `.ef-title` / `.ef-body` / `.ef-mono` | Primary title, short description, and tensor/metric text |
| `.ef-edge` / `.ef-edge-accent` / `.ef-edge-dashed` | Standard, highlighted, and optional/feedback connectors |
| `.ef-arrow` / `.ef-arrow-accent` | Arrowhead marker polygons |

Rules:
- Keep `viewBox="0 0 820 H"` with generous padding (`>= 16px` margin inside every card border).
- **No blank lines inside `<svg>...</svg>`** (prevents CommonMark from prematurely closing the SVG element).
- Never use raw backticks or unescaped angle brackets inside `<figcaption>` (use `<code>&lt;blank&gt;</code>`).
- Never allow arrows to cross text labels.
- Add a clear `<figcaption><strong>Figure N.M — Title:</strong> One-sentence explanation.</figcaption>`.
- Always verify visually in **both Paper (Light) and Dark** modes on Desktop (`1440×900`) and Mobile (`390×844`).

---

## 3. Writing & Honesty Rules

- **One idea per paragraph**, short sentences, warm editorial voice ("you", "we", "imagine").
- **Never fabricate numbers or outputs:** Every table, metric, and `Expected Output` block must come directly from executed code in this repo.
- **Never invent URLs:** Link only to verified references tracked in `docs/citations.json` and `docs/REFERENCES.md`.
- **Keep math intact:** Use the **Beginner | Intermediate | Advanced** 3-level disclosure bar so beginners stay comfortable, engineers see code immediately, and researchers retain full rigor.
- **Consistent terminology & multilingual awareness:** Maintain accurate **EN / HI / TE** examples (with NFC normalization notes where relevant) and explicitly distinguish ASR, speech translation, streaming, and offline models.

---

## 4. Rollout Status

| Batch | Chapters | Status |
|---|---|---|
| **Phase 0 — Pilot (3-Level Template)** | Ch. 4 (`HMMs, GMMs & CTC`) | Gold-Standard Pilot |
| **v1 Flagship Draft (needs Python block + 3-level tags)** | Ch. 21 (`TDT Transducers`) | Upgrade in Phase 1 |
| **Phase 1 — Dense Math Bottlenecks** | Ch. 5, 6, 9, 13, 14 | Planned |
| **Phase 2 — Foundations & TTS Core** | Ch. 1, 2, 3, 7, 8, 10, 11, 12, 15 | Planned |
| **Phase 3 — Production, Frontier & Agents** | Ch. 16–20, 22–28 | Planned |
