"""Tests for static textbook website builder (scripts/build_site.py)."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]


def _load_build_site():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_site"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_site_and_verify_zero_broken_internal_links(tmp_path: Path) -> None:
    mod = _load_build_site()
    out_dir = tmp_path / "site"
    mod.build_site(out_dir=out_dir, execute_notebooks=False)

    expected_pages = [
        "index.html",
        "references.html",
        "progress.html",
        "chapters/chapter-01.html",
        "chapters/chapter-02.html",
        "chapters/chapter-03.html",
        "chapters/chapter-04.html",
        "chapters/chapter-05.html",
        "chapters/chapter-06.html",
        "chapters/chapter-07.html",
        "chapters/chapter-08.html",
        "chapters/chapter-09.html",
        "chapters/chapter-10.html",
        "chapters/chapter-11.html",
        "chapters/chapter-12.html",
        "chapters/chapter-13.html",
        "chapters/chapter-14.html",
        "chapters/chapter-15.html",
        "chapters/chapter-16.html",
        "chapters/chapter-17.html",
        "chapters/chapter-18.html",
        "chapters/chapter-19.html",
        "chapters/chapter-20.html",
        "chapters/chapter-21.html",
        "chapters/chapter-22.html",
        "chapters/chapter-23.html",
        "chapters/chapter-24.html",
        "chapters/chapter-25.html",
        "chapters/chapter-26.html",
        "chapters/chapter-27.html",
        "chapters/chapter-28.html",
        "part-05-indic.html",
        "chapter-19-report-template.html",
        "recipes.html",
        "notebooks/phase-01.html",
        "notebooks/phase-02.html",
        "notebooks/phase-03.html",
        "notebooks/phase-04.html",
        "notebooks/phase-05.html",
        "notebooks/phase-06.html",
        "diagrams-view/00-curriculum-roadmap.html",
        "diagrams-view/p1-dsp-feature-pipeline.html",
        "diagrams-view/01-wav2vec2-hubert.html",
        "diagrams-view/02-whisper.html",
        "diagrams-view/03-conformer.html",
        "diagrams-view/04-rnnt.html",
        "diagrams-view/05-tacotron2.html",
        "diagrams-view/06-fastspeech2.html",
        "diagrams-view/07-vits.html",
        "diagrams-view/08-hifigan.html",
        "diagrams-view/09-tdt.html",
        "diagrams-view/10-cosyvoice-maskgct.html",
        "diagrams-view/11-moshi-mimi.html",
        "diagrams/00-curriculum-roadmap.html",
        "diagrams/p1-dsp-feature-pipeline.html",
        "diagrams/01-wav2vec2-hubert.html",
        "diagrams/02-whisper.html",
        "diagrams/03-conformer.html",
        "diagrams/04-rnnt.html",
        "diagrams/05-tacotron2.html",
        "diagrams/06-fastspeech2.html",
        "diagrams/07-vits.html",
        "diagrams/08-hifigan.html",
        "diagrams/09-tdt.html",
        "diagrams/10-cosyvoice-maskgct.html",
        "diagrams/11-moshi-mimi.html",
        "search-index.json",
        "search-index.js",
    ]
    for rel in expected_pages:
        assert (out_dir / rel).is_file(), f"Missing generated page: {rel}"

    # Verify interactive textbook components, populated sidebar navigation, and zero leaked placeholders
    ch1 = (out_dir / "chapters" / "chapter-01.html").read_text(encoding="utf-8")
    assert "data-w1-action=" in ch1
    assert "Sections 3, 4, and 5" in ch1
    assert 'class="quiz-answer"' in ch1
    assert "chapters/chapter-02.html" in ch1
    assert "chapters/chapter-09.html" in ch1
    assert "diagrams-view/00-curriculum-roadmap.html" in ch1
    assert "diagrams-view/04-rnnt.html" in ch1
    assert "ZZZ" not in ch1

    ch2 = (out_dir / "chapters" / "chapter-02.html").read_text(encoding="utf-8")
    assert "w2-hz-slider" in ch2
    assert "( rfft )" not in ch2
    assert "ZZZ" not in ch2

    ch4 = (out_dir / "chapters" / "chapter-04.html").read_text(encoding="utf-8")
    assert "&lt;blank&gt;" in ch4
    ch4_soup = BeautifulSoup(ch4, "html.parser")
    toc_links = ch4_soup.select(".toc-links a")
    assert any("<blank>" in a.get_text() for a in toc_links)
    assert ch4_soup.find("blank") is None

    # Verify Chapter 5 gold-standard 3-level expansion (Phase 1)
    ch5_soup = BeautifulSoup((out_dir / "chapters" / "chapter-05.html").read_text(encoding="utf-8"), "html.parser")
    assert len(ch5_soup.select(".level-journey-banner")) == 1
    assert len(ch5_soup.select('section[data-min-level="intermediate"]')) == 1
    assert len(ch5_soup.select('section[data-min-level="advanced"]')) == 1
    assert len(ch5_soup.select(".story-card")) >= 1
    assert len(ch5_soup.select(".analogy-card")) >= 1
    assert len(ch5_soup.select(".summary-card")) >= 1
    assert len(ch5_soup.select("figure.editorial-fig svg")) == 3
    assert len(ch5_soup.select("figure.editorial-illustration img")) == 1
    assert len(ch5_soup.select("audio.demo-audio")) == 1
    assert len(ch5_soup.select(".term-tip[data-def]")) >= 4
    assert len(ch5_soup.select(".glossary-card")) >= 5
    assert len(ch5_soup.select(".code-fold")) >= 1
    assert len(ch5_soup.select(".code-output-wrap")) >= 1
    assert "w5-attn-matrix" in str(ch5_soup)
    assert (out_dir / "assets" / "audio" / "ch05_hindi_s2t.wav").is_file()
    assert (out_dir / "assets" / "images" / "ch05_cross_attention_walkthrough.svg").is_file()

    # Verify Chapter 6 3-level expansion (Phase 1)
    ch6_soup = BeautifulSoup((out_dir / "chapters" / "chapter-06.html").read_text(encoding="utf-8"), "html.parser")
    assert len(ch6_soup.select(".level-journey-banner")) == 1
    assert len(ch6_soup.select('section[data-min-level="intermediate"]')) == 1
    assert len(ch6_soup.select('section[data-min-level="advanced"]')) == 1
    assert len(ch6_soup.select(".analogy-card")) >= 1
    assert len(ch6_soup.select(".code-fold")) >= 1
    assert len(ch6_soup.select(".code-output-wrap")) >= 1
    assert len(ch6_soup.select(".glossary-card")) >= 5
    assert (out_dir / "assets" / "images" / "ch06_ssl_receptive_field.svg").is_file()

    ch9 = (out_dir / "chapters" / "chapter-09.html").read_text(encoding="utf-8")
    assert 'class="editorial-fig"' in ch9
    assert 'class="quiz-answer"' in ch9
    assert "level-journey-banner" in ch9
    assert 'data-min-level="intermediate"' in ch9
    assert 'data-min-level="advanced"' in ch9
    assert "ch09_causal_vs_leaky.svg" in ch9
    assert "w9-rnnt-grid" in ch9
    assert "ZZZ" not in ch9

    ch13 = (out_dir / "chapters" / "chapter-13.html").read_text(encoding="utf-8")
    assert 'class="editorial-fig"' in ch13
    assert "level-journey-banner" in ch13
    assert 'data-min-level="intermediate"' in ch13
    assert 'data-min-level="advanced"' in ch13
    assert "ch13_mas_dp_trace.svg" in ch13
    assert "w13-grid-wrap" in ch13
    assert "diagrams-view/07-vits.html" in ch13
    assert "ZZZ" not in ch13

    ch14 = (out_dir / "chapters" / "chapter-14.html").read_text(encoding="utf-8")
    assert "level-journey-banner" in ch14
    assert 'data-min-level="intermediate"' in ch14
    assert 'data-min-level="advanced"' in ch14
    assert "ch14_rvq_residuals.svg" in ch14
    assert "w14-steps-slider" in ch14

    ch10 = (out_dir / "chapters" / "chapter-10.html").read_text(encoding="utf-8")
    assert "<code>$25</code>" in ch10
    assert "<code>$5</code>" in ch10
    assert "ZZZINLINECODE" not in ch10
    ch10_soup = BeautifulSoup(ch10, "html.parser")
    row_5 = next(tr for tr in ch10_soup.select("table tr") if "$5" in tr.get_text())
    assert len(row_5.find_all("td")) == 3

    for n in range(4, 29):
        ch_p_txt = (out_dir / "chapters" / f"chapter-{n:02d}.html").read_text(encoding="utf-8")
        assert 'class="editorial-fig"' in ch_p_txt
        assert "ZZZ" not in ch_p_txt
        assert "$$" not in ch_p_txt
        assert "&amp;lt;" not in ch_p_txt and "&amp;gt;" not in ch_p_txt, f"Double-escaped entities in Ch {n}"
        assert not any(0x0B80 <= ord(ch) <= 0x0BFF for ch in ch_p_txt), f"Unexpected Tamil codepoint in Ch {n}"
        ch_p_soup = BeautifulSoup(ch_p_txt, "html.parser")
        assert len(ch_p_soup.select(".quiz-item")) == 10, f"Chapter {n} expected 10 quiz items"
        assert len(ch_p_soup.select("table")) >= 1, f"Chapter {n} expected at least 1 table"
        min_details = 11 if n < 24 else 10
        assert len(ch_p_soup.select("details.quiz-answer")) >= min_details, f"Chapter {n} expected quiz + derivation details"
        for tr in ch_p_soup.select("table tr"):
            ths = tr.find_all("th")
            if ths:
                expected_cols = len(ths)
            tds = tr.find_all("td")
            if tds:
                assert len(tds) == expected_cols, f"Truncated table row in Chapter {n}: {tr.get_text()[:80]}"
        for details in ch_p_soup.select("details.quiz-answer"):
            body = details.select_one(".quiz-answer-body")
            assert body is not None, f"Missing .quiz-answer-body in Chapter {n}"
            assert "`" not in body.get_text(), f"Stray backtick inside raw HTML in Chapter {n}"
        prose_clone = BeautifulSoup(ch_p_txt, "html.parser")
        for tag in prose_clone(["code", "pre", "script", "style", "svg"]):
            tag.decompose()
        non_math = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]", "", prose_clone.get_text(), flags=re.DOTALL)
        unrendered = re.findall(r"[^\s]*(?:\$[^0-9\s]|\\(?:nabla|sigma|theta|mathcal|frac|lVert|rVert|text\{))[^\s]*", non_math)
        assert not unrendered, f"Unrendered LaTeX outside math delimiters in Ch {n}: {unrendered[:5]}"
        for code_el in ch_p_soup.select("code"):
            ct = code_el.get_text()
            assert not re.search(r"\\(?:sigma|theta|frac|mathcal|infty)\b", ct), f"Raw LaTeX inside <code> in Ch {n}: {ct}"
    assert "Upcoming Parts" not in ch1
    p5_html = (out_dir / "part-05-indic.html").read_text(encoding="utf-8")
    assert 'class="editorial-fig"' in p5_html
    assert "ZZZ" not in p5_html

    # Verify display-math inside <ol> preserves numbered list items in Chapter 11 & Chapter 16
    ch11_soup = BeautifulSoup((out_dir / "chapters" / "chapter-11.html").read_text(encoding="utf-8"), "html.parser")
    taco_ols = [ol for ol in ch11_soup.select("ol") if "Always-On" in ol.get_text()]
    assert len(taco_ols) == 1
    assert len(taco_ols[0].find_all("li", recursive=False)) == 3
    assert "three fatal production weaknesses" in ch11_soup.get_text()

    ch16_soup = BeautifulSoup((out_dir / "chapters" / "chapter-16.html").read_text(encoding="utf-8"), "html.parser")
    formal_details = next(d for d in ch16_soup.select("details.quiz-answer") if "Normalized Laplacian" in d.get_text())
    assert formal_details.select_one(".quiz-answer-body") is not None
    formal_ols = formal_details.select("ol")
    assert len(formal_ols) == 1
    assert len(formal_ols[0].find_all("li", recursive=False)) == 3

    ch18_txt = (out_dir / "chapters" / "chapter-18.html").read_text(encoding="utf-8")
    assert "fused INT8 GEMM kernels" in ch18_txt
    assert "mathbb{Z}_8" not in ch18_txt

    css = (out_dir / "assets" / "textbook.css").read_text(encoding="utf-8")
    assert ".highlight .k" in css
    assert '[data-theme="dark"] .highlight' in css
    assert ".shell, .shell.no-toc { grid-template-columns: minmax(0, 1fr); }" in css
    assert ".table-wrap" in css
    assert ".ef-accent-fill" in css
    assert ".prose th .katex, .prose th code" in css
    assert "text-transform: none;" in css
    assert "<style>" not in ch1

    js = (out_dir / "assets" / "textbook.js").read_text(encoding="utf-8")
    assert "themeRedraws" in js
    assert "escHtml" in js
    assert "syncDiagramFrames" in js
    assert "--color-ink: #eef0f5 !important;" in js
    assert "scheduleResize" in js
    assert "ensureActiveNavVisible" in js
    assert "sidebar-backdrop" in ch1
    assert "speech-ai-theme" in ch1
    tdt_standalone = (out_dir / "diagrams" / "09-tdt.html").read_text(encoding="utf-8")
    assert "speechai-standalone-dark" in tdt_standalone
    tdt_code_page = (out_dir / "code" / "src__speech_ai__phase6_frontier__tdt.html").read_text(encoding="utf-8")
    assert "Back to 21. TDT Transducers" in tdt_code_page
    assert 'nav-link active" href="../chapters/chapter-21.html"' in tdt_code_page

    # Verify 3-level reading system (Beginner / Intermediate / Advanced), progress tracker & Plain-English guides
    assert 'id="mode-beginner"' in ch1
    assert 'id="mode-intermediate"' in ch1
    assert 'id="mode-advanced"' in ch1
    assert "speech-ai-reading-level" in js
    assert "speech-ai-completed-chapters" in js
    assert "chapter-complete-btn" in ch1
    assert "plain-english-card" in css
    assert "math-fold-toggle" in css
    assert "code-fold-toggle" in css
    prog_html = (out_dir / "progress.html").read_text(encoding="utf-8")
    assert 'id="progress-dashboard"' in prog_html
    assert 'id="progress-reset-btn"' in prog_html
    for n in range(1, 29):
        cn_soup = BeautifulSoup((out_dir / "chapters" / f"chapter-{n:02d}.html").read_text(encoding="utf-8"), "html.parser")
        assert len(cn_soup.select(".plain-english-card")) >= 1, f"Chapter {n} missing Plain-English guide card"

    # Verify Chapter 4 gold-standard 3-level pilot (Phase 0 refined)
    ch4_pilot = BeautifulSoup((out_dir / "chapters" / "chapter-04.html").read_text(encoding="utf-8"), "html.parser")
    assert len(ch4_pilot.select(".story-card")) >= 1, "Chapter 4 should have an opening story card"
    assert len(ch4_pilot.select(".why-card")) >= 1, "Chapter 4 should have a why-this-matters card"
    assert len(ch4_pilot.select(".analogy-card")) >= 1, "Chapter 4 should have an everyday analogy card"
    assert len(ch4_pilot.select(".summary-card")) >= 1, "Chapter 4 should have a closing summary card"
    assert len(ch4_pilot.select(".use-case-card")) >= 3, "Chapter 4 should have use-case cards"
    assert len(ch4_pilot.select(".level-journey-banner")) == 1, "Chapter 4 should display the 3-level journey banner"
    assert len(ch4_pilot.select('section[data-min-level="intermediate"]')) == 1
    assert len(ch4_pilot.select('section[data-min-level="advanced"]')) == 1
    assert len(ch4_pilot.select("figure.editorial-fig svg")) == 3, "Chapter 4 should render 3 inline SVG diagrams"
    assert len(ch4_pilot.select("figure.editorial-illustration img")) == 3, "Chapter 4 should render 3 editorial illustrations/walkthrough"
    assert len(ch4_pilot.select("audio.demo-audio")) == 1, "Chapter 4 should include playable real audio demo"
    assert len(ch4_pilot.select(".term-tip[data-def]")) >= 4, "Chapter 4 should include inline glossary tooltips"
    assert len(ch4_pilot.select(".glossary-card")) >= 5, "Chapter 4 should include a Key Terms Glossary"
    assert len(ch4_pilot.select(".code-fold")) >= 1, "Chapter 4 should include a collapsible inline Python walkthrough"
    assert len(ch4_pilot.select(".code-output-wrap")) >= 1, "Chapter 4 should include an Expected Output block"
    assert len(ch4_pilot.select(".math-fold-eq")) >= 1, "Chapter 4 should fold standalone formulas"
    assert len(ch4_pilot.select(".math-tag")) >= 2, "Chapter 4 numerical quiz items should carry math-tag"
    assert (out_dir / "assets" / "audio" / "ch04_cat_sample.wav").is_file()
    assert (out_dir / "assets" / "images" / "ch04_flipbook_analogy.jpg").is_file()
    assert (out_dir / "assets" / "images" / "ch04_fast_vs_slow.jpg").is_file()
    assert (out_dir / "assets" / "images" / "ch04_real_walkthrough.svg").is_file()
    for fc in ch4_pilot.select("figcaption"):
        assert "`" not in fc.get_text(), f"Raw backtick in Ch. 4 figcaption: {fc.get_text()}"
    assert "w4-seq-input" in str(ch4_pilot), "Chapter 4 must retain its interactive CTC widget"
    ch21_soup = BeautifulSoup((out_dir / "chapters" / "chapter-21.html").read_text(encoding="utf-8"), "html.parser")
    assert len(ch21_soup.select(".level-journey-banner")) == 1, "Chapter 21 should display the 3-level journey banner"
    assert len(ch21_soup.select('section[data-min-level="intermediate"]')) == 1
    assert len(ch21_soup.select('section[data-min-level="advanced"]')) == 1
    assert len(ch21_soup.select(".story-card")) >= 1, "Chapter 21 should have an opening story card"
    assert len(ch21_soup.select(".why-card")) >= 1, "Chapter 21 should have a why-this-matters card"
    assert len(ch21_soup.select(".analogy-card")) >= 1, "Chapter 21 should have an everyday analogy card"
    assert len(ch21_soup.select(".summary-card")) >= 1, "Chapter 21 should have a closing summary card"
    assert len(ch21_soup.select(".use-case-card")) >= 3, "Chapter 21 should have use-case cards"
    assert len(ch21_soup.select(".term-tip[data-def]")) >= 3, "Chapter 21 should include inline glossary tooltips"
    assert len(ch21_soup.select(".glossary-card")) >= 6, "Chapter 21 should include a Key Terms Glossary"
    assert len(ch21_soup.select(".code-fold")) >= 1, "Chapter 21 should include collapsible inline Python"
    assert len(ch21_soup.select(".code-output-wrap")) >= 1, "Chapter 21 should include Expected Output"
    assert len(ch21_soup.select("figure.editorial-fig svg")) == 4, "Chapter 21 should render all 4 inline SVG diagrams"
    assert len(ch21_soup.select("figure.editorial-fig svg rect.ef-card-accent")) >= 4
    for fc in ch21_soup.select("figcaption"):
        assert "`" not in fc.get_text(), f"Raw backtick in figcaption: {fc.get_text()}"
    assert len(ch21_soup.select(".math-fold-trace")) >= 1, "Chapter 21 should fold its worked trace in Simple mode"
    assert len(ch21_soup.select(".math-fold-eq")) >= 1, "Chapter 21 should fold standalone formulas in Simple mode"
    assert len(ch21_soup.select(".math-tag")) >= 1, "Chapter 21 calculation quiz items should carry math-tag"
    assert "factorization assumption" in ch21_soup.get_text().lower()
    assert "dur_logits[..., 1:]" in ch21_soup.get_text()

    # Verify Phase 5 consolidated Part V Indic track (en/hi/te 3-Level Edition)
    p5_soup = BeautifulSoup((out_dir / "part-05-indic.html").read_text(encoding="utf-8"), "html.parser")
    assert len(p5_soup.select(".level-journey-banner")) == 1
    assert len(p5_soup.select('section[data-min-level="intermediate"]')) == 1
    assert len(p5_soup.select('section[data-min-level="advanced"]')) == 1
    assert len(p5_soup.select(".story-card")) >= 1
    assert len(p5_soup.select(".why-card")) >= 1
    assert len(p5_soup.select(".analogy-card")) >= 1
    assert len(p5_soup.select(".summary-card")) >= 1
    assert len(p5_soup.select(".glossary-card")) >= 6
    assert len(p5_soup.select(".term-tip[data-def]")) >= 4
    assert len(p5_soup.select(".code-fold")) >= 1
    assert len(p5_soup.select(".code-output-wrap")) >= 1
    assert not any(0x0B80 <= ord(ch) <= 0x0BFF for ch in str(p5_soup))
    for rel_asset in [
        "assets/audio/p5_en_sample.wav",
        "assets/audio/p5_hi_sample.wav",
        "assets/audio/p5_te_sample.wav",
        "assets/images/p5_typology_en_hi_te.svg",
        "assets/images/p5_unicode_nfc_nfd.svg",
        "assets/images/p5_codeswitch_native_vs_roman.svg",
        "assets/images/p5_multilingual_asr_pipeline.svg",
        "assets/images/p5_multilingual_tts_pipeline.svg",
    ]:
        assert (out_dir / rel_asset).is_file(), f"Missing Phase 5 asset: {rel_asset}"

    # Verify Phase 4 3-level chapters (Ch 16, 17, 18, 19, 20) + real audio/SVG assets
    for n in [16, 17, 18, 19, 20]:
        cn = BeautifulSoup((out_dir / "chapters" / f"chapter-{n:02d}.html").read_text(encoding="utf-8"), "html.parser")
        assert len(cn.select(".level-journey-banner")) == 1, f"Chapter {n} missing 3-level journey banner"
        assert len(cn.select('section[data-min-level="intermediate"]')) == 1, f"Chapter {n} missing intermediate section"
        assert len(cn.select('section[data-min-level="advanced"]')) == 1, f"Chapter {n} missing advanced section"
        assert len(cn.select(".story-card")) >= 1, f"Chapter {n} missing story card"
        assert len(cn.select(".why-card")) >= 1, f"Chapter {n} missing why card"
        assert len(cn.select(".analogy-card")) >= 1, f"Chapter {n} missing analogy card"
        assert len(cn.select(".summary-card")) >= 1, f"Chapter {n} missing summary card"
        assert len(cn.select(".glossary-card")) >= 6, f"Chapter {n} missing glossary cards"
        assert len(cn.select(".code-fold")) >= 1, f"Chapter {n} missing collapsible inline Python"
        assert len(cn.select(".code-output-wrap")) >= 1, f"Chapter {n} missing Expected Output"
        assert len(cn.select(".term-tip[data-def]")) >= 4, f"Chapter {n} missing glossary tooltips"
        for gdd in cn.select(".glossary-card dd"):
            assert "`" not in gdd.get_text(), f"Raw backtick in Ch. {n} glossary: {gdd.get_text()}"
    for rel_asset in [
        "assets/audio/ch16_two_speaker_meeting.wav",
        "assets/images/ch16_meeting_timeline.svg",
        "assets/images/ch17_tail_latency_dist.svg",
        "assets/images/ch18_int8_vs_fp32_bar.svg",
        "assets/images/ch20_capstone_latency_bars.svg",
    ]:
        assert (out_dir / rel_asset).is_file(), f"Missing Phase 4 asset: {rel_asset}"
    ch19_txt = (out_dir / "chapters" / "chapter-19.html").read_text(encoding="utf-8")
    assert "dfaf3a564bbc" in ch19_txt and "d0d3fc700fce" in ch19_txt

    # Verify Phase 3 3-level chapters (Ch 1, 2, 3) + real audio/SVG assets
    for n in [1, 2, 3]:
        cn = BeautifulSoup((out_dir / "chapters" / f"chapter-{n:02d}.html").read_text(encoding="utf-8"), "html.parser")
        assert len(cn.select(".level-journey-banner")) == 1, f"Chapter {n} missing 3-level journey banner"
        assert len(cn.select('section[data-min-level="intermediate"]')) == 1, f"Chapter {n} missing intermediate section"
        assert len(cn.select('section[data-min-level="advanced"]')) == 1, f"Chapter {n} missing advanced section"
        assert len(cn.select(".story-card")) >= 1, f"Chapter {n} missing story card"
        assert len(cn.select(".why-card")) >= 1, f"Chapter {n} missing why card"
        assert len(cn.select(".analogy-card")) >= 1, f"Chapter {n} missing analogy card"
        assert len(cn.select(".summary-card")) >= 1, f"Chapter {n} missing summary card"
        assert len(cn.select(".glossary-card")) >= 6, f"Chapter {n} missing glossary cards"
        assert len(cn.select(".code-fold")) >= 1, f"Chapter {n} missing collapsible inline Python"
        assert len(cn.select(".code-output-wrap")) >= 1, f"Chapter {n} missing Expected Output"
        assert len(cn.select(".term-tip[data-def]")) >= 4, f"Chapter {n} missing glossary tooltips"
        assert len(cn.select(".quiz-item")) == 10, f"Chapter {n} expected 10 quiz items"
        assert not any(0x0B80 <= ord(ch) <= 0x0BFF for ch in str(cn)), f"Unexpected Tamil codepoint in Ch {n}"
        for fc in cn.select("figcaption"):
            assert "`" not in fc.get_text(), f"Raw backtick in Ch. {n} figcaption: {fc.get_text()}"
    for rel_asset in [
        "assets/audio/ch01_hello_16k.wav",
        "assets/audio/ch01_hello_clipped.wav",
        "assets/audio/ch01_hello_8bit.wav",
        "assets/audio/ch03_clean_speech.wav",
        "assets/audio/ch03_noisy_speech.wav",
        "assets/audio/ch03_wiener_speech.wav",
        "assets/audio/ch03_reverb_speech.wav",
        "assets/images/ch01_digitization_walkthrough.svg",
        "assets/images/ch02_hello_5stage_pipeline.svg",
        "assets/images/ch03_filter_responses.svg",
    ]:
        assert (out_dir / rel_asset).is_file(), f"Missing Phase 3 asset: {rel_asset}"

    # Verify Phase 2 3-level chapters (Ch 7, 8, 10, 11, 12, 15) + new audio/SVG assets
    for n in [7, 8, 10, 11, 12, 15]:
        cn = BeautifulSoup((out_dir / "chapters" / f"chapter-{n:02d}.html").read_text(encoding="utf-8"), "html.parser")
        assert len(cn.select(".level-journey-banner")) == 1, f"Chapter {n} missing 3-level journey banner"
        assert len(cn.select('section[data-min-level="intermediate"]')) == 1, f"Chapter {n} missing intermediate section"
        assert len(cn.select('section[data-min-level="advanced"]')) == 1, f"Chapter {n} missing advanced section"
        assert len(cn.select(".story-card")) >= 1, f"Chapter {n} missing story card"
        assert len(cn.select(".analogy-card")) >= 1, f"Chapter {n} missing analogy card"
        assert len(cn.select(".summary-card")) >= 1, f"Chapter {n} missing summary card"
        assert len(cn.select(".glossary-card")) >= 6, f"Chapter {n} missing glossary cards"
        assert len(cn.select(".code-fold")) >= 1, f"Chapter {n} missing collapsible inline Python"
        assert len(cn.select(".code-output-wrap")) >= 1, f"Chapter {n} missing Expected Output"
    for rel_asset in [
        "assets/images/ch07_lora_vs_full.svg",
        "assets/images/ch08_unicode_nfc_bytes.svg",
        "assets/images/ch10_schwa_two_pass.svg",
        "assets/images/ch11_tts_pipeline_comparison.svg",
        "assets/images/ch12_griffin_lim_sc_curve.svg",
        "assets/images/ch15_speaker_conditioning.svg",
        "assets/audio/ch10_telugu_palu_vs_paalu.wav",
        "assets/audio/ch12_orig_speech.wav",
        "assets/audio/ch12_zero_phase.wav",
        "assets/audio/ch12_griffin_lim.wav",
    ]:
        assert (out_dir / rel_asset).is_file(), f"Missing Phase 2 asset: {rel_asset}"
    # Guard Part A technical accuracy phrases + Ch. 13 table pipe fix
    assert "non-monotonic source-to-target alignment" in (out_dir / "chapters" / "chapter-05.html").read_text(encoding="utf-8")
    ch9_txt = (out_dir / "chapters" / "chapter-09.html").read_text(encoding="utf-8")
    assert "no autoregressive label-history network" in ch9_txt
    assert "multiple non-blank tokens" in ch9_txt
    ch13_txt = (out_dir / "chapters" / "chapter-13.html").read_text(encoding="utf-8")
    assert "contains no phase information" in ch13_txt
    assert "`-sum log" not in ch13_txt
    ch14_txt = (out_dir / "chapters" / "chapter-14.html").read_text(encoding="utf-8")
    assert "remaining residual error" in ch14_txt
    assert "OT-CFM" in ch14_txt

    idx_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "Part VII — Speech Understanding" in idx_html
    assert "Part VIII — Real-Time Voice Agents" in idx_html
    assert "Six-Part Map" not in idx_html
    roadmap_html = (out_dir / "diagrams" / "00-curriculum-roadmap.html").read_text(encoding="utf-8")
    assert "EN · HI · TA · TE" not in roadmap_html
    assert "EN·HI·TA·TE" not in roadmap_html
    assert "Ch. 27–28" in roadmap_html
    ch28_txt = (out_dir / "chapters" / "chapter-28.html").read_text(encoding="utf-8")
    assert "../progress.html" in ch28_txt

    search_txt = (out_dir / "search-index.json").read_text(encoding="utf-8")
    assert "<blank>" in search_txt
    assert "&lt;blank&gt;" not in search_txt

    nb6_txt = (out_dir / "notebooks" / "phase-06.html").read_text(encoding="utf-8")
    assert "`$S^3$`" not in nb6_txt
    assert "$S^3$" not in nb6_txt
    expected_widgets = {
        3: "w3-thresh-slider",
        4: "w4-seq-input",
        5: "w5-attn-matrix",
        7: "w7-po-slider",
        9: "w9-rnnt-grid",
        11: "w11-dc-slider",
        13: "w13-grid-wrap",
        14: "w14-steps-slider",
        18: "w18-outlier-slider",
    }
    for ch_num, dom_id in expected_widgets.items():
        ch_html = (out_dir / "chapters" / f"chapter-{ch_num:02d}.html").read_text(encoding="utf-8")
        assert dom_id in ch_html, f"Chapter {ch_num} missing interactive widget #{dom_id}"
        assert 'class="dsp-lab-card"' in ch_html
        assert dom_id in js, f"textbook.js missing initializer for #{dom_id}"

    ch20_txt = (out_dir / "chapters" / "chapter-20.html").read_text(encoding="utf-8")
    assert "chapters/chapter-21.html" in ch20_txt

    recipes_html = (out_dir / "recipes.html").read_text(encoding="utf-8")
    assert "01_whisper_lora_fleurs_indic.html" in recipes_html
    for slug in [
        "recipes___common",
        "recipes__01_whisper_lora_fleurs_indic",
        "recipes__02_xlsr_ctc_indic",
        "recipes__03_tts_acoustic_vocoder_check",
        "src__speech_ai__phase6_frontier__tdt",
        "src__speech_ai__phase6_frontier__semantic_tts",
        "src__speech_ai__phase6_frontier__full_duplex",
        "labs__part_06__chapter_21_tdt",
        "labs__part_06__chapter_22_semantic_tts",
        "labs__part_06__chapter_23_full_duplex",
    ]:
        assert (out_dir / "code" / f"{slug}.html").exists(), f"Missing recipe/frontier code page {slug}.html"

    # Verify every internal link, iframe, stylesheet, and local script resolves cleanly
    for html_file in sorted(out_dir.rglob("*.html")):
        if html_file.parent.name == "diagrams":
            continue
        soup = BeautifulSoup(html_file.read_text(encoding="utf-8"), "html.parser")
        for tag, attr in [("a", "href"), ("iframe", "src"), ("link", "href"), ("script", "src"), ("img", "src"), ("audio", "src")]:
            for el in soup.find_all(tag):
                val = el.get(attr)
                if not val or val.startswith(("http://", "https://", "mailto:", "#", "data:")):
                    continue
                target_path, _, anchor = val.partition("#")
                resolved = (html_file.parent / target_path).resolve()
                assert resolved.exists(), f"{html_file.relative_to(out_dir)}: broken {tag}[{attr}]={val}"
                if anchor and resolved.suffix == ".html":
                    target_soup = BeautifulSoup(resolved.read_text(encoding="utf-8"), "html.parser")
                    assert target_soup.find(id=anchor) is not None, (
                        f"{html_file.relative_to(out_dir)}: missing anchor #{anchor} in {target_path}"
                    )
