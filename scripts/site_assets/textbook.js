/* Learn Speech AI — Textbook Interactivity & Web Audio DSP Playground */
(function () {
  // 1. Theme toggle
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("speech-ai-theme") || "light";
  root.setAttribute("data-theme", savedTheme);

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  const themeBtn = document.getElementById("theme-toggle");
  const themeRedraws = [];
  function onThemeRedraw(fn) {
    themeRedraws.push(fn);
    fn();
  }
  function getThemePalette() {
    const cs = getComputedStyle(document.documentElement);
    const read = (k, fb) => (cs.getPropertyValue(k) || fb).trim();
    return {
      bgPage: read("--bg-page", "#faf8f4"),
      bgCard: read("--bg-card", "#ffffff"),
      ink: read("--ink", "#222533"),
      muted: read("--muted", "#4f5d75"),
      soft: read("--soft", "#5a6580"),
      rule: read("--rule", "rgba(45,49,66,0.12)"),
      ruleStrong: read("--rule-strong", "rgba(45,49,66,0.24)"),
      accent: read("--accent", "#bf4520"),
      accentTint: read("--bg-accent-tint", "rgba(191,69,32,0.08)"),
      link: read("--link", "#2e5aa8"),
      linkTint: read("--bg-link-tint", "rgba(46,90,168,0.08)"),
    };
  }
  function prepCanvas(canvas, minH) {
    if (!canvas || !canvas.getContext) return null;
    const cw = Math.max(canvas.clientWidth || 640, 260);
    const ch = Math.max(canvas.clientHeight || minH || 150, minH || 120);
    canvas.width = cw * 2;
    canvas.height = ch * 2;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    return { ctx, w: cw, h: ch, pal: getThemePalette() };
  }
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      themeRedraws.forEach((fn) => fn());
    }, 120);
  });
  function syncDiagramFrames() {
    const isDark = root.getAttribute("data-theme") === "dark";
    document.querySelectorAll("iframe.diagram-frame").forEach((frame) => {
      const resizeFrame = (doc) => {
        try {
          if (!doc || !doc.body || !doc.documentElement) return;
          const content = doc.querySelector(".container") || doc.body;
          const cs = doc.defaultView ? doc.defaultView.getComputedStyle(doc.body) : null;
          const padTop = cs ? parseFloat(cs.paddingTop) || 0 : 24;
          const padBot = cs ? parseFloat(cs.paddingBottom) || 0 : 24;
          const contentH = content.getBoundingClientRect().height + padTop + padBot;
          const targetH = Math.max(460, Math.ceil(contentH) + 8);
          const curH = parseFloat(frame.style.height) || 0;
          if (Math.abs(targetH - curH) > 2) {
            frame.style.height = targetH + "px";
          }
        } catch (_) {}
      };
      let rafId = 0;
      const scheduleResize = (doc) => {
        if (rafId) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          resizeFrame(doc);
        });
      };
      const applyToFrame = () => {
        try {
          const doc = frame.contentDocument || (frame.contentWindow && frame.contentWindow.document);
          if (!doc || !doc.head || !doc.documentElement) return;
          doc.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
          let styleEl = doc.getElementById("speechai-frame-sync");
          if (!styleEl) {
            styleEl = doc.createElement("style");
            styleEl.id = "speechai-frame-sync";
            doc.head.appendChild(styleEl);
          }
          const darkCss = isDark
            ? `
              :root {
                --color-paper: #1d202b !important;
                --color-paper-2: #252938 !important;
                --color-ink: #eef0f5 !important;
                --color-muted: #d0d5e2 !important;
                --color-soft: #aeb6ca !important;
                --color-rule: rgba(245,245,245,0.14) !important;
                --color-rule-solid: rgba(245,245,245,0.26) !important;
                --color-accent: #f08a59 !important;
                --color-accent-tint: rgba(240,138,89,0.12) !important;
                --color-link: #739fdf !important;
              }
              html, body { background: #1d202b !important; color: #eef0f5 !important; }
              h1, h2, h3, .card h3 { color: #eef0f5 !important; }
              .subtitle, .card ul, .footer { color: #d0d5e2 !important; }
              .header-eyebrow, .card-eyebrow { color: #aeb6ca !important; }
              .card { background: #252938 !important; border-color: rgba(245,245,245,0.14) !important; }
              .card-header { border-bottom-color: rgba(245,245,245,0.12) !important; }
              .card li::before { color: rgba(245,245,245,0.35) !important; }
              svg rect[fill="#f5f5f5"] { fill: #1d202b !important; }
              svg rect[fill="#ffffff"] { fill: #252938 !important; }
              svg rect[fill="#ececec"] { fill: #252938 !important; }
              svg rect[fill="rgba(45,49,66,0.02)"] { fill: rgba(255,255,255,0.03) !important; }
              svg rect[fill="rgba(45,49,66,0.04)"] { fill: rgba(255,255,255,0.05) !important; }
              svg rect[stroke="#2d3142"] { stroke: #969fb5 !important; }
              svg rect[stroke="rgba(45,49,66,0.10)"] { stroke: rgba(245,245,245,0.14) !important; }
              svg rect[stroke="rgba(45,49,66,0.35)"] { stroke: rgba(245,245,245,0.38) !important; }
              svg rect[stroke="rgba(79,93,117,0.4)"], svg rect[stroke="rgba(79,93,117,0.45)"] { stroke: rgba(208,213,226,0.42) !important; }
              svg line[stroke="rgba(45,49,66,0.10)"] { stroke: rgba(245,245,245,0.16) !important; }
              svg text[fill="#2d3142"] { fill: #eef0f5 !important; }
              svg text[fill="#4f5d75"] { fill: #d0d5e2 !important; }
              svg text[fill="#5a6580"] { fill: #aeb6ca !important; }
              svg text[fill="#bf4520"] { fill: #f08a59 !important; }
              svg text[fill="#2e5aa8"] { fill: #739fdf !important; }
              svg path[stroke="#2d3142"], svg line[stroke="#2d3142"], svg rect[stroke="#2d3142"] { stroke: #b8c0d4 !important; }
              svg path[stroke="#bf4520"], svg line[stroke="#bf4520"], svg rect[stroke="#bf4520"] { stroke: #f08a59 !important; }
              svg path[stroke="#2e5aa8"], svg line[stroke="#2e5aa8"], svg rect[stroke="#2e5aa8"] { stroke: #739fdf !important; }
              svg path[stroke="#4f5d75"], svg line[stroke="#4f5d75"] { stroke: #aeb6ca !important; }
              svg marker polygon[fill="#2d3142"] { fill: #b8c0d4 !important; }
              svg marker polygon[fill="#4f5d75"] { fill: #aeb6ca !important; }
              svg marker polygon[fill="#bf4520"] { fill: #f08a59 !important; }
              svg marker polygon[fill="#2e5aa8"] { fill: #739fdf !important; }
            `
            : "";
          styleEl.textContent = `
            body { padding: 1.5rem 1.25rem !important; min-height: 0 !important; }
            .diagram-container { overflow-x: auto !important; -webkit-overflow-scrolling: touch; overscroll-behavior-x: contain; }
            svg { min-width: 0 !important; width: 100% !important; height: auto !important; }
            @media (max-width: 680px) {
              svg { min-width: 720px !important; width: 720px !important; height: auto !important; }
            }
            ${darkCss}
          `;
          scheduleResize(doc);
          setTimeout(() => scheduleResize(doc), 150);
          setTimeout(() => scheduleResize(doc), 450);
          if (doc.fonts && doc.fonts.ready) {
            doc.fonts.ready.then(() => scheduleResize(doc)).catch(() => {});
          }
        } catch (_) {}
      };
      if (!frame.dataset.syncHooked) {
        frame.dataset.syncHooked = "1";
        frame.addEventListener("load", applyToFrame);
      }
      applyToFrame();
    });
  }
  if (themeBtn) {
    const syncLabel = () => {
      themeBtn.textContent = root.getAttribute("data-theme") === "dark" ? "Paper" : "Dark";
    };
    syncLabel();
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("speech-ai-theme", next);
      syncLabel();
      themeRedraws.forEach((fn) => fn());
    });
  }
  onThemeRedraw(syncDiagramFrames);

  // 1b. 3-Level Reading Switcher (Beginner / Intermediate / Advanced) + inline fold toggles
  const READING_LEVEL_KEY = "speech-ai-reading-level";
  const READING_MODE_KEY = "speech-ai-reading-mode";
  const levelBtns = Array.from(document.querySelectorAll(".mode-btn[data-reading-level]"));
  function normalizeLevel(lv) {
    if (lv === "beginner" || lv === "intermediate" || lv === "advanced") return lv;
    if (lv === "full") return "advanced";
    return "beginner";
  }
  function setReadingLevel(level, resetFolds) {
    const next = normalizeLevel(level);
    root.setAttribute("data-reading-level", next);
    root.setAttribute("data-reading-mode", next === "advanced" ? "full" : "simple");
    try {
      localStorage.setItem(READING_LEVEL_KEY, next);
      localStorage.setItem(READING_MODE_KEY, next === "advanced" ? "full" : "simple");
    } catch (_) {}
    levelBtns.forEach((b) => {
      const isActive = b.getAttribute("data-reading-level") === next;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-pressed", isActive ? "true" : "false");
    });
    if (resetFolds) {
      if (next !== "advanced") {
        document.querySelectorAll(".math-fold").forEach((wrap) => {
          wrap.classList.remove("is-open");
          const t = wrap.querySelector(".math-fold-toggle");
          if (t) {
            t.setAttribute("aria-expanded", "false");
            const lbl = t.querySelector(".math-fold-label");
            if (lbl) {
              lbl.textContent = wrap.classList.contains("math-fold-trace")
                ? "Show step-by-step calculation trace"
                : "Show formula";
            }
          }
        });
      }
      if (next === "beginner") {
        document.querySelectorAll(".code-fold").forEach((wrap) => {
          wrap.classList.remove("is-open");
          const t = wrap.querySelector(".code-fold-toggle");
          if (t) {
            t.setAttribute("aria-expanded", "false");
            const lbl = t.querySelector(".code-fold-label");
            if (lbl) lbl.textContent = "Show Python walkthrough & expected output";
          }
        });
      }
    }
  }
  const initialLevel = (function () {
    try {
      return root.getAttribute("data-reading-level") || localStorage.getItem(READING_LEVEL_KEY) || localStorage.getItem(READING_MODE_KEY) || "beginner";
    } catch (_) {
      return "beginner";
    }
  })();
  setReadingLevel(initialLevel, false);
  levelBtns.forEach((btn) => {
    btn.addEventListener("click", () => setReadingLevel(btn.getAttribute("data-reading-level"), true));
  });

  document.querySelectorAll(".math-fold-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const wrap = btn.closest(".math-fold");
      if (!wrap) return;
      const open = wrap.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      const lbl = btn.querySelector(".math-fold-label");
      if (lbl) {
        if (wrap.classList.contains("math-fold-trace")) {
          lbl.textContent = open ? "Hide calculation trace" : "Show step-by-step calculation trace";
        } else {
          lbl.textContent = open ? "Hide formula" : "Show formula";
        }
      }
    });
  });

  document.querySelectorAll(".code-fold-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const wrap = btn.closest(".code-fold");
      if (!wrap) return;
      const open = wrap.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      const lbl = btn.querySelector(".code-fold-label");
      if (lbl) {
        lbl.textContent = open ? "Hide Python walkthrough" : "Show Python walkthrough & expected output";
      }
    });
  });

  // 1b-extra. Teaser jump buttons, playable audio helper & inline terminology tooltips
  document.querySelectorAll(".level-jump-btn[data-jump-level]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetLv = btn.getAttribute("data-jump-level");
      setReadingLevel(targetLv, false);
    });
  });

  document.querySelectorAll(".audio-play-btn[data-audio-src]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const src = btn.getAttribute("data-audio-src");
      if (!src) return;
      const orig = btn.textContent;
      btn.textContent = "Playing…";
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        const res = await fetch(src);
        const buf = await res.arrayBuffer();
        const decoded = await ctx.decodeAudioData(buf);
        const node = ctx.createBufferSource();
        node.buffer = decoded;
        node.connect(ctx.destination);
        node.onended = () => {
          btn.textContent = orig;
          ctx.close().catch(() => {});
        };
        node.start(0);
      } catch (_) {
        const aud = btn.closest(".audio-demo-card")?.querySelector("audio");
        if (aud) aud.play().catch(() => {});
        setTimeout(() => { btn.textContent = orig; }, 600);
      }
    });
  });

  const tips = Array.from(document.querySelectorAll(".term-tip[data-def]"));
  if (tips.length > 0) {
    const pop = document.createElement("div");
    pop.className = "term-popover";
    pop.setAttribute("role", "tooltip");
    document.body.appendChild(pop);
    let activeTip = null;
    let lastFocusAt = 0;
    const hidePop = () => {
      pop.classList.remove("open");
      activeTip = null;
    };
    const showPop = (el) => {
      const term = el.getAttribute("data-term") || el.textContent.trim();
      const def = el.getAttribute("data-def") || "";
      pop.innerHTML = "<strong>" + escHtml(term) + "</strong>" + escHtml(def);
      pop.classList.add("open");
      const r = el.getBoundingClientRect();
      const pr = pop.getBoundingClientRect();
      const left = Math.max(12, Math.min(window.innerWidth - pr.width - 12, r.left + r.width / 2 - pr.width / 2));
      const top = r.top > pr.height + 16 ? r.top - pr.height - 8 : Math.min(window.innerHeight - pr.height - 12, r.bottom + 8);
      pop.style.left = left + "px";
      pop.style.top = top + "px";
      activeTip = el;
    };
    tips.forEach((el) => {
      el.addEventListener("pointerenter", () => showPop(el));
      el.addEventListener("mouseenter", () => showPop(el));
      el.addEventListener("mouseleave", hidePop);
      el.addEventListener("focus", () => {
        lastFocusAt = Date.now();
        showPop(el);
      });
      el.addEventListener("blur", hidePop);
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          if (activeTip === el && pop.classList.contains("open")) hidePop();
          else showPop(el);
        } else if (e.key === "Escape") {
          hidePop();
        }
      });
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        if (Date.now() - lastFocusAt < 250 && activeTip === el) {
          return;
        }
        if (activeTip === el && pop.classList.contains("open")) hidePop();
        else showPop(el);
      });
    });
    document.addEventListener("click", hidePop);
    window.addEventListener("scroll", hidePop, { passive: true });
  }

  // 1c. Persistent localStorage chapter completion tracker
  const COMPLETED_KEY = "speech-ai-completed-chapters";
  const TOTAL_CHAPTERS = 28;
  function loadCompleted() {
    try {
      const arr = JSON.parse(localStorage.getItem(COMPLETED_KEY) || "[]");
      return new Set(Array.isArray(arr) ? arr.filter((x) => typeof x === "string") : []);
    } catch (_) {
      return new Set();
    }
  }
  function saveCompleted(set) {
    try { localStorage.setItem(COMPLETED_KEY, JSON.stringify(Array.from(set).sort())); } catch (_) {}
  }
  function syncProgressUI() {
    const done = loadCompleted();
    document.querySelectorAll(".sidebar .nav-link[href*='chapter-']").forEach((a) => {
      const m = (a.getAttribute("href") || "").match(/(chapter-\d{2})\.html/);
      if (m) a.classList.toggle("is-completed", done.has(m[1]));
    });
    document.querySelectorAll(".sidebar .nav-group").forEach((grp) => {
      const links = Array.from(grp.querySelectorAll(".nav-link[href*='chapter-']")).filter(
        (a) => /chapter-\d{2}\.html/.test(a.getAttribute("href") || "")
      );
      if (links.length === 0) return;
      const heading = grp.querySelector(".nav-heading");
      if (!heading) return;
      const hit = links.filter((a) => a.classList.contains("is-completed")).length;
      let badge = heading.querySelector(".nav-progress-count");
      if (!badge) {
        badge = document.createElement("span");
        badge.className = "nav-progress-count";
        heading.appendChild(badge);
      }
      badge.textContent = hit > 0 ? hit + "/" + links.length : "";
    });
    const chBtn = document.getElementById("chapter-complete-btn");
    if (chBtn) {
      const slug = chBtn.getAttribute("data-chapter-slug");
      const isDone = slug && done.has(slug);
      chBtn.classList.toggle("is-done", !!isDone);
      chBtn.setAttribute("aria-pressed", isDone ? "true" : "false");
      chBtn.textContent = isDone ? "✓ Read" : "Mark read";
      const st = chBtn.closest(".chapter-complete-bar")?.querySelector(".chapter-complete-status");
      if (st) {
        st.textContent = isDone
          ? "Personal tracker: " + done.size + " / " + TOTAL_CHAPTERS + " chapters read (local only)."
          : "Personal tracker — saved locally (" + done.size + " / " + TOTAL_CHAPTERS + " read).";
      }
    }
    const dashCount = document.getElementById("progress-dash-count");
    const dashFill = document.getElementById("progress-dash-fill");
    if (dashCount) dashCount.textContent = done.size + " / " + TOTAL_CHAPTERS + " chapters read";
    if (dashFill) dashFill.style.width = Math.round((done.size / TOTAL_CHAPTERS) * 100) + "%";
  }
  const completeBtn = document.getElementById("chapter-complete-btn");
  if (completeBtn) {
    completeBtn.addEventListener("click", () => {
      const slug = completeBtn.getAttribute("data-chapter-slug");
      if (!slug) return;
      const done = loadCompleted();
      if (done.has(slug)) done.delete(slug);
      else done.add(slug);
      saveCompleted(done);
      syncProgressUI();
    });
  }
  const resetBtn = document.getElementById("progress-reset-btn");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      saveCompleted(new Set());
      syncProgressUI();
    });
  }
  syncProgressUI();

  // 2. Sidebar active-tab persistence + mobile drawer backdrop dismissal
  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar-nav");
  const backdrop = document.getElementById("sidebar-backdrop");
  const SIDEBAR_SCROLL_KEY = "speech-ai-sidebar-scroll";

  function ensureActiveNavVisible() {
    if (!sidebar) return;
    const activeLink = sidebar.querySelector(".nav-link.active");
    if (!activeLink) return;
    const sbRect = sidebar.getBoundingClientRect();
    const elRect = activeLink.getBoundingClientRect();
    if (elRect.top < sbRect.top + 12 || elRect.bottom > sbRect.bottom - 12) {
      const top = activeLink.offsetTop - Math.max(40, sidebar.clientHeight * 0.35);
      sidebar.scrollTop = Math.max(0, top);
    }
  }

  if (sidebar) {
    try {
      const savedScroll = parseInt(sessionStorage.getItem(SIDEBAR_SCROLL_KEY) || "", 10);
      if (Number.isFinite(savedScroll) && savedScroll >= 0) {
        sidebar.scrollTop = savedScroll;
      }
    } catch (_) {}
    ensureActiveNavVisible();
    requestAnimationFrame(ensureActiveNavVisible);
    const saveSidebarScroll = () => {
      try { sessionStorage.setItem(SIDEBAR_SCROLL_KEY, String(sidebar.scrollTop)); } catch (_) {}
    };
    sidebar.addEventListener("scroll", saveSidebarScroll, { passive: true });
    sidebar.querySelectorAll(".nav-link").forEach((lnk) => {
      lnk.addEventListener("click", () => {
        saveSidebarScroll();
        setDrawer(false);
      });
    });
  }

  function setDrawer(open) {
    if (!sidebar) return;
    const isOpen = !!open;
    sidebar.classList.toggle("open", isOpen);
    if (backdrop) {
      backdrop.classList.toggle("open", isOpen);
      backdrop.setAttribute("aria-hidden", isOpen ? "false" : "true");
    }
    if (menuBtn) {
      menuBtn.classList.toggle("active", isOpen);
      menuBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    }
    if (isOpen) {
      requestAnimationFrame(ensureActiveNavVisible);
    }
  }

  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => setDrawer(!sidebar.classList.contains("open")));
  }
  if (backdrop) {
    backdrop.addEventListener("click", () => setDrawer(false));
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && sidebar && sidebar.classList.contains("open")) {
      setDrawer(false);
    }
  });

  // 3. Copy buttons for code blocks
  document.querySelectorAll(".code-block-wrap").forEach((wrap) => {
    const btn = wrap.querySelector(".copy-btn");
    const pre = wrap.querySelector("pre");
    if (!btn || !pre) return;
    btn.addEventListener("click", async () => {
      const text = pre.innerText;
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1400);
      } catch (_) {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        let ok = false;
        try { ok = document.execCommand("copy"); } catch (_e) {}
        document.body.removeChild(ta);
        btn.textContent = ok ? "Copied" : "Select";
        setTimeout(() => { btn.textContent = "Copy"; }, 1400);
      }
    });
  });

  // 4. Scroll-spy on right TOC
  const tocLinks = Array.from(document.querySelectorAll(".toc-links a"));
  if (tocLinks.length > 0 && "IntersectionObserver" in window) {
    const targets = tocLinks
      .map((a) => document.getElementById(a.getAttribute("href").slice(1)))
      .filter(Boolean);
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            tocLinks.forEach((l) => l.classList.remove("active"));
            const active = tocLinks.find((l) => l.getAttribute("href") === "#" + entry.target.id);
            if (active) active.classList.add("active");
          }
        });
      },
      { rootMargin: "-12% 0px -75% 0px" }
    );
    targets.forEach((el) => observer.observe(el));
  }

  // 5. Client-side search modal
  const modal = document.getElementById("search-modal");
  const trigger = document.getElementById("search-trigger");
  const input = document.getElementById("search-input");
  const resultsEl = document.getElementById("search-results");
  let searchIndex = null;

  async function ensureIndex() {
    if (searchIndex) return searchIndex;
    const base = document.body.getAttribute("data-root") || ".";
    try {
      const resp = await fetch(base + "/search-index.json");
      searchIndex = await resp.json();
    } catch (_) {
      searchIndex = window.__SEARCH_INDEX__ || [];
    }
    return searchIndex;
  }

  function renderResults(query) {
    if (!resultsEl || !searchIndex) return;
    const q = query.trim().toLowerCase();
    const base = document.body.getAttribute("data-root") || ".";
    const matches = q
      ? searchIndex.filter((item) =>
          (item.title + " " + item.headings + " " + item.summary).toLowerCase().includes(q)
        ).slice(0, 12)
      : searchIndex.slice(0, 8);
    if (matches.length === 0) {
      resultsEl.innerHTML = '<div class="search-result-snippet" style="padding:0.75rem;">No matching chapters or topics.</div>';
      return;
    }
    resultsEl.innerHTML = matches
      .map(
        (m) =>
          `<a class="search-result-item" href="${base}/${m.url}">` +
          `<div class="search-result-title">${escHtml(m.title)}</div>` +
          `<div class="search-result-snippet">${escHtml(m.summary)}</div>` +
          `</a>`
      )
      .join("");
  }

  async function openSearch() {
    if (!modal) return;
    modal.classList.add("open");
    await ensureIndex();
    renderResults(input ? input.value : "");
    if (input) input.focus();
  }

  if (trigger && modal) {
    trigger.addEventListener("click", openSearch);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("open");
    });
    if (input) {
      input.addEventListener("input", () => renderResults(input.value));
    }
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch();
      } else if (e.key === "/" && (!document.activeElement || !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName))) {
        e.preventDefault();
        openSearch();
      } else if (e.key === "Escape") {
        modal.classList.remove("open");
      }
    });
  }

  // 6. Web Audio API Interactive DSP Labs (Chapters 1-3)
  let audioCtx = null;
  function getAudioCtx() {
    if (!audioCtx) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctor();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  function playSamples(samples, sampleRate) {
    const ctx = getAudioCtx();
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start();
  }

  // Chapter 1 Playground: Aliasing, PCM vs Mu-Law, Formant Vowels
  const w1Status = document.getElementById("w1-audio-status");
  if (w1Status) {
    const synthesizeVowel = (f0, formants, durSec, sr) => {
      const n = Math.floor(durSec * sr);
      const out = new Float32Array(n);
      const bws = [75, 110, 170];
      for (let i = 0; i < n; i++) {
        const t = i / sr;
        let exc = 0;
        const maxH = Math.floor((sr / 2 - 150) / f0);
        for (let k = 1; k < maxH; k++) exc += Math.sin(2 * Math.PI * k * f0 * t) / Math.pow(k, 1.2);
        out[i] = exc;
      }
      formants.forEach((fc, idx) => {
        const r = Math.exp((-Math.PI * bws[idx]) / sr);
        const th = (2 * Math.PI * fc) / sr;
        const a1 = -2 * r * Math.cos(th);
        const a2 = r * r;
        let y1 = 0, y2 = 0;
        for (let i = 0; i < n; i++) {
          const y = (1 - r) * out[i] - a1 * y1 - a2 * y2;
          y2 = y1;
          y1 = y;
          out[i] = y;
        }
      });
      let peak = 0;
      for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(out[i]));
      const ramp = Math.min(Math.floor(0.02 * sr), Math.floor(n / 4));
      for (let i = 0; i < n; i++) {
        let env = 1;
        if (i < ramp) env = 0.5 * (1 - Math.cos((Math.PI * i) / ramp));
        else if (i > n - ramp) env = 0.5 * (1 - Math.cos((Math.PI * (n - i)) / ramp));
        out[i] = (out[i] / (peak || 1)) * 0.45 * env;
      }
      return out;
    };

    document.querySelectorAll("[data-w1-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.getAttribute("data-w1-action");
        const sr = 16000;
        if (act === "alias-4k" || act === "alias-12k") {
          const trueHz = act === "alias-4k" ? 4000 : 12000;
          const n = Math.floor(0.6 * sr);
          const buf = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            const ramp = i < 400 ? i / 400 : i > n - 400 ? (n - i) / 400 : 1;
            buf[i] = 0.25 * ramp * Math.sin((2 * Math.PI * trueHz * i) / sr);
          }
          playSamples(buf, sr);
          w1Status.textContent = act === "alias-4k"
            ? "Playing 4,000 Hz sampled at 16,000 Hz (unaliased)."
            : "Playing 12,000 Hz sampled at 16,000 Hz -> folds to 4,000 Hz! Sounds identical in pitch.";
        } else if (act === "pcm-lin8" || act === "pcm-mu8") {
          const clean = synthesizeVowel(125, [730, 1090, 2440], 0.9, sr);
          const quiet = clean.map((v) => v * 0.06); // -24 dB quiet speech
          const out = new Float32Array(quiet.length);
          if (act === "pcm-lin8") {
            for (let i = 0; i < quiet.length; i++) {
              out[i] = (Math.round(quiet[i] * 127) / 127) * 3.5; // amplified back up to hear quantization hiss
            }
            w1Status.textContent = "Playing quiet (-24 dBFS) speech quantized with 8-bit linear PCM (audible crunch/hiss).";
          } else {
            const mu = 255;
            for (let i = 0; i < quiet.length; i++) {
              const x = quiet[i];
              const comp = Math.sign(x) * (Math.log1p(mu * Math.abs(x)) / Math.log1p(mu));
              const q = Math.round((comp + 1) * 127.5) / 127.5 - 1;
              const dec = Math.sign(q) * ((Math.pow(1 + mu, Math.abs(q)) - 1) / mu);
              out[i] = dec * 3.5;
            }
            w1Status.textContent = "Playing same quiet speech with 8-bit G.711 mu-law companding (noticeably cleaner!).";
          }
          playSamples(out, sr);
        } else if (act === "vowel-a") {
          playSamples(synthesizeVowel(120, [730, 1090, 2440], 0.75, sr), sr);
          w1Status.textContent = "Playing synthetic /a/ (F0=120 Hz; F1=730, F2=1090, F3=2440 Hz).";
        } else if (act === "vowel-i") {
          playSamples(synthesizeVowel(120, [270, 2290, 3010], 0.75, sr), sr);
          w1Status.textContent = "Playing synthetic /i/ (F0=120 Hz; F1=270, F2=2290, F3=3010 Hz).";
        }
      });
    });
  }

  // Chapter 2 Interactive: Mel Scale & Window Visualizer
  const hzSlider = document.getElementById("w2-hz-slider");
  if (hzSlider) {
    const hzOut = document.getElementById("w2-hz-val");
    const htkOut = document.getElementById("w2-mel-htk");
    const slaneyOut = document.getElementById("w2-mel-slaney");
    const canvas = document.getElementById("w2-win-canvas");

    const updateMel = () => {
      const f = parseFloat(hzSlider.value);
      const htk = 2595 * Math.log10(1 + f / 700);
      const slaney = f >= 1000 ? 15 + (Math.log(f / 1000) / (Math.log(6.4) / 27)) : f / (200 / 3);
      if (hzOut) hzOut.textContent = f.toFixed(0) + " Hz";
      if (htkOut) htkOut.textContent = htk.toFixed(1) + " Mel";
      if (slaneyOut) slaneyOut.textContent = slaney.toFixed(1) + " Mel";
    };
    hzSlider.addEventListener("input", updateMel);
    updateMel();

    if (canvas && canvas.getContext) {
      const drawWindows = () => {
        const cv = prepCanvas(canvas, 150);
        if (!cv) return;
        const { ctx, w, h, pal } = cv;
        const N = 128;
        const fns = [
          { name: "Rect", color: pal.soft, fn: () => 1 },
          { name: "Hamming", color: pal.link, fn: (n) => 0.54 - 0.46 * Math.cos((2 * Math.PI * n) / N) },
          { name: "Hann", color: pal.ink, fn: (n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N) },
          { name: "Blackman", color: pal.accent, fn: (n) => 0.42 - 0.5 * Math.cos((2 * Math.PI * n) / N) + 0.08 * Math.cos((4 * Math.PI * n) / N) },
        ];
        fns.forEach((spec, idx) => {
          ctx.strokeStyle = spec.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          for (let i = 0; i < N; i++) {
            const x = 14 + (i / (N - 1)) * (w - 28);
            const y = h - 14 - spec.fn(i) * (h - 36);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.fillStyle = spec.color;
          ctx.font = w < 420 ? "10px monospace" : "11px monospace";
          const stepX = Math.min(78, (w - 32) / fns.length);
          ctx.fillText(spec.name, 14 + idx * stepX, 16);
        });
      };
      onThemeRedraw(drawWindows);
    }
  }

  // Chapter 3 Interactive: VAD Hangover & SpecAugment Playground
  const w3Thresh = document.getElementById("w3-thresh-slider");
  if (w3Thresh) {
    const w3Hang = document.getElementById("w3-hang-slider");
    const w3Fmask = document.getElementById("w3-fmask-slider");
    const w3Tmask = document.getElementById("w3-tmask-slider");
    const w3ThreshVal = document.getElementById("w3-thresh-val");
    const w3HangVal = document.getElementById("w3-hang-val");
    const w3FmaskVal = document.getElementById("w3-fmask-val");
    const w3TmaskVal = document.getElementById("w3-tmask-val");
    const w3VadCvs = document.getElementById("w3-vad-canvas");
    const w3SpecCvs = document.getElementById("w3-spec-canvas");
    const w3Status = document.getElementById("w3-vad-status");

    const T = 60;
    const F = 24;
    const envDb = Array.from({ length: T }, (_, t) => {
      if (t >= 8 && t <= 13) return -14 + 1.4 * Math.cos(t * 0.9);
      if (t >= 14 && t <= 19) return -36 + 0.9 * Math.sin(t * 1.1); // 60 ms stop-closure dip
      if (t >= 20 && t <= 24) return -15 + 1.2 * Math.sin(t * 0.8);
      if (t >= 36 && t <= 51) return -16 + 1.5 * Math.cos(t * 0.7);
      return -42 + 1.8 * Math.sin(t * 1.3);
    });

    const renderCh3 = () => {
      const thresh = parseFloat(w3Thresh.value);
      const hangMax = parseInt(w3Hang.value, 10);
      const fMask = parseInt(w3Fmask.value, 10);
      const tMask = parseInt(w3Tmask.value, 10);
      w3ThreshVal.textContent = thresh.toFixed(0) + " dB";
      w3HangVal.textContent = hangMax + " frames";
      w3FmaskVal.textContent = fMask + " bins";
      w3TmaskVal.textContent = tMask + " frames";

      const rawGate = envDb.map((v) => (v >= thresh ? 1 : 0));
      const smoothGate = new Array(T).fill(0);
      let rem = 0;
      for (let t = 0; t < T; t++) {
        if (rawGate[t] === 1) {
          smoothGate[t] = 1;
          rem = hangMax;
        } else if (rem > 0) {
          smoothGate[t] = 1;
          rem--;
        }
      }
      const countSegs = (arr) => arr.reduce((acc, v, i) => acc + (v === 1 && (i === 0 || arr[i - 1] === 0) ? 1 : 0), 0);
      const rawSegs = countSegs(rawGate);
      const smoothSegs = countSegs(smoothGate);
      const bridged = smoothGate.slice(14, 20).every((v) => v === 1);

      const vadCv = prepCanvas(w3VadCvs, 150);
      if (vadCv) {
        const { ctx, w, h, pal } = vadCv;
        const dbToY = (db) => 16 + ((-10 - db) / 40) * (h - 32);
        const colW = (w - 32) / T;
        for (let t = 0; t < T; t++) {
          if (smoothGate[t] === 1) {
            ctx.fillStyle = pal.linkTint;
            ctx.fillRect(16 + t * colW, 12, colW + 0.5, h - 24);
          }
        }
        ctx.strokeStyle = pal.accent;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(16, dbToY(thresh));
        ctx.lineTo(w - 16, dbToY(thresh));
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = pal.ink;
        ctx.lineWidth = 2;
        ctx.beginPath();
        envDb.forEach((db, t) => {
          const x = 16 + (t + 0.5) * colW;
          const y = dbToY(db);
          if (t === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = pal.muted;
        ctx.font = w < 460 ? "9.5px monospace" : "10px monospace";
        ctx.fillText(
          w < 460 ? "VAD (dBFS) · Dip frames 14..19" : "VAD Envelope (dBFS) · Word 1 [8..24 w/ stop dip 14..19] · Word 2 [36..51]",
          18,
          12
        );
      }

      const specCv = prepCanvas(w3SpecCvs, 150);
      if (specCv) {
        const { ctx, w, h, pal } = specCv;
        const cellW = (w - 32) / T;
        const cellH = (h - 28) / F;
        const f0 = Math.max(0, Math.min(F - fMask, 7));
        const t0 = Math.max(0, Math.min(T - tMask, 40));
        for (let t = 0; t < T; t++) {
          for (let f = 0; f < F; f++) {
            const masked = (fMask > 0 && f >= f0 && f < f0 + fMask) || (tMask > 0 && t >= t0 && t < t0 + tMask);
            let mag = 0.08 + 0.05 * Math.sin(t * 0.7 + f * 0.5);
            if (envDb[t] > -30) {
              const f1 = Math.exp(-Math.pow((f - 5) / 2.2, 2));
              const f2 = 0.8 * Math.exp(-Math.pow((f - 14) / 2.5, 2));
              mag += 0.75 * (f1 + f2);
            }
            ctx.fillStyle = masked ? pal.ruleStrong : `rgba(46, 90, 168, ${Math.min(0.95, mag)})`;
            if (!masked && document.documentElement.getAttribute("data-theme") === "dark") {
              ctx.fillStyle = `rgba(115, 159, 223, ${Math.min(0.95, mag)})`;
            }
            const py = 18 + (F - 1 - f) * cellH;
            ctx.fillRect(16 + t * cellW, py, cellW + 0.4, cellH + 0.4);
          }
        }
        ctx.fillStyle = pal.accent;
        ctx.font = w < 460 ? "9.5px monospace" : "10px monospace";
        const maskedPct = ((1 - (1 - fMask / F) * (1 - tMask / T)) * 100).toFixed(1);
        ctx.fillText(
          w < 460
            ? `SpecAugment F=${fMask}/${F}, T=${tMask}/${T} (${maskedPct}%)`
            : `SpecAugment Spectrogram (F=${fMask}/${F}, T=${tMask}/${T}, masked ${maskedPct}%)`,
          18,
          12
        );
      }
      w3Status.textContent = `Raw segments: ${rawSegs} | Hangover-smoothed: ${smoothSegs} | 60 ms dip bridged: ${bridged ? "YES" : "NO (word split!)"}`;
    };
    [w3Thresh, w3Hang, w3Fmask, w3Tmask].forEach((el) => el.addEventListener("input", renderCh3));
    onThemeRedraw(renderCh3);
  }

  // Chapter 4 Interactive: CTC Collapser & (2U+1) x T Lattice Explorer
  const w4Input = document.getElementById("w4-seq-input");
  if (w4Input) {
    const dedupEl = document.getElementById("w4-dedup-out");
    const colEl = document.getElementById("w4-collapse-out");
    const w4Cvs = document.getElementById("w4-lattice-canvas");

    const renderCh4 = () => {
      const raw = w4Input.value
        .split(/[\s,]+/)
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => (s === "_" || s === "blank" || s === "<blank>" || s === "Ø" ? "Ø" : s));
      const seq = raw.length ? raw : ["Ø"];
      const dedup = [];
      const mergedFlags = [];
      seq.forEach((tok, idx) => {
        if (idx === 0 || tok !== seq[idx - 1]) {
          dedup.push(tok);
          mergedFlags.push(false);
        } else {
          mergedFlags[mergedFlags.length - 1] = true;
        }
      });
      const target = dedup.filter((t) => t !== "Ø");
      dedupEl.innerHTML = dedup
        .map((t, i) => `<span class="dsp-pill ${t === "Ø" ? "is-blank" : ""} ${mergedFlags[i] ? "is-merged" : ""}">${escHtml(t)}</span>`)
        .join("");
      colEl.innerHTML = target.length
        ? target.map((t) => `<span class="dsp-pill">${escHtml(t)}</span>`).join("") + `<span class="dsp-pill is-merged">"${escHtml(target.join(""))}"</span>`
        : '<span class="dsp-pill is-blank">"" (empty string)</span>';

      // Build (2U+1) blank-interleaved state sequence and trace active frame indices
      const states = ["Ø"];
      target.forEach((ch) => {
        states.push(ch, "Ø");
      });
      const pathRows = [];
      let ptr = 0;
      seq.forEach((tok, idx) => {
        if (idx === 0) {
          ptr = tok === "Ø" ? 0 : 1;
        } else if (tok === "Ø") {
          if (states[ptr] !== "Ø") ptr = Math.min(states.length - 1, ptr + 1);
        } else if (seq[idx - 1] !== tok) {
          ptr = Math.min(states.length - 1, states[ptr] === "Ø" ? ptr + 1 : ptr + 2);
        }
        pathRows.push(ptr);
      });

      const cv = prepCanvas(w4Cvs, 210);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const rows = states.length;
        const cols = seq.length;
        const padL = 44;
        const padT = 22;
        const padR = 16;
        const padB = 26;
        const dx = (w - padL - padR) / Math.max(cols - 1, 1);
        const dy = (h - padT - padB) / Math.max(rows - 1, 1);

        ctx.font = "11px monospace";
        states.forEach((lbl, r) => {
          const y = padT + r * dy;
          ctx.fillStyle = lbl === "Ø" ? pal.muted : pal.ink;
          ctx.fillText(lbl, 16, y + 4);
          ctx.strokeStyle = pal.rule;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(w - padR, y);
          ctx.stroke();
        });

        // Connect path
        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        pathRows.forEach((r, c) => {
          const x = padL + c * dx;
          const y = padT + r * dy;
          if (c === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        const labelStep = dx < 42 ? 2 : 1;
        for (let c = 0; c < cols; c++) {
          const x = padL + c * dx;
          if (c % labelStep === 0 || c === cols - 1) {
            ctx.fillStyle = pal.muted;
            ctx.font = w < 420 ? "9.5px monospace" : "11px monospace";
            ctx.fillText(`t${c}:${seq[c]}`, Math.min(Math.max(6, x - 14), w - 34), h - 8);
          }
          for (let r = 0; r < rows; r++) {
            const y = padT + r * dy;
            const active = pathRows[c] === r;
            ctx.beginPath();
            ctx.arc(x, y, active ? 5 : 2.5, 0, Math.PI * 2);
            ctx.fillStyle = active ? pal.accent : pal.ruleStrong;
            ctx.fill();
          }
        }
      }
    };
    w4Input.addEventListener("input", () => {
      document.querySelectorAll("[data-w4-preset]").forEach((b) => {
        b.classList.toggle("primary", b.getAttribute("data-w4-preset") === w4Input.value.trim());
      });
      renderCh4();
    });
    document.querySelectorAll("[data-w4-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        w4Input.value = btn.getAttribute("data-w4-preset");
        document.querySelectorAll("[data-w4-preset]").forEach((b) => b.classList.toggle("primary", b === btn));
        renderCh4();
      });
    });
    onThemeRedraw(renderCh4);
  }

  // Chapter 5 Interactive: Causal Mask & Cross-Attention Sandbox
  const w5Grid = document.getElementById("w5-attn-matrix");
  if (w5Grid) {
    const modeBtn = document.getElementById("w5-mode-btn");
    const maskBtn = document.getElementById("w5-mask-btn");
    const scaleBtn = document.getElementById("w5-scale-btn");
    const readout = document.getElementById("w5-context-readout");
    let mode = "self";
    let maskOn = true;
    let scaled = true;

    const softmaxRow = (arr) => {
      const maxV = Math.max(...arr.filter(Number.isFinite));
      const exps = arr.map((v) => (Number.isFinite(v) ? Math.exp(v - maxV) : 0));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sum);
    };

    const renderCh5 = () => {
      const cfg =
        mode === "self"
          ? {
              rows: ["q_0 [1,0,1,0]", "q_1 [0,2,0,1]"],
              cols: ["k_0", "k_1", "k_2"],
              raw: [
                [2.0, 1.0, 1.0],
                [0.0, 2.0, 3.0],
              ],
              V: [
                [10, 0],
                [0, 10],
                [5, 5],
              ],
              dK: 4,
            }
          : {
              rows: ["EN: I", "EN: ate", "EN: an", "EN: apple"],
              cols: ["मैंने (I)", "सेब (apple)", "खाया (ate)", "<eos>"],
              raw: [
                [6.0, 0.5, 0.2, 0.0],
                [0.4, 0.8, 5.8, 0.2],
                [0.2, 4.4, 0.5, 1.8],
                [0.1, 6.2, 0.6, 0.1],
              ],
              V: [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
              ],
              dK: 4,
            };
      const factor = scaled ? 1 / Math.sqrt(cfg.dK) : 1.0;
      const weights = cfg.raw.map((row, i) => {
        const logits = row.map((v, j) => (mode === "self" && maskOn && j > i ? -Infinity : v * factor));
        return { logits, probs: softmaxRow(logits) };
      });
      const outVecs = weights.map((wObj) =>
        cfg.V[0].map((_, d) => wObj.probs.reduce((acc, p, j) => acc + p * cfg.V[j][d], 0))
      );

      modeBtn.textContent = mode === "self" ? "Mode: 2×3 Self-Attention (Sec. 2.2)" : "Mode: 4×4 EN→HI Cross-Attention";
      maskBtn.disabled = mode !== "self";
      maskBtn.textContent = mode === "self" ? `Causal Mask: ${maskOn ? "ON" : "OFF"}` : "Causal Mask: N/A (Cross-Attn)";
      scaleBtn.textContent = scaled ? "Scale: 1/√d_k (0.5)" : "Scale: Unscaled (1.0)";

      const narrow = window.innerWidth < 480;
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const displayCols =
        mode === "cross" && narrow ? ["मैंने", "सेब", "खाया", "<eos>"] : cfg.cols;
      const rowColW = narrow ? 62 : 84;
      const cellMinW = narrow ? 48 : 60;
      let html = `<div style="display:grid;min-width:100%;width:max-content;grid-template-columns:${rowColW}px repeat(${cfg.cols.length}, minmax(${cellMinW}px,1fr));gap:4px;">`;
      html += `<div></div>` + displayCols.map((c) => `<div style="text-align:center;font-size:0.72rem;color:var(--muted);">${escHtml(c)}</div>`).join("");
      cfg.rows.forEach((rLbl, i) => {
        html += `<div style="font-size:0.72rem;display:flex;align-items:center;">${escHtml(rLbl)}</div>`;
        cfg.cols.forEach((_, j) => {
          const p = weights[i].probs[j];
          const masked = !Number.isFinite(weights[i].logits[j]);
          const bg = masked
            ? "rgba(128,128,128,0.12)"
            : isDark
              ? `rgba(240,138,89,${(0.10 + p * 0.55).toFixed(2)})`
              : `rgba(191,69,32,${(0.08 + p * 0.65).toFixed(2)})`;
          html += `<button type="button" class="dsp-cell-btn" data-r="${i}" data-c="${j}" style="background:${bg};">${masked ? "-∞ (0)" : p.toFixed(4)}</button>`;
        });
      });
      html += `</div>`;
      w5Grid.innerHTML = html;

      const showCell = (i, j) => {
        const rawDot = cfg.raw[i][j].toFixed(2);
        const logit = weights[i].logits[j];
        const p = weights[i].probs[j];
        const ctxVec = outVecs[i].map((x) => x.toFixed(3)).join(", ");
        readout.innerHTML = `<strong>Cell (${escHtml(cfg.rows[i])}, ${escHtml(cfg.cols[j])})</strong><br>Raw Q·Kᵀ = ${rawDot}<br>Scaled/Masked Logit = ${Number.isFinite(logit) ? logit.toFixed(3) : "-∞"}<br>Softmax α = <strong>${p.toFixed(4)}</strong><br>Row ${i} Output (weights @ V) = [${ctxVec}]`;
      };
      showCell(mode === "self" ? 1 : 1, mode === "self" ? 1 : 2);
      w5Grid.querySelectorAll("[data-r]").forEach((btn) => {
        btn.addEventListener("mouseenter", () => showCell(parseInt(btn.dataset.r, 10), parseInt(btn.dataset.c, 10)));
        btn.addEventListener("click", () => showCell(parseInt(btn.dataset.r, 10), parseInt(btn.dataset.c, 10)));
      });
    };
    modeBtn.addEventListener("click", () => { mode = mode === "self" ? "cross" : "self"; renderCh5(); });
    maskBtn.addEventListener("click", () => { maskOn = !maskOn; renderCh5(); });
    scaleBtn.addEventListener("click", () => { scaled = !scaled; renderCh5(); });
    onThemeRedraw(renderCh5);
  }

  // Chapter 7 Interactive: Greedy vs Exact CTC Prefix Beam Search + LM Fusion
  const w7Po = document.getElementById("w7-po-slider");
  if (w7Po) {
    const w7Lam = document.getElementById("w7-lam-slider");
    const w7Beta = document.getElementById("w7-beta-slider");
    const w7PoVal = document.getElementById("w7-po-val");
    const w7LamVal = document.getElementById("w7-lam-val");
    const w7BetaVal = document.getElementById("w7-beta-val");
    const w7GreedyOut = document.getElementById("w7-greedy-out");
    const w7BeamList = document.getElementById("w7-beam-list");
    const w7Cvs = document.getElementById("w7-beam-canvas");

    const lmLog = { "": -3.0, a: -0.7, o: -1.4, ao: -0.9, oa: -1.1, aa: -2.2, oo: -2.4, aoo: -3.5, oaa: -3.5 };
    const renderCh7 = () => {
      const p0o = parseFloat(w7Po.value);
      const lam = parseFloat(w7Lam.value);
      const beta = parseFloat(w7Beta.value);
      w7PoVal.textContent = p0o.toFixed(2);
      w7LamVal.textContent = lam.toFixed(2);
      w7BetaVal.textContent = beta.toFixed(2);

      const frames = [
        { "Ø": Math.max(0.01, +(0.64 - p0o).toFixed(4)), a: 0.36, o: p0o },
        { "Ø": 0.45, a: 0.40, o: 0.15 },
        { "Ø": 0.50, a: 0.40, o: 0.10 },
      ];
      // Greedy path
      let gStr = "";
      let gPrev = "";
      let gProb = 1.0;
      const gRaw = frames.map((f) => {
        const best = Object.entries(f).sort((a, b) => b[1] - a[1])[0];
        gProb *= best[1];
        if (best[0] !== "Ø" && best[0] !== gPrev) gStr += best[0];
        gPrev = best[0];
        return `${best[0]}(${best[1].toFixed(2)})`;
      });

      // Exact Prefix Beam
      let beams = new Map([["", { pb: 1.0, pnb: 0.0 }]]);
      frames.forEach((f) => {
        const next = new Map();
        const add = (pref, db, dnb) => {
          const cur = next.get(pref) || { pb: 0.0, pnb: 0.0 };
          cur.pb += db;
          cur.pnb += dnb;
          next.set(pref, cur);
        };
        beams.forEach(({ pb, pnb }, pref) => {
          const pTot = pb + pnb;
          add(pref, pTot * f["Ø"], 0.0);
          ["a", "o"].forEach((ch) => {
            const pc = f[ch];
            if (pref.endsWith(ch)) {
              add(pref, 0.0, pnb * pc);
              add(pref + ch, 0.0, pb * pc);
            } else {
              add(pref + ch, 0.0, pTot * pc);
            }
          });
        });
        beams = next;
      });
      const scored = Array.from(beams.entries())
        .map(([pref, st]) => {
          const pCtc = st.pb + st.pnb;
          const lm = lmLog[pref] !== undefined ? lmLog[pref] : -3.0;
          const logScore = Math.log(Math.max(pCtc, 1e-12)) + lam * lm + beta * pref.length;
          return { pref: pref || "Ø", pb: st.pb, pnb: st.pnb, pCtc, score: logScore };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, 4);

      w7GreedyOut.innerHTML = `<strong>Greedy Argmax Path:</strong><br>${gRaw.join(" → ")}<br>Decoded: <strong>"${gStr || "Ø"}"</strong> (single-path p = ${gProb.toFixed(5)})`;
      w7BeamList.innerHTML =
        `<strong>Prefix Beam Top Hypotheses:</strong><br>` +
        scored.map((r, idx) => `#${idx + 1} <strong>"${r.pref}"</strong>: p_ctc=${r.pCtc.toFixed(5)} (pb=${r.pb.toFixed(4)}, pnb=${r.pnb.toFixed(4)}) · score=${r.score.toFixed(3)}`).join("<br>");

      const cv = prepCanvas(w7Cvs, 140);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const compact = w < 460;
        const barH = compact ? 16 : 22;
        scored.slice(0, 3).forEach((r, idx) => {
          const y = compact ? 22 + idx * 38 : 18 + idx * 34;
          const bw = Math.min(1.0, r.pCtc / 0.4) * (compact ? w - 92 : Math.max(40, w - 250));
          ctx.fillStyle = pal.muted;
          ctx.font = compact ? "10px monospace" : "11px monospace";
          ctx.fillText(`"${r.pref}"`, 14, y + (compact ? 12 : 15));
          ctx.fillStyle = idx === 0 ? pal.accent : pal.link;
          ctx.fillRect(68, y, Math.max(4, bw), barH);
          ctx.fillStyle = pal.ink;
          if (compact) {
            ctx.fillText(`p=${r.pCtc.toFixed(4)} | s=${r.score.toFixed(2)}`, 68, y - 4);
          } else {
            ctx.fillText(`p_ctc=${r.pCtc.toFixed(4)} | log+LM=${r.score.toFixed(2)}`, 76 + Math.max(4, bw), y + 15);
          }
        });
      }
    };
    [w7Po, w7Lam, w7Beta].forEach((el) => el.addEventListener("input", renderCh7));
    onThemeRedraw(renderCh7);
  }

  // Chapter 9 Interactive: RNN-T (t, u) Stepper & Causal Conv Inspector
  const w9Grid = document.getElementById("w9-rnnt-grid");
  if (w9Grid) {
    const btnDown = document.getElementById("w9-step-down");
    const btnRight = document.getElementById("w9-step-right");
    const btnReset = document.getElementById("w9-reset");
    const convBtn = document.getElementById("w9-conv-toggle");
    const w9Status = document.getElementById("w9-rnnt-status");
    const w9Cvs = document.getElementById("w9-conv-canvas");

    const toks = ["c", "a"];
    // Joint log-probs matching Section 2.2 lattice
    const pBlank = [
      [0.7311, 0.1065, 0.4500],
      [0.5000, 0.5500, 0.7000],
      [0.5000, 0.6000, 0.8500],
    ];
    const pEmit = [
      [0.1973, 0.7500, 0.0],
      [0.2447, 0.3000, 0.0],
      [0.2447, 0.2500, 0.0],
    ];
    let tPos = 0;
    let uPos = 0;
    let logSum = 0;
    let hist = [[0, 0]];
    let convCausal = true;

    const renderCh9 = () => {
      let html = `<div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:5px;">`;
      for (let t = 0; t < 3; t++) {
        for (let u = 0; u < 3; u++) {
          const inPath = hist.some(([pt, pu]) => pt === t && pu === u);
          const cur = t === tPos && u === uPos;
          const border = cur ? "var(--accent)" : inPath ? "var(--link)" : "var(--rule)";
          const bg = cur ? "var(--bg-accent-tint)" : inPath ? "var(--bg-link-tint)" : "var(--bg-page)";
          html += `<div style="border:2px solid ${border};background:${bg};border-radius:6px;padding:6px;font-size:0.72rem;text-align:center;">(t=${t},u=${u})<br>pØ=${pBlank[t][u].toFixed(2)}</div>`;
        }
      }
      html += `</div>`;
      w9Grid.innerHTML = html;

      const emitted = toks.slice(0, uPos).join("");
      const predState = ["&lt;bos&gt;", ...toks.slice(0, uPos).map(escHtml)].join(" → ");
      const atEnd = tPos === 2 && uPos === 2;
      const finalScore = atEnd ? logSum + Math.log(pBlank[2][2]) : logSum;
      w9Status.innerHTML =
        `<strong>Current Node:</strong> (t=${tPos}, u=${uPos})${atEnd ? " — ready for final Ø!" : ""}<br>` +
        `<strong>Predictor LSTM State:</strong> [${predState}]<br>` +
        `<strong>Emitted Transcript:</strong> "${emitted || "Ø"}"<br>` +
        `<strong>Cumulative Log-Prob:</strong> ${logSum.toFixed(4)}${atEnd ? ` (w/ final Ø: <strong>${finalScore.toFixed(4)}</strong>)` : ""}`;

      btnDown.disabled = tPos >= 2;
      btnRight.disabled = uPos >= 2;

      convBtn.textContent = convCausal ? "Conv1d: Causal (k-1, 0)" : "Conv1d: Symmetric Non-Causal";
      const cv = prepCanvas(w9Cvs, 145);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const compact = w < 460;
        const isDark = root.getAttribute("data-theme") === "dark";
        const frames = 8;
        const targetT = 4;
        const boxW = (w - 36) / frames;
        ctx.font = compact ? "9.5px monospace" : "11px monospace";
        ctx.fillStyle = pal.ink;
        ctx.fillText(
          compact ? `Depthwise Conv1d (k=5) at frame t=${targetT}:` : `Conformer Depthwise Conv1d (kernel k=5) evaluating output at frame t=${targetT}:`,
          16,
          18
        );
        for (let f = 0; f < frames; f++) {
          const active = convCausal ? f >= 0 && f <= 4 : f >= 2 && f <= 6;
          const future = f > targetT;
          ctx.fillStyle = active ? (future ? pal.accent : pal.link) : pal.rule;
          ctx.fillRect(18 + f * boxW, 42, Math.max(12, boxW - 6), 52);
          ctx.fillStyle = active ? (isDark ? "#171a24" : "#ffffff") : pal.muted;
          ctx.fillText(compact ? `${f}` : `t=${f}`, 22 + f * boxW, 72);
        }
        ctx.fillStyle = convCausal ? pal.link : pal.accent;
        ctx.fillText(
          convCausal
            ? compact ? "Causal: [t-4..t] (0 future leak)" : "Strict zero future leakage: receptive window = [t-4 .. t] (0 lookahead frames)"
            : compact ? "Non-causal: [t-2..t+2] (future leak!)" : "Non-causal future leak! Window = [t-2 .. t+2] waits for frames t=5, t=6.",
          16,
          122
        );
      }
    };
    btnDown.addEventListener("click", () => {
      if (tPos < 2) {
        logSum += Math.log(pBlank[tPos][uPos]);
        tPos++;
        hist.push([tPos, uPos]);
        renderCh9();
      }
    });
    btnRight.addEventListener("click", () => {
      if (uPos < 2) {
        logSum += Math.log(pEmit[tPos][uPos]);
        uPos++;
        hist.push([tPos, uPos]);
        renderCh9();
      }
    });
    btnReset.addEventListener("click", () => {
      tPos = 0; uPos = 0; logSum = 0; hist = [[0, 0]];
      renderCh9();
    });
    convBtn.addEventListener("click", () => {
      convCausal = !convCausal;
      renderCh9();
    });
    onThemeRedraw(renderCh9);
  }

  // Chapter 11 Interactive: FastSpeech 2 Length Regulator & Rate Slider
  const w11Dc = document.getElementById("w11-dc-slider");
  if (w11Dc) {
    const dSliders = [document.getElementById("w11-d1-slider"), document.getElementById("w11-d2-slider"), document.getElementById("w11-d3-slider")];
    const dVals = [document.getElementById("w11-d1-val"), document.getElementById("w11-d2-val"), document.getElementById("w11-d3-val")];
    const dcVal = document.getElementById("w11-dc-val");
    const w11Cvs = document.getElementById("w11-timeline-canvas");
    const w11Mse = document.getElementById("w11-mse-readout");
    const phNames = ["p", "a / aː", "l", "u"];

    const renderCh11 = () => {
      const alpha = parseFloat(w11Dc.value);
      dcVal.textContent = alpha.toFixed(2) + "×";
      const base = [...dSliders.map((s) => parseInt(s.value, 10)), 2];
      dSliders.forEach((s, idx) => { dVals[idx].textContent = s.value + " fr"; });
      const scaled = base.map((d) => Math.max(1, Math.round(d * alpha)));
      const totalT = scaled.reduce((a, b) => a + b, 0);

      const cv = prepCanvas(w11Cvs, 145);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const isDark = root.getAttribute("data-theme") === "dark";
        const barSpecs = isDark
          ? [
              { bg: "#3d455c", fg: "#eef0f5" },
              { bg: pal.accent, fg: "#171a24" },
              { bg: pal.link, fg: "#171a24" },
              { bg: "#2c5b52", fg: "#eef0f5" },
            ]
          : [
              { bg: pal.soft, fg: "#ffffff" },
              { bg: pal.accent, fg: "#ffffff" },
              { bg: pal.link, fg: "#ffffff" },
              { bg: pal.muted, fg: "#ffffff" },
            ];
        const unitW = (w - 32) / Math.max(totalT, 1);
        let x = 16;
        scaled.forEach((cnt, idx) => {
          const bw = cnt * unitW;
          const spec = barSpecs[idx];
          ctx.fillStyle = spec.bg;
          ctx.fillRect(x + 1, 32, Math.max(4, bw - 2), 62);
          ctx.fillStyle = spec.fg;
          ctx.font = "600 10px monospace";
          if (bw >= 44) {
            ctx.fillText(`${phNames[idx]}(${cnt})`, x + 5, 67);
          } else if (bw >= 18) {
            ctx.fillText(`${cnt}`, x + 5, 67);
          }
          x += bw;
        });
        ctx.fillStyle = pal.ink;
        ctx.font = w < 460 ? "9.5px monospace" : "11px monospace";
        ctx.fillText(
          w < 460 ? `T=${totalT} (${totalT * 10} ms) [${scaled.join(",")}]` : `Expanded LengthRegulator Frames T = ${totalT} (${totalT * 10} ms) | d_scaled = [${scaled.join(", ")}]`,
          16,
          18
        );
        ctx.fillStyle = pal.muted;
        ctx.fillText(w < 460 ? "10 ms Mel frames" : "10 ms acoustic Mel frames -> monotonic left-to-right alignment", 16, h - 18);
      }

      const dShort = scaled[0];
      const dVowel = scaled[1];
      const mseLogShort = Math.pow(Math.log(dShort + 3) - Math.log(dShort + 1), 2);
      const mseLogVowel = Math.pow(Math.log(dVowel + 3) - Math.log(dVowel + 1), 2);
      const ratio = mseLogShort / Math.max(mseLogVowel, 1e-6);
      w11Mse.textContent = `+2 frame error -> Linear MSE = 4.0 vs 4.0 (equal!) | log(d+1) MSE: consonant d=${dShort} -> ${mseLogShort.toFixed(4)} vs vowel d=${dVowel} -> ${mseLogVowel.toFixed(4)} (${ratio.toFixed(1)}× emphasis ratio)`;
    };
    const presetPaluBtn = document.getElementById("w11-preset-palu");
    const presetPaaluBtn = document.getElementById("w11-preset-paalu");
    const syncW11PresetBtns = (activeBtn) => {
      if (presetPaluBtn) presetPaluBtn.classList.toggle("primary", activeBtn === presetPaluBtn);
      if (presetPaaluBtn) presetPaaluBtn.classList.toggle("primary", activeBtn === presetPaaluBtn);
    };
    if (presetPaluBtn) {
      presetPaluBtn.addEventListener("click", () => {
        [2, 2, 2].forEach((v, i) => { dSliders[i].value = v; });
        w11Dc.value = "1.00";
        syncW11PresetBtns(presetPaluBtn);
        renderCh11();
      });
    }
    if (presetPaaluBtn) {
      presetPaaluBtn.addEventListener("click", () => {
        [2, 5, 2].forEach((v, i) => { dSliders[i].value = v; });
        w11Dc.value = "1.00";
        syncW11PresetBtns(presetPaaluBtn);
        renderCh11();
      });
    }
    [w11Dc, ...dSliders].forEach((el) => el.addEventListener("input", () => {
      syncW11PresetBtns(null);
      renderCh11();
    }));
    onThemeRedraw(renderCh11);
  }

  // Chapter 13 Interactive: 4 x 6 MAS Dynamic Programming Grid
  const w13Wrap = document.getElementById("w13-grid-wrap");
  if (w13Wrap) {
    const modeBtn = document.getElementById("w13-mode-btn");
    const resetBtn = document.getElementById("w13-reset");
    const scoreOut = document.getElementById("w13-score-out");
    const durOut = document.getElementById("w13-dur-out");
    const baseL = [
      [-0.5, -0.4, -2.0, -3.5, -4.0, -4.5],
      [-2.5, -0.6, -0.3, -2.2, -3.5, -4.0],
      [-4.0, -2.8, -0.7, -0.2, -0.4, -3.0],
      [-5.0, -4.0, -3.0, -2.5, -0.8, -0.2],
    ];
    let L = baseL.map((r) => r.slice());
    let delta = 0.5;

    const renderCh13 = () => {
      const N = 4, T = 6;
      const Q = Array.from({ length: N }, () => new Array(T).fill(-Infinity));
      Q[0][0] = L[0][0];
      for (let j = 1; j < T; j++) Q[0][j] = Q[0][j - 1] + L[0][j];
      for (let i = 1; i < N; i++) {
        for (let j = i; j < T; j++) {
          Q[i][j] = Math.max(Q[i][j - 1], Q[i - 1][j - 1]) + L[i][j];
        }
      }
      const A = Array.from({ length: N }, () => new Array(T).fill(0));
      let ci = N - 1, cj = T - 1;
      const durs = new Array(N).fill(0);
      while (cj >= 0) {
        A[ci][cj] = 1;
        durs[ci]++;
        if (ci === 0) {
          cj--;
        } else if (cj === ci || Q[ci - 1][cj - 1] >= Q[ci][cj - 1]) {
          ci--; cj--;
        } else {
          cj--;
        }
      }

      let html = `<div style="display:grid;grid-template-columns:68px repeat(6, minmax(64px,1fr));gap:4px;">`;
      html += `<div></div>` + [0, 1, 2, 3, 4, 5].map((j) => `<div style="text-align:center;font-size:0.72rem;color:var(--muted);">t=${j}</div>`).join("");
      for (let i = 0; i < N; i++) {
        html += `<div style="font-size:0.72rem;display:flex;align-items:center;">Ph i=${i}</div>`;
        for (let j = 0; j < T; j++) {
          const valid = j >= i;
          const active = A[i][j] === 1;
          const qStr = valid ? Q[i][j].toFixed(1) : "-∞";
          html += `<button type="button" class="dsp-cell-btn ${active ? "active-path" : ""} ${!valid ? "is-inf" : ""}" data-mi="${i}" data-mj="${j}">L:${L[i][j].toFixed(1)}<br><small>Q:${qStr}</small></button>`;
        }
      }
      html += `</div>`;
      w13Wrap.innerHTML = html;
      scoreOut.innerHTML = `<strong>Total Optimal Score Q[3,5]:</strong> ${Q[N - 1][T - 1].toFixed(2)}`;
      durOut.innerHTML = `<strong>Extracted Durations d:</strong> [${durs.join(", ")}] (sum = ${durs.reduce((a, b) => a + b, 0)})`;

      w13Wrap.querySelectorAll("[data-mi]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const i = parseInt(btn.dataset.mi, 10);
          const j = parseInt(btn.dataset.mj, 10);
          if (j >= i) {
            L[i][j] = +(L[i][j] + delta).toFixed(2);
            renderCh13();
          }
        });
      });
    };
    modeBtn.addEventListener("click", () => {
      delta = delta > 0 ? -0.5 : 0.5;
      modeBtn.textContent = delta > 0 ? "Click Mode: Nudge +0.5" : "Click Mode: Nudge -0.5";
    });
    resetBtn.addEventListener("click", () => {
      L = baseL.map((r) => r.slice());
      renderCh13();
    });
    renderCh13();
  }

  // Chapter 14 Interactive: OT-CFM Euler vs Midpoint ODE Stepper
  const w14Steps = document.getElementById("w14-steps-slider");
  if (w14Steps) {
    const pathBtn = document.getElementById("w14-path-btn");
    const stepsVal = document.getElementById("w14-steps-val");
    const w14Cvs = document.getElementById("w14-ode-canvas");
    const w14Err = document.getElementById("w14-err-readout");
    let odeMode = "quad";

    const renderCh14 = () => {
      const N = parseInt(w14Steps.value, 10);
      stepsVal.textContent = `${N} step${N > 1 ? "s" : ""}`;
      pathBtn.textContent = odeMode === "quad" ? "ODE: Straight OT / Quadratic (dx/dt = 2t)" : "ODE: Curved Sinusoid (dx/dt = π/2 cos(πt/2))";
      const vFn = (t) => (odeMode === "quad" ? 2 * t : (Math.PI / 2) * Math.cos((Math.PI * t) / 2));
      const trueFn = (t) => (odeMode === "quad" ? t * t : Math.sin((Math.PI * t) / 2));

      const dt = 1.0 / N;
      const eulPts = [{ t: 0, x: 0 }];
      const midPts = [{ t: 0, x: 0 }];
      let xe = 0, xm = 0;
      for (let k = 0; k < N; k++) {
        const t = k * dt;
        xe += dt * vFn(t);
        xm += dt * vFn(t + 0.5 * dt);
        eulPts.push({ t: (k + 1) * dt, x: xe });
        midPts.push({ t: (k + 1) * dt, x: xm });
      }

      const cv = prepCanvas(w14Cvs, 210);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const padL = 36, padR = 20, padT = 28, padB = 26;
        const maxY = Math.max(1.2, ...eulPts.map((p) => p.x), ...midPts.map((p) => p.x)) * 1.12;
        const tx = (t) => padL + t * (w - padL - padR);
        const ty = (x) => h - padB - (x / maxY) * (h - padT - padB);

        ctx.strokeStyle = pal.ruleStrong;
        ctx.beginPath();
        ctx.moveTo(padL, ty(1.0));
        ctx.lineTo(w - padR, ty(1.0));
        ctx.stroke();
        ctx.fillStyle = pal.soft;
        ctx.font = "10px monospace";
        ctx.fillText("1.0", 12, ty(1.0) + 3);

        // Exact curve
        ctx.strokeStyle = pal.soft;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let k = 0; k <= 60; k++) {
          const t = k / 60;
          const x = tx(t), y = ty(trueFn(t));
          if (k === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        const drawPoly = (pts, color) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          pts.forEach((p, idx) => {
            const px = tx(p.t), py = ty(p.x);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
          pts.forEach((p) => {
            ctx.beginPath();
            ctx.arc(tx(p.t), ty(p.x), 3.5, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
          });
        };
        drawPoly(eulPts, pal.accent);
        drawPoly(midPts, pal.link);

        const compact = w < 460;
        ctx.font = compact ? "9.5px monospace" : "11px monospace";
        if (compact) {
          ctx.fillStyle = pal.soft; ctx.fillText("--- Exact", 14, 15);
          ctx.fillStyle = pal.accent; ctx.fillText("● Euler", Math.round(w * 0.34), 15);
          ctx.fillStyle = pal.link; ctx.fillText("● Midpoint", Math.round(w * 0.62), 15);
        } else {
          ctx.fillStyle = pal.soft; ctx.fillText("--- Exact x(t)", 40, 16);
          ctx.fillStyle = pal.accent; ctx.fillText("● 1st-Order Euler", 155, 16);
          ctx.fillStyle = pal.link; ctx.fillText("● 2nd-Order Midpoint", 295, 16);
        }
      }
      w14Err.textContent = `Target x(1) = 1.0000 | Euler x_1 = ${xe.toFixed(4)} (err=${Math.abs(xe - 1).toFixed(4)}) | Midpoint x_1 = ${xm.toFixed(4)} (err=${Math.abs(xm - 1).toFixed(5)})`;
    };
    pathBtn.addEventListener("click", () => { odeMode = odeMode === "quad" ? "curved" : "quad"; renderCh14(); });
    w14Steps.addEventListener("input", renderCh14);
    onThemeRedraw(renderCh14);
  }

  // Chapter 18 Interactive: Per-Tensor vs Per-Channel INT8 Outlier Lab
  const w18Slider = document.getElementById("w18-outlier-slider");
  if (w18Slider) {
    const w18Val = document.getElementById("w18-outlier-val");
    const w18Reset = document.getElementById("w18-reset");
    const w18TensorOut = document.getElementById("w18-tensor-out");
    const w18ChannelOut = document.getElementById("w18-channel-out");
    const w18Cvs = document.getElementById("w18-canvas");
    const row1 = [0.10, -0.05, 0.02, 0.0];

    const roundHalfEven = (x) => {
      const f = Math.floor(x);
      const d = x - f;
      let r = Math.abs(d - 0.5) < 1e-12 ? (Math.abs(f % 2) === 0 ? f : f + 1) : Math.round(x);
      return r === 0 ? 0 : r;
    };
    const quantStats = (outlier) => {
      const r0 = [outlier, -0.5 * outlier, 0.25 * outlier, 0.0];
      const maxAll = Math.max(Math.abs(outlier), 0.10, 1e-8);
      const sT = maxAll / 127.0;
      const qT1 = row1.map((v) => Math.max(-127, Math.min(127, roundHalfEven(v / sT))));
      const wHatT1 = qT1.map((q) => q * sT);
      const maeT1 = row1.reduce((acc, v, i) => acc + Math.abs(v - wHatT1[i]), 0) / 4;

      const sC1 = 0.10 / 127.0;
      const qC1 = row1.map((v) => Math.max(-127, Math.min(127, roundHalfEven(v / sC1))));
      const wHatC1 = qC1.map((q) => q * sC1);
      const maeC1 = row1.reduce((acc, v, i) => acc + Math.abs(v - wHatC1[i]), 0) / 4;
      return { r0, sT, qT1, wHatT1, maeT1, sC1, qC1, wHatC1, maeC1 };
    };

    const renderCh18 = () => {
      const outlier = parseFloat(w18Slider.value);
      w18Val.textContent = outlier.toFixed(1);
      const st = quantStats(outlier);
      const collapsed = st.qT1[2] === 0;
      w18TensorOut.innerHTML =
        `<strong>Per-Tensor INT8 (s = ${st.sT.toFixed(5)}):</strong><br>` +
        `Row 1 Q = [${st.qT1.join(", ")}]${collapsed ? ' <span style="color:var(--accent);">(0.02 collapsed to 0!)</span>' : ""}<br>` +
        `Row 1 W_hat = [${st.wHatT1.map((x) => x.toFixed(5)).join(", ")}]<br>` +
        `Row 1 MAE = <strong>${st.maeT1.toFixed(6)}</strong>`;
      w18ChannelOut.innerHTML =
        `<strong>Per-Channel INT8 (s_1 = ${st.sC1.toFixed(6)}):</strong><br>` +
        `Row 1 Q = [${st.qC1.join(", ")}]<br>` +
        `Row 1 W_hat = [${st.wHatC1.map((x) => x.toFixed(6)).join(", ")}]<br>` +
        `Row 1 MAE = <strong>${st.maeC1.toFixed(6)}</strong> (${(st.maeT1 / Math.max(st.maeC1, 1e-9)).toFixed(1)}× smaller!)`;

      const cv = prepCanvas(w18Cvs, 150);
      if (cv) {
        const { ctx, w, h, pal } = cv;
        const padL = 36, padR = 16, padT = 22, padB = 22;
        const maxMae = 0.045;
        const tx = (v) => padL + ((v - 0.1) / 19.9) * (w - padL - padR);
        const ty = (m) => h - padB - Math.min(1.0, m / maxMae) * (h - padT - padB);

        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let x = 0.1; x <= 20.05; x += 0.2) {
          const s = quantStats(x);
          const px = tx(x), py = ty(s.maeT1);
          if (x < 0.2) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.strokeStyle = pal.link;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(tx(0.1), ty(st.maeC1));
        ctx.lineTo(tx(20.0), ty(st.maeC1));
        ctx.stroke();

        // Active marker
        ctx.beginPath();
        ctx.arc(tx(outlier), ty(st.maeT1), 5, 0, Math.PI * 2);
        ctx.fillStyle = pal.accent;
        ctx.fill();

        ctx.font = "11px monospace";
        ctx.fillStyle = pal.accent; ctx.fillText("Per-Tensor Row-1 MAE vs Outlier", 38, 15);
        ctx.fillStyle = pal.link; ctx.fillText(`Per-Channel Row-1 MAE = ${st.maeC1.toFixed(6)} (flat)`, 38, h - 7);
      }
    };
    w18Slider.addEventListener("input", renderCh18);
    w18Reset.addEventListener("click", () => { w18Slider.value = "10.0"; renderCh18(); });
    onThemeRedraw(renderCh18);
  }
})();
