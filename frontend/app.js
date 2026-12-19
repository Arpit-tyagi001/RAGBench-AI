(() => {
  let activeMode = "hybrid";
  let isDark = localStorage.getItem("ragbench-theme") === "dark";
  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Theme & Dynamic 3D Logo / Favicon Switcher ----------
  const themeToggle = document.getElementById("theme-toggle");
  const themeIcon = document.getElementById("theme-icon");
  const themeLabel = document.getElementById("theme-label");
  const navLogo = document.getElementById("nav-logo");
  const dynamicFavicon = document.getElementById("dynamic-favicon");

  function applyTheme(dark) {
    isDark = dark;
    document.body.classList.toggle("theme-dark", isDark);
    document.body.classList.toggle("theme-light", !isDark);
    themeIcon.textContent = isDark ? "☀" : "☾";
    themeLabel.textContent = isDark ? "Light Mode" : "Dark Mode";
    navLogo.src = isDark ? "/frontend/assets/logo-dark.svg" : "/frontend/assets/logo-light.svg";
    dynamicFavicon.href = isDark ? "/frontend/assets/favicon-dark.svg" : "/frontend/assets/favicon-light.svg";
    localStorage.setItem("ragbench-theme", isDark ? "dark" : "light");
  }

  themeToggle.addEventListener("click", () => applyTheme(!isDark));
  applyTheme(isDark);

  // ---------- 2. 3D Mouse-Tracked Perspective Tilt & Specular Sheen ----------
  function init3DTilt() {
    if (prefersReducedMotion) return;
    document.querySelectorAll(".tilt-card").forEach((card) => {
      let frameId = null;
      card.addEventListener("mousemove", (e) => {
        if (frameId) cancelAnimationFrame(frameId);
        frameId = requestAnimationFrame(() => {
          const rect = card.getBoundingClientRect();
          const px = (e.clientX - rect.left) / rect.width;
          const py = (e.clientY - rect.top) / rect.height;
          const rx = (0.5 - py) * 4.5;
          const ry = (px - 0.5) * 5.5;
          card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
          card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
          card.style.transform = `rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateZ(6px)`;
        });
      });
      card.addEventListener("mouseleave", () => {
        if (frameId) cancelAnimationFrame(frameId);
        card.style.transform = "rotateX(0deg) rotateY(0deg) translateZ(0px)";
      });
    });
  }

  // ---------- 3. Health Check ----------
  async function checkHealth() {
    const dot = document.getElementById("health-dot");
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error();
      dot.className = "w-2 h-2 rounded-full bg-emerald-500 ml-1";
    } catch {
      dot.className = "w-2 h-2 rounded-full bg-rose-500 ml-1";
    }
  }

  // ---------- 4. Tab Navigation ----------
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      ["studio", "evals", "agent", "brand"].forEach((t) => {
        document.getElementById("view-" + t).classList.toggle("hidden", t !== target);
      });
      document.querySelectorAll(".nav-pill").forEach((b) => {
        b.className = b.dataset.tab === target
          ? "nav-pill px-4 py-1.5 rounded-full nav-pill-active transition"
          : "nav-pill px-4 py-1.5 rounded-full muted-text transition";
      });
    });
  });

  // ---------- 5. Retrieval Mode Selection ----------
  document.querySelectorAll(".mode-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMode = btn.dataset.mode;
      document.getElementById("active-mode-badge").textContent = activeMode;
      document.querySelectorAll(".mode-chip").forEach((b) => {
        b.className = b.dataset.mode === activeMode
          ? "mode-chip px-3.5 py-1.5 rounded-full nav-pill-active transition"
          : "mode-chip px-3.5 py-1.5 rounded-full surface-chip transition";
      });
    });
  });

  // ---------- 6. Document Upload (/documents/upload) ----------
  const fileInput = document.getElementById("file-input");
  const uploadLabel = document.getElementById("upload-label");
  const uploadStatus = document.getElementById("upload-status");

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    uploadLabel.textContent = "Indexing...";
    uploadStatus.textContent = `Indexing ${file.name}`;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/documents/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      uploadLabel.textContent = "+ Upload Doc";
      uploadStatus.textContent = `${data.filename} (${data.chunks_created}c)`;
    } catch (err) {
      uploadLabel.textContent = "+ Upload Doc";
      uploadStatus.textContent = `Error: ${err.message}`;
    } finally {
      fileInput.value = "";
    }
  });

  // ---------- 7. Ask Question (/chat/ask) ----------
  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const askSubmit = document.getElementById("ask-submit");
  const resultArea = document.getElementById("result-area");
  const answerText = document.getElementById("answer-text");
  const answerMeta = document.getElementById("answer-meta");
  const sourcesList = document.getElementById("sources-list");
  const sourceCountBadge = document.getElementById("source-count-badge");

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function renderCitations(text) {
    return escapeHtml(text).replace(/\[(\d+)\]/g, (_, n) => {
      return `<button type="button" onclick="window.__highlightSource(${n})" class="px-2 py-0.5 mx-0.5 rounded-full surface-chip text-xs font-semibold hover:opacity-80 transition">[${n}]</button>`;
    });
  }

  window.__highlightSource = (num) => {
    document.querySelectorAll(".source-card").forEach((card, idx) => {
      card.classList.toggle("evidence-active", idx + 1 === num);
    });
  };

  async function submitQuestion() {
    const question = questionInput.value.trim();
    if (!question) return;

    const topK = Number(document.getElementById("topk-select").value);
    const t0 = performance.now();
    askSubmit.disabled = true;
    askSubmit.classList.add("is-loading");

    try {
      const res = await fetch("/chat/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: topK, mode: activeMode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Query failed");

      const elapsed = Math.round(performance.now() - t0);
      const sources = data.sources || [];
      resultArea.classList.remove("hidden");
      answerMeta.textContent = `${activeMode.toUpperCase()} · ${elapsed} ms · ${sources.length} sources`;
      sourceCountBadge.textContent = String(sources.length);
      answerText.innerHTML = renderCitations(data.answer);

      sourcesList.innerHTML = sources
        .map(
          (s, idx) => `
          <div class="source-card milky-flank rounded-3xl p-4 space-y-1.5 text-xs transition-all enter-up" style="animation-delay:${idx * 60}ms">
            <div class="flex items-center justify-between font-semibold">
              <span>[${idx + 1}] ${escapeHtml(s.source)} · p.${s.page}</span>
              <span class="font-mono-tech muted-text">${Number(s.score).toFixed(4)}</span>
            </div>
            <p class="muted-text leading-relaxed">${escapeHtml(s.text)}</p>
          </div>`
        )
        .join("");
    } catch (err) {
      resultArea.classList.remove("hidden");
      answerMeta.textContent = "ERROR";
      answerText.textContent = err.message;
      sourcesList.innerHTML = "";
    } finally {
      askSubmit.disabled = false;
      askSubmit.classList.remove("is-loading");
    }
  }

  askForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion();
  });

  document.querySelectorAll(".quick-prompt").forEach((btn) => {
    btn.addEventListener("click", () => {
      questionInput.value = btn.dataset.prompt;
      submitQuestion();
    });
  });

  init3DTilt();
  checkHealth();
})();
