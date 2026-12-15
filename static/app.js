(() => {
  let activeMode = "hybrid";
  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Health Check ----------
  async function checkHealth() {
    const dot = document.getElementById("health-dot");
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error();
      dot.classList.add("bg-emerald-400");
    } catch {
      dot.classList.remove("bg-emerald-400");
      dot.classList.add("bg-rose-400");
    }
  }

  // ---------- 2. Magnetic Liquid-Metal Button Micro-interaction ----------
  function initMagneticButtons() {
    if (prefersReducedMotion) return;
    document.querySelectorAll(".magnetic").forEach((btn) => {
      btn.addEventListener("mousemove", (e) => {
        const rect = btn.getBoundingClientRect();
        const x = (e.clientX - rect.left - rect.width / 2) * 0.14;
        const y = (e.clientY - rect.top - rect.height / 2) * 0.14;
        btn.style.transform = `translate(${x}px, ${y}px)`;
      });
      btn.addEventListener("mouseleave", () => {
        btn.style.transform = "translate(0px, 0px)";
      });
    });
  }

  // ---------- 3. Scroll Reveal Observer ----------
  function initScrollReveals() {
    const els = document.querySelectorAll(".reveal");
    if (prefersReducedMotion) {
      els.forEach((el) => el.classList.add("is-visible"));
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.1 }
    );
    els.forEach((el) => observer.observe(el));
  }

  // ---------- 4. Retrieval Mode Toggle ----------
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMode = btn.dataset.mode;
      document.querySelectorAll(".mode-btn").forEach((b) => {
        const isActive = b.dataset.mode === activeMode;
        b.className = isActive
          ? "mode-btn px-4 py-1.5 rounded-full text-xs font-medium bg-white/10 text-[#F5F5F5] transition"
          : "mode-btn px-4 py-1.5 rounded-full text-xs font-medium text-[#A1A1AA] hover:text-[#F5F5F5] transition";
      });
    });
  });

  // ---------- 5. Document Upload (/documents/upload) ----------
  const fileInput = document.getElementById("file-input");
  const uploadStatus = document.getElementById("upload-status");

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    uploadStatus.textContent = `Indexing ${file.name}...`;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/documents/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      uploadStatus.textContent = `Indexed ${data.filename} (${data.chunks_created} chunks)`;
    } catch (err) {
      uploadStatus.textContent = `Error: ${err.message}`;
    } finally {
      fileInput.value = "";
    }
  });

  // ---------- 6. Ask Question (/chat/ask) ----------
  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const askSubmit = document.getElementById("ask-submit");
  const resultArea = document.getElementById("result-area");
  const answerText = document.getElementById("answer-text");
  const answerMeta = document.getElementById("answer-meta");
  const sourcesList = document.getElementById("sources-list");

  function escapeHtml(str) {
    return str
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function renderAnswerWithCitations(text) {
    const escaped = escapeHtml(text);
    return escaped.replace(/\[(\d+)\]/g, (_, n) => {
      return `<button type="button" onclick="window.__highlightSource(${n})" class="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded-full bg-white/10 border border-white/20 text-xs text-[#F5F5F5] hover:bg-emerald-500/20 transition">[${n}]</button>`;
    });
  }

  window.__highlightSource = (num) => {
    document.querySelectorAll(".source-card").forEach((card, idx) => {
      card.classList.toggle("evidence-highlight", idx + 1 === num);
    });
  };

  askForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question) return;

    const topK = Number(document.getElementById("topk-select").value);
    const t0 = performance.now();

    askSubmit.disabled = true;
    askSubmit.querySelector("span").textContent = "Synthesizing...";

    try {
      const res = await fetch("/chat/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: topK, mode: activeMode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Query failed");

      const elapsed = Math.round(performance.now() - t0);
      resultArea.classList.remove("hidden");
      answerMeta.textContent = `${activeMode.toUpperCase()} · ${elapsed} ms`;
      answerText.innerHTML = renderAnswerWithCitations(data.answer);

      sourcesList.innerHTML = (data.sources || [])
        .map(
          (s, idx) => `
          <div class="source-card cinematic-surface rounded-2xl p-4 space-y-2 transition-all duration-300">
            <div class="flex items-center justify-between text-xs">
              <span class="font-medium text-[#F5F5F5]">[${idx + 1}] ${escapeHtml(s.source)} · p.${s.page}</span>
              <span class="font-mono text-[#A1A1AA]">${s.score.toFixed(4)}</span>
            </div>
            <p class="text-xs leading-relaxed text-[#A1A1AA]">${escapeHtml(s.text)}</p>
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
      askSubmit.querySelector("span").textContent = "Synthesize";
    }
  });

  checkHealth();
  initMagneticButtons();
  initScrollReveals();
})();
