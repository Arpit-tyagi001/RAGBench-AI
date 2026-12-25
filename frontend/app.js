(() => {
  let activeMode = "hybrid";
  let boost = 0;
  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- 1. Interactive 3D Purple Particle Ring ----------
  const canvas = document.getElementById("hd-ring");
  if (canvas) {
    const ctx = canvas.getContext("2d");
    let width = 0;
    let height = 0;
    let dpr = 1;
    let targetX = 0;
    let targetY = 0;
    let curX = 0;
    let curY = 0;
    let time = 0;

    function makeDotSprite(r, g, b) {
      const s = 32;
      const c = document.createElement("canvas");
      c.width = s;
      c.height = s;
      const x = c.getContext("2d");
      const grad = x.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
      grad.addColorStop(0, "rgba(255,255,255,0.95)");
      grad.addColorStop(0.28, `rgba(${r},${g},${b},0.92)`);
      grad.addColorStop(0.65, `rgba(${r},${g},${b},0.25)`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      x.fillStyle = grad;
      x.fillRect(0, 0, s, s);
      return c;
    }

    const sprPurpleDeep = makeDotSprite(139, 92, 246);
    const sprPurpleBright = makeDotSprite(192, 132, 252);
    const sprHintMint = makeDotSprite(94, 234, 212);

    const RINGS = 44;
    const SEGS = 80;
    const pts = [];
    for (let i = 0; i < RINGS; i++) {
      const u = (i / RINGS) * Math.PI * 2;
      for (let j = 0; j < SEGS; j++) {
        const v = (j / SEGS) * Math.PI * 2;
        pts.push({ cosU: Math.cos(u), sinU: Math.sin(u), cosV: Math.cos(v), sinV: Math.sin(v), u, v });
      }
    }

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    window.addEventListener("resize", resize);
    resize();

    if (!prefersReducedMotion) {
      canvas.addEventListener("mousemove", (e) => {
        const r = canvas.getBoundingClientRect();
        targetY = ((e.clientX - r.left) / r.width - 0.5) * 0.6;
        targetX = -((e.clientY - r.top) / r.height - 0.5) * 0.5;
      });
      canvas.addEventListener("mouseleave", () => {
        targetX = 0;
        targetY = 0;
      });
    }

    function drawRing() {
      if (!prefersReducedMotion) {
        time += 0.012 + boost * 0.022;
        boost *= 0.94;
        curX += (targetX - curX) * 0.06;
        curY += (targetY - curY) * 0.06;
      }

      ctx.globalCompositeOperation = "source-over";
      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.5;
      const scale = Math.min(width, height) * 0.34;
      const cosX = Math.cos(0.36 + curX);
      const sinX = Math.sin(0.36 + curX);
      const cosY = Math.cos(time * 0.16 + curY);
      const sinY = Math.sin(time * 0.16 + curY);

      ctx.globalCompositeOperation = "lighter";

      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        const wave = Math.sin(p.v * 4 + p.u * 2 + time) * 0.07 + Math.cos(p.u * 3 - time * 0.8) * 0.045;
        const R = 0.96;
        const r = 0.38 + wave + boost * 0.04;

        const px = (R + r * p.cosU) * p.cosV;
        const py = (R + r * p.cosU) * p.sinV;
        const pz = r * p.sinU;

        const x1 = px * cosY - pz * sinY;
        const z1 = px * sinY + pz * cosY;
        const y2 = py * cosX - z1 * sinX;
        const z2 = py * sinX + z1 * cosX;

        if (z2 < -0.65) continue;

        const depth = 3.6 / (3.6 - z2);
        const sx = cx + x1 * scale * depth;
        const sy = cy + y2 * scale * depth;
        const size = (4.0 + wave * 12) * depth;

        ctx.globalAlpha = Math.max(0.10, Math.min(0.84, (z2 + 1.1) / 2.1));
        const t = (y2 + 1.3) / 2.6;
        const sprite = t < 0.07 ? sprHintMint : t < 0.44 ? sprPurpleBright : sprPurpleDeep;
        ctx.drawImage(sprite, sx - size / 2, sy - size / 2, size, size);
      }

      if (!prefersReducedMotion) {
        requestAnimationFrame(drawRing);
      }
    }
    drawRing();
  }

  // ---------- 2. Smooth Scroll Navigation ----------
  document.querySelectorAll(".nav-scroll").forEach((btn) => {
    btn.addEventListener("click", () => {
      const el = document.getElementById(btn.dataset.scroll);
      if (el) el.scrollIntoView({ behavior: prefersReducedMotion ? "auto" : "smooth" });
    });
  });

  // ---------- 3. Health Check ----------
  async function checkHealth() {
    const dot = document.getElementById("health-dot");
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error();
      dot.className = "w-1.5 h-1.5 rounded-full bg-emerald-400 ml-0.5";
    } catch {
      dot.className = "w-1.5 h-1.5 rounded-full bg-rose-400 ml-0.5";
    }
  }

  // ---------- 4. Retrieval Mode Selection ----------
  const metaBadge = document.getElementById("hd-meta");
  document.querySelectorAll(".m-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMode = btn.dataset.mode;
      document.querySelectorAll(".m-pill").forEach((b) => {
        b.className = b.dataset.mode === activeMode
          ? "m-pill text-white font-medium transition"
          : "m-pill hover:text-white transition";
      });
      metaBadge.textContent = `${activeMode} · ready`;
      boost = 0.8;
    });
  });

  // ---------- 5. Document Upload (/documents/upload) ----------
  const fileInput = document.getElementById("file-input");
  const uploadLabel = document.getElementById("upload-label");
  const uploadStatus = document.getElementById("upload-status");

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    uploadLabel.textContent = "Indexing...";
    uploadStatus.textContent = `Indexing ${file.name}...`;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/documents/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      uploadLabel.textContent = "Upload";
      uploadStatus.textContent = `Indexed ${data.filename} (${data.chunks_created} chunks)`;
      boost = 1.0;
    } catch (err) {
      uploadLabel.textContent = "Upload";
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
  const sourcesList = document.getElementById("sources-list");

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function renderCitations(text) {
    return escapeHtml(text).replace(/\[(\d+)\]/g, (_, n) => {
      return `<button type="button" onclick="window.__highlightSource(${n})" class="px-1.5 py-0.5 mx-0.5 rounded-full bg-purple-500/20 text-purple-200 text-xs hover:bg-purple-500/35 transition">[${n}]</button>`;
    });
  }

  window.__highlightSource = (num) => {
    document.querySelectorAll(".source-card").forEach((card, idx) => {
      card.classList.toggle("evidence-active", idx + 1 === num);
    });
  };

  askForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question) return;

    const topK = Number(document.getElementById("topk-select").value);
    const t0 = performance.now();
    askSubmit.disabled = true;
    askSubmit.textContent = "...";
    boost = 1.2;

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
      metaBadge.textContent = `${activeMode} · ${elapsed} ms · ${sources.length} sources`;
      answerText.innerHTML = renderCitations(data.answer);

      sourcesList.innerHTML = sources
        .map(
          (s, idx) => `
          <div class="source-card glass-inset rounded-2xl p-4 space-y-1 transition-all">
            <div class="flex justify-between font-medium text-zinc-200">
              <span>[${idx + 1}] ${escapeHtml(s.source)} · p.${s.page}</span>
              <span class="font-mono-tech text-purple-300">${Number(s.score).toFixed(4)}</span>
            </div>
            <p class="text-zinc-400 leading-relaxed">${escapeHtml(s.text)}</p>
          </div>`
        )
        .join("");
    } catch (err) {
      resultArea.classList.remove("hidden");
      metaBadge.textContent = "error";
      answerText.textContent = err.message;
      sourcesList.innerHTML = "";
    } finally {
      askSubmit.disabled = false;
      askSubmit.textContent = "Ask";
    }
  });

  checkHealth();
})();
