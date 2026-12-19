(function () {
  const projects = window.ML_EXPLANATIONS || [];
  let activeProjectId = projects[0] ? projects[0].id : null;
  let langMode = "both";
  let searchTerm = "";

  const tabsEl = document.getElementById("projectTabs");
  const navEl = document.getElementById("cellNav");
  const heroEl = document.getElementById("heroSection");
  const numsEl = document.getElementById("numbersSection");
  const cellsEl = document.getElementById("cellsContainer");
  const searchEl = document.getElementById("searchInput");
  const themeBtn = document.getElementById("themeToggle");
  const sidebarEl = document.getElementById("sidebar");
  const backdropEl = document.getElementById("sidebarBackdrop");
  const menuToggleBtn = document.getElementById("menuToggle");
  const closeSidebarBtn = document.getElementById("closeSidebar");

  function setSidebarOpen(open) {
    if (!sidebarEl || !backdropEl) return;
    sidebarEl.classList.toggle("open", open);
    backdropEl.classList.toggle("open", open);
    if (menuToggleBtn) menuToggleBtn.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("no-scroll", open);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(str) {
    return escapeHtml(str).replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  }

  function renderTabs() {
    tabsEl.innerHTML = projects
      .map(
        (p) =>
          `<button class="project-tab ${p.id === activeProjectId ? "active" : ""}" data-id="${p.id}">
            ${escapeHtml(p.badge)}
          </button>`
      )
      .join("");

    tabsEl.querySelectorAll(".project-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeProjectId = btn.dataset.id;
        renderAll();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  function applyLangClass() {
    document.body.classList.remove("lang-both", "lang-en", "lang-ar");
    document.body.classList.add(`lang-${langMode}`);
  }

  function renderAll() {
    const project = projects.find((p) => p.id === activeProjectId);
    if (!project) return;
    renderTabs();
    applyLangClass();

    const totalLines = project.cells.reduce((acc, c) => acc + c.lines.length, 0);

    heroEl.innerHTML = `
      <span class="badge">${escapeHtml(project.badge)}</span>
      <h1 class="lang-en-only">${escapeHtml(project.title_en)}</h1>
      <div class="hero-ar lang-ar-only" dir="rtl">${escapeHtml(project.title_ar)}</div>
      <div class="problem-box lang-en-only"><strong>Problem:</strong> ${escapeHtml(project.problem_en)}</div>
      <div class="problem-box ar lang-ar-only" dir="rtl"><strong>المشكلة:</strong> ${escapeHtml(project.problem_ar)}</div>
      <div class="stats-row">
        <span class="stat-pill">📓 ${project.cells.length} code cells</span>
        <span class="stat-pill">🧾 ${totalLines} explained lines (100% coverage)</span>
      </div>
    `;

    numsEl.innerHTML = project.key_numbers
      .map(
        ([k, en, ar]) => `
        <div class="num-card">
          <div class="num-key">${escapeHtml(k)}</div>
          <div class="num-en lang-en-only">${formatInline(en)}</div>
          <div class="num-ar lang-ar-only" dir="rtl">${formatInline(ar)}</div>
        </div>`
      )
      .join("");

    const q = searchTerm.trim().toLowerCase();
    const filteredCells = project.cells
      .map((cell) => {
        const matchedLines = !q
          ? cell.lines
          : cell.lines.filter(
              (ln) =>
                ln.code.toLowerCase().includes(q) ||
                ln.en.toLowerCase().includes(q) ||
                ln.ar.toLowerCase().includes(q) ||
                (ln.secret || "").toLowerCase().includes(q)
            );
        return { ...cell, matchedLines };
      })
      .filter((c) => c.matchedLines.length > 0);

    navEl.innerHTML = filteredCells
      .map(
        (c) => `
        <a href="#cell-${project.id}-${c.cell_index}">
          <div class="lang-en-only">${escapeHtml(c.title_en)}</div>
          <div class="lang-ar-only" dir="rtl">${escapeHtml(c.title_ar)}</div>
        </a>`
      )
      .join("");

    navEl.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        if (window.innerWidth <= 900) setSidebarOpen(false);
      });
    });

    if (filteredCells.length === 0) {
      cellsEl.innerHTML = `<div class="empty-state">No lines matched "<strong>${escapeHtml(searchTerm)}</strong>". Try another keyword or number.</div>`;
      return;
    }

    cellsEl.innerHTML = filteredCells
      .map(
        (c) => `
        <article class="cell-card" id="cell-${project.id}-${c.cell_index}">
          <div class="cell-header">
            <div>
              <div class="cell-title-en lang-en-only">${escapeHtml(c.title_en)}</div>
              <div class="cell-title-ar lang-ar-only" dir="rtl">${escapeHtml(c.title_ar)}</div>
            </div>
            <button class="copy-btn" data-copy-target="raw-${project.id}-${c.cell_index}">📋 Copy cell</button>
          </div>
          <pre class="raw-code" id="raw-${project.id}-${c.cell_index}">${escapeHtml(c.raw_code)}</pre>
          <div class="lines-list">
            ${c.matchedLines
              .map(
                (ln) => `
              <div class="line-row">
                <div class="line-num">${ln.line_no}</div>
                <div>
                  <div class="line-code">${escapeHtml(ln.code)}</div>
                  <div class="explain-grid">
                    <div class="explain-en lang-en-only"><strong>EN:</strong> ${formatInline(ln.en)}</div>
                    <div class="explain-ar lang-ar-only" dir="rtl"><strong>عربي:</strong> ${formatInline(ln.ar)}</div>
                  </div>
                  ${
                    ln.secret
                      ? `<div class="secret-box">💡 <strong>Secret / Number detail:</strong> ${formatInline(ln.secret)}</div>`
                      : ""
                  }
                </div>
              </div>`
              )
              .join("")}
          </div>
        </article>`
      )
      .join("");

    cellsEl.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pre = document.getElementById(btn.dataset.copyTarget);
        if (!pre) return;
        navigator.clipboard.writeText(pre.textContent).then(() => {
          const old = btn.textContent;
          btn.textContent = "✅ Copied!";
          setTimeout(() => (btn.textContent = old), 1200);
        });
      });
    });
  }

  document.querySelectorAll(".lang-switch button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".lang-switch button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      langMode = btn.dataset.lang;
      applyLangClass();
    });
  });

  searchEl.addEventListener("input", (e) => {
    searchTerm = e.target.value;
    renderAll();
  });

  themeBtn.addEventListener("click", () => {
    const html = document.documentElement;
    const isLight = html.getAttribute("data-theme") === "light";
    html.setAttribute("data-theme", isLight ? "dark" : "light");
    themeBtn.textContent = isLight ? "☀️" : "🌙";
  });

  if (menuToggleBtn) {
    menuToggleBtn.addEventListener("click", () => {
      setSidebarOpen(!sidebarEl.classList.contains("open"));
    });
  }
  if (closeSidebarBtn) {
    closeSidebarBtn.addEventListener("click", () => setSidebarOpen(false));
  }
  if (backdropEl) {
    backdropEl.addEventListener("click", () => setSidebarOpen(false));
  }
  window.addEventListener("resize", () => {
    if (window.innerWidth > 900) setSidebarOpen(false);
  });

  renderAll();
})();
