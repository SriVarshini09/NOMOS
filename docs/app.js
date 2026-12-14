let ITEMS = [];
let CURRENT_FILTER = "featured";
let ACTIVE_ID = "lunar_golf";

function pillClass(status) {
  if (status === "VERIFIED") return "pill pill-green";
  if (status === "VIOLATION") return "pill pill-red";
  return "pill pill-amber";
}

function fmtStat(status, val, err, primary) {
  if (val === null || val === undefined) return status;
  const sym = primary === "g_mps2" ? "g" : "decel";
  const e = err !== null && err !== undefined ? ` (${err.toFixed(1)}% err)` : "";
  return `${status} · ${sym}=${Number(val).toFixed(2)}${e}`;
}

function setActive(item) {
  ACTIVE_ID = item.id;
  document.getElementById("stage-prompt").textContent = `"${item.user_prompt}"`;
  document.getElementById("stage-title").textContent = item.title;

  const vEl = document.getElementById("stage-vanilla");
  vEl.className = pillClass(item.vanilla_status);
  vEl.textContent = fmtStat(item.vanilla_status, item.vanilla_val, item.vanilla_err_pct, item.primary);

  const nEl = document.getElementById("stage-nomos");
  nEl.className = pillClass(item.nomos_status);
  nEl.textContent = fmtStat(item.nomos_status, item.nomos_val, item.nomos_err_pct, item.primary);

  const vid = document.getElementById("stage-video");
  vid.poster = item.thumb;
  vid.src = item.video;
  vid.load();
  vid.play().catch(() => {});

  document.querySelectorAll(".thumb-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.id === item.id);
  });
}

function renderThumbs() {
  const grid = document.getElementById("thumb-grid");
  const filtered = ITEMS.filter((it) => {
    if (CURRENT_FILTER === "featured") return it.featured;
    if (CURRENT_FILTER === "earth") return it.category === "earth";
    if (CURRENT_FILTER === "offworld") return it.category === "offworld";
    return true;
  });

  grid.innerHTML = "";
  filtered.forEach((it) => {
    const btn = document.createElement("button");
    btn.className = "thumb-card" + (it.id === ACTIVE_ID ? " active" : "");
    btn.dataset.id = it.id;
    const shortTitle = it.title.split("  ")[0];
    btn.innerHTML = `
      <div class="thumb-img-wrap">
        <img src="${it.thumb}" alt="${shortTitle}" loading="lazy" />
      </div>
      <div class="thumb-body">
        <div class="thumb-title">${shortTitle}</div>
        <div class="thumb-row">
          <span>${it.category === "earth" ? "On-Earth" : "Off-World"}</span>
          <span class="${pillClass(it.nomos_status)}">${it.nomos_status}</span>
        </div>
      </div>
    `;
    btn.addEventListener("click", () => setActive(it));
    grid.appendChild(btn);
  });

  if (filtered.length && !filtered.some((x) => x.id === ACTIVE_ID)) {
    setActive(filtered[0]);
  }
}

function renderTable() {
  const tbody = document.getElementById("audit-tbody");
  tbody.innerHTML = "";
  ITEMS.forEach((it) => {
    const tr = document.createElement("tr");
    const shortTitle = it.title.split("  ")[0];
    const unit = it.primary === "g_mps2" ? "m/s²" : "m/s²";
    tr.innerHTML = `
      <td><code>${String(it.num).padStart(2, "0")}</code></td>
      <td><strong>${shortTitle}</strong></td>
      <td>${it.category === "earth" ? "On-Earth" : "Off-World"}</td>
      <td><code>${it.expected} ${unit}</code></td>
      <td><span class="${pillClass(it.vanilla_status)}">${fmtStat(it.vanilla_status, it.vanilla_val, it.vanilla_err_pct, it.primary)}</span></td>
      <td><span class="${pillClass(it.nomos_status)}">${fmtStat(it.nomos_status, it.nomos_val, it.nomos_err_pct, it.primary)}</span></td>
      <td><button class="btn btn-light watch-btn" data-id="${it.id}">Watch</button></td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll(".watch-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const found = ITEMS.find((x) => x.id === b.dataset.id);
      if (found) {
        CURRENT_FILTER = "all";
        document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.filter === "all"));
        renderThumbs();
        setActive(found);
        document.getElementById("comparisons").scrollIntoView({ behavior: "smooth" });
      }
    });
  });
}

async function init() {
  const res = await fetch("data/benchmark.json");
  ITEMS = await res.json();
  renderThumbs();
  renderTable();
  const first = ITEMS.find((x) => x.id === "lunar_golf") || ITEMS[0];
  if (first) setActive(first);

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      CURRENT_FILTER = tab.dataset.filter;
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderThumbs();
    });
  });

  // Copy buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const txt = document.getElementById(btn.dataset.copy).textContent;
      navigator.clipboard.writeText(txt).then(() => {
        btn.textContent = "Copied";
        setTimeout(() => (btn.textContent = "Copy"), 1400);
      });
    });
  });

  // PAN-3 JSON Modal
  const modal = document.getElementById("json-modal");
  document.getElementById("modal-close").addEventListener("click", () => (modal.hidden = true));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.hidden = true; });
  document.querySelectorAll("[data-pair]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const url = btn.dataset.pair;
      const r = await fetch(url);
      const txt = await r.text();
      document.getElementById("modal-title").textContent = url.split("/").pop();
      document.getElementById("modal-body").textContent = txt;
      document.getElementById("modal-download").href = url;
      modal.hidden = false;
    });
  });
}

init();
