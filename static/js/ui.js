/* Shared UI helpers (vanilla JS, no dependencies). Exposes window.UI */
(function () {
  const UI = {};
  UI.$ = (s, r = document) => r.querySelector(s);
  UI.$$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  UI.fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: 0 }));

  /* ---------- toasts & busy ---------- */
  UI.toast = function (msg, type = "info", ms = 4200) {
    let box = UI.$("#toasts");
    if (!box) { box = document.createElement("div"); box.id = "toasts"; document.body.appendChild(box); }
    const t = document.createElement("div");
    t.className = "toast " + type; t.textContent = msg; t.setAttribute("role", "status");
    box.appendChild(t);
    setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .3s"; setTimeout(() => t.remove(), 320); }, ms);
  };
  let busyCount = 0;
  UI.busy = function (on) {
    busyCount = Math.max(0, busyCount + (on ? 1 : -1));
    document.body.classList.toggle("busy", busyCount > 0);
  };

  /* ---------- helpers ---------- */
  UI.debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  UI.latest = function () { let n = 0; return { next: () => ++n, isCurrent: (i) => i === n }; };   // ignore stale responses
  UI.downloadURL = function (name, url) { const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); };
  UI.downloadText = function (name, text, mime = "text/plain") {
    const url = URL.createObjectURL(new Blob([text], { type: mime })); UI.downloadURL(name, url); setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  /* ---------- network ---------- */
  UI.post = async function (url, body, opts = {}) {
    const init = { method: "POST" };
    if (body instanceof FormData) init.body = body;
    else { init.headers = { "Content-Type": "application/json" }; init.body = JSON.stringify(body || {}); }
    let res;
    try { res = await fetch(url, init); }
    catch (e) { const m = "Cannot reach the server. Is it still running?"; if (!opts.silent) UI.toast(m, "error"); throw new Error(m); }
    if (opts.blob && res.ok) return res.blob();
    let data = {};
    try { data = await res.json(); } catch (e) { /* non-JSON */ }
    if (!res.ok) { const m = data.error || ("Request failed (" + res.status + ")"); if (!opts.silent) UI.toast(m, "error"); throw new Error(m); }
    return data;
  };
  UI.get = async function (url) { const r = await fetch(url); if (!r.ok) throw new Error("Request failed (" + r.status + ")"); return r.json(); };

  /* ---------- theme ---------- */
  UI.theme = function (btn) {
    const saved = localStorage.getItem("theme"); if (saved) document.documentElement.dataset.theme = saved;
    const set = () => { btn.textContent = document.documentElement.dataset.theme === "light" ? "🌙" : "☀️"; };
    set();
    btn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = next; localStorage.setItem("theme", next); set();
      document.dispatchEvent(new Event("themechange"));
    });
  };

  /* ---------- dropzone ---------- */
  UI.dropzone = function (el, { onFile, accept = ["image/png", "image/jpeg", "image/bmp", "image/webp"] }) {
    const input = document.createElement("input"); input.type = "file"; input.accept = accept.join(","); input.hidden = true; el.appendChild(input);
    const take = (f) => {
      if (!f) return;
      if (!accept.includes(f.type)) { UI.toast("Unsupported file type: " + (f.type || "unknown") + ". Use PNG, JPG, BMP or WebP.", "error"); return; }
      onFile(f);
    };
    el.addEventListener("click", (e) => { if (e.target !== input) input.click(); });
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => { take(input.files[0]); input.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.remove("drag"); }));
    el.addEventListener("drop", (e) => take(e.dataTransfer.files[0]));
    el.tabIndex = 0; el.setAttribute("role", "button");
  };

  /* ---------- tabs ---------- */
  UI.tabs = function (root, onChange) {
    const btns = UI.$$(".tabs button", root), panels = UI.$$(".tab-panel", root);
    function select(name) {
      btns.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
      panels.forEach((p) => p.classList.toggle("active", p.dataset.panel === name));
      if (onChange) onChange(name);
    }
    btns.forEach((b) => b.addEventListener("click", () => select(b.dataset.tab)));
    select(btns[0].dataset.tab);
    return { select };
  };

  /* ---------- segmented control ---------- */
  UI.segmented = function (el, onChange) {
    const btns = UI.$$("button", el);
    const api = {
      get: () => (btns.find((b) => b.getAttribute("aria-pressed") === "true") || btns[0]).dataset.value,
      set(v, silent) { btns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === v))); if (!silent && onChange) onChange(v); },
    };
    btns.forEach((b) => b.addEventListener("click", () => api.set(b.dataset.value)));
    api.set(api.get(), true);
    return api;
  };

  /* ---------- range sliders ---------- */
  UI.ranges = function (root, onInput) {
    UI.$$('input[type="range"]', root).forEach((r) => {
      const out = UI.$('output[data-for="' + r.id + '"]', root);
      const paint = () => {
        const pct = ((r.value - r.min) / (r.max - r.min)) * 100; r.style.setProperty("--pct", pct + "%");
        if (out) out.textContent = r.dataset.fmt === "int" ? String(Math.round(r.value)) : Number(r.value).toFixed(r.dataset.dec || 2);
      };
      r.addEventListener("input", () => { paint(); if (onInput) onInput(r); });
      r.paint = paint; paint();
    });
  };

  /* ---------- before/after comparison slider ---------- */
  UI.compare = function (el, srcA, srcB, labelA = "Before", labelB = "After") {
    el.innerHTML = ""; el.classList.add("compare");
    const a = new Image(), b = new Image(); a.src = srcA; b.src = srcB; b.className = "top"; a.alt = labelA; b.alt = labelB;
    const handle = document.createElement("div"); handle.className = "handle";
    const tl = document.createElement("span"); tl.className = "tag r"; tl.textContent = labelA;
    const tr = document.createElement("span"); tr.className = "tag l"; tr.textContent = labelB;
    el.append(a, b, handle, tl, tr);
    const set = (pct) => { pct = Math.min(100, Math.max(0, pct)); el.style.setProperty("--left", pct + "%"); el.style.setProperty("--right", (100 - pct) + "%"); };
    set(50);
    const move = (e) => { const r = el.getBoundingClientRect(); set(((e.clientX - r.left) / r.width) * 100); };
    el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); move(e); el.onpointermove = move; });
    el.addEventListener("pointerup", () => { el.onpointermove = null; });
  };

  /* ---------- sortable table ---------- */
  UI.table = function (el, cols, rows, opts = {}) {
    let sortKey = opts.sortKey || null, dir = 1;
    function draw() {
      el.innerHTML = "";
      const table = document.createElement("table"); table.className = "data";
      const thead = document.createElement("thead"), hr = document.createElement("tr");
      cols.forEach((c) => {
        const th = document.createElement("th"); th.textContent = c.label; if (c.title) th.title = c.title;
        if (sortKey === c.key) th.classList.add(dir > 0 ? "asc" : "desc");
        th.addEventListener("click", () => { if (sortKey === c.key) dir = -dir; else { sortKey = c.key; dir = 1; } draw(); });
        hr.appendChild(th);
      });
      thead.appendChild(hr); table.appendChild(thead);
      const sorted = sortKey ? rows.slice().sort((x, y) => (x[sortKey] > y[sortKey] ? 1 : x[sortKey] < y[sortKey] ? -1 : 0) * dir) : rows;
      const tb = document.createElement("tbody");
      sorted.forEach((r) => {
        const tr = document.createElement("tr");
        cols.forEach((c) => { const td = document.createElement("td"); const v = r[c.key]; td.textContent = c.fmt ? c.fmt(v, r) : (v === null || v === undefined ? "–" : String(v)); tr.appendChild(td); });
        if (opts.onRow) tr.addEventListener("click", () => opts.onRow(r));
        tb.appendChild(tr);
      });
      table.appendChild(tb); el.appendChild(table);
    }
    draw();
  };

  /* ---------- tiny bar chart (canvas) ---------- */
  UI.bars = function (canvas, counts, labels, opts = {}) {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 400, h = canvas.clientHeight || 190;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const css = getComputedStyle(document.documentElement);
    const accent = opts.color || css.getPropertyValue("--accent").trim(), muted = css.getPropertyValue("--muted").trim(), grid = css.getPropertyValue("--border").trim();
    const padL = 34, padB = 26, padT = 8, padR = 8, cw = w - padL - padR, ch = h - padT - padB;
    const max = Math.max(1, ...counts);
    g.font = "11px system-ui"; g.fillStyle = muted; g.strokeStyle = grid; g.lineWidth = 1;
    for (let i = 0; i <= 3; i++) { const y = padT + ch - (ch * i) / 3; g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.stroke(); g.textAlign = "right"; g.fillText(String(Math.round((max * i) / 3)), padL - 5, y + 4); }
    const bw = cw / counts.length;
    counts.forEach((c, i) => { const bh = (c / max) * ch; g.fillStyle = accent; g.globalAlpha = 0.9; g.fillRect(padL + i * bw + 2, padT + ch - bh, Math.max(1, bw - 4), bh); });
    g.globalAlpha = 1; g.fillStyle = muted; g.textAlign = "center";
    const step = Math.ceil(counts.length / 6);
    labels.forEach((l, i) => { if (i % step === 0) g.fillText(l, padL + i * bw + bw / 2, h - 8); });
    if (opts.xlabel) { g.textAlign = "right"; g.fillText(opts.xlabel, w - padR, padT + 10); }
  };

  window.UI = UI;
})();
