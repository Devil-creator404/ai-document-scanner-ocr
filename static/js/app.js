/* Document Scanner & OCR - front-end (uses window.UI from ui.js) */
(function () {
  const { $, $$, fmt } = UI;
  const S = { id: null, name: "scan", W: 0, H: 0, corners: null, rotate: 0, scanned: false, ocrReady: false, result: null };
  const latest = UI.latest();

  UI.theme($("#themeBtn"));
  const tabs = UI.tabs($("#resultCard"));
  const mode = UI.segmented($("#mode"), () => { sync(); scheduleScan(); });
  mode.set("enhanced", true);
  UI.ranges(document, () => scheduleScan());

  const params = () => ({
    rotate: S.rotate, mode: mode.get(), shadows: $("#shadows").checked, contrast: $("#contrast").checked, deskew: $("#deskew").checked,
    trim: +$("#trim").value, denoise: +$("#denoise").value, sharpen: +$("#sharpen").value, block: +$("#block").value, c: +$("#c").value,
    snap_paper: $("#snapPaper").checked, aspect: $("#aspectAuto").checked ? "auto" : "edges",
  });
  const payload = (extra = {}) => ({ id: S.id, corners: S.corners, params: params(), ...extra });
  const stem = () => S.name.replace(/\.[^.]+$/, "");

  function sync() {
    const bw = mode.get() === "bw";
    $("#f-block").classList.toggle("hidden", !bw); $("#f-c").classList.toggle("hidden", !bw);
    $("#rotLabel").textContent = S.rotate + "°";
    const have = S.scanned;
    $("#dlPng").disabled = !have; $("#dlPdf").disabled = !have;
    ["#btnOcr", "#dlSearch", "#autoOrient"].forEach((id) => ($(id).disabled = !(have && S.ocrReady)));
  }
  $$("input[type=checkbox], select").forEach((el) => el.addEventListener("change", () => { sync(); if (el.id !== "lang" && el.id !== "psm" && el.id !== "page") scheduleScan(); }));

  /* ---------- corner editor (canvas) ---------- */
  const editor = { canvas: null, ctx: null, img: null, drag: -1 };
  function orderCorners(pts) {
    const c = pts.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]);
    const s = pts.slice().sort((a, b) => Math.atan2(a[1] - c[1], a[0] - c[0]) - Math.atan2(b[1] - c[1], b[0] - c[0]));
    let k = 0; s.forEach((p, i) => { if (p[0] + p[1] < s[k][0] + s[k][1]) k = i; });
    return s.slice(k).concat(s.slice(0, k));
  }
  function initEditor(img) {
    const wrap = $("#editorWrap"); wrap.innerHTML = "";
    const cv = document.createElement("canvas"); cv.id = "editor"; cv.setAttribute("aria-label", "Photo with draggable corner handles");
    cv.width = Math.min(img.naturalWidth, 1600); cv.height = Math.round(img.naturalHeight * (cv.width / img.naturalWidth));
    wrap.appendChild(cv); Object.assign(editor, { canvas: cv, ctx: cv.getContext("2d"), img });
    const toImg = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * (S.W / r.width), (e.clientY - r.top) * (S.H / r.height)]; };
    const nearest = (p) => {
      const r = cv.getBoundingClientRect(), lim = 30 * (S.W / r.width); let best = -1, bd = lim;
      (S.corners || []).forEach((c, i) => { const d = Math.hypot(c[0] - p[0], c[1] - p[1]); if (d < bd) { bd = d; best = i; } });
      return best;
    };
    cv.addEventListener("pointerdown", (e) => { const i = nearest(toImg(e)); if (i >= 0) { editor.drag = i; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; } });
    cv.addEventListener("pointermove", (e) => {
      const p = toImg(e);
      if (editor.drag >= 0) { S.corners[editor.drag] = [Math.min(S.W - 1, Math.max(0, p[0])), Math.min(S.H - 1, Math.max(0, p[1]))]; drawEditor(); }
      else cv.style.cursor = nearest(p) >= 0 ? "grab" : "default";
    });
    const end = () => { if (editor.drag >= 0) { editor.drag = -1; cv.style.cursor = "default"; setBadge("manual", "adjusted by hand"); scheduleScan(); } };
    cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end);
  }
  function drawEditor() {
    const { canvas: cv, ctx: g, img } = editor; if (!cv || !S.corners) return;
    const k = cv.width / S.W, css = cv.width / cv.getBoundingClientRect().width;
    g.clearRect(0, 0, cv.width, cv.height); g.drawImage(img, 0, 0, cv.width, cv.height);
    const pts = orderCorners(S.corners).map((p) => [p[0] * k, p[1] * k]);
    g.fillStyle = "rgba(0,0,0,0.45)"; g.beginPath(); g.rect(0, 0, cv.width, cv.height);
    pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath(); g.fill("evenodd");
    g.strokeStyle = "#ff9f43"; g.lineWidth = 2.5 * css; g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath(); g.stroke();
    S.corners.forEach((c, i) => {
      g.beginPath(); g.arc(c[0] * k, c[1] * k, 10 * css, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 3 * css; g.stroke();
      g.fillStyle = "#222"; g.font = `bold ${11 * css}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(i + 1), c[0] * k, c[1] * k + 0.5 * css);
    });
  }
  window.addEventListener("resize", UI.debounce(drawEditor, 150));

  function setBadge(kind, text) {
    const b = $("#detBadge"); b.classList.remove("hidden", "ok", "warn"); b.classList.add(kind === "fallback" ? "warn" : "ok");
    b.innerHTML = '<span class="dot"></span>'; b.appendChild(document.createTextNode(text));
  }

  /* ---------- upload + detect ---------- */
  async function handleFile(file) {
    const fd = new FormData(); fd.append("image", file, file.name);
    UI.busy(true);
    try {
      const j = await UI.post("/api/upload", fd);
      Object.assign(S, { id: j.id, name: j.name, W: j.width, H: j.height, rotate: 0, scanned: false, result: null });
      const img = new Image(); await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = j.original; });
      S.corners = [[0, 0], [S.W - 1, 0], [S.W - 1, S.H - 1], [0, S.H - 1]];
      initEditor(img);
      const drop = $("#drop"); drop.classList.add("has-file"); drop.innerHTML = "";
      const t = new Image(); t.src = j.original; t.className = "thumb"; t.alt = ""; drop.appendChild(t);
      const s = document.createElement("div"); s.textContent = `${j.name} · ${j.width}×${j.height}px`; drop.appendChild(s);
      UI.dropzone(drop, { onFile: handleFile });
    } catch (e) { return; } finally { UI.busy(false); }
    tabs.select("scan"); S.rotate = 0;
    $("#text").value = ""; $("#ocrMeta").textContent = ""; ["#copyText", "#dlText"].forEach((i) => ($(i).disabled = true));
    await detect(); sync();
  }
  UI.dropzone($("#drop"), { onFile: handleFile });

  async function detect() {
    if (!S.id) return;
    UI.busy(true);
    try {
      const d = await UI.post("/api/detect", { id: S.id });
      S.corners = d.corners;
      const al = $("#alerts"); al.innerHTML = "";
      if (d.found) setBadge("ok", `detected (${d.method}) · ${fmt(d.area_fraction * 100, 0)}% of photo`);
      else {
        setBadge("fallback", "no page found — set corners manually");
        const a = document.createElement("div"); a.className = "alert";
        a.textContent = "The page edges could not be found automatically. Drag the four orange handles onto the paper's corners.";
        al.appendChild(a);
      }
      drawEditor();
    } catch (e) { /* toast shown */ } finally { UI.busy(false); }
    await scan();
  }
  $("#btnDetect").addEventListener("click", detect);
  $("#btnFull").addEventListener("click", () => { if (!S.id) return; S.corners = [[0, 0], [S.W - 1, 0], [S.W - 1, S.H - 1], [0, S.H - 1]]; setBadge("manual", "full image"); drawEditor(); scheduleScan(); });

  /* ---------- scan ---------- */
  const scheduleScan = UI.debounce(scan, 250);
  async function scan() {
    if (!S.id || !S.corners) return;
    const ticket = latest.next(); UI.busy(true);
    try {
      const r = await UI.post("/api/scan", payload());
      if (!latest.isCurrent(ticket)) return;
      S.result = r; S.scanned = true; renderScan(r); sync();
    } catch (e) { /* keep the previous result */ } finally { UI.busy(false); }
  }
  function renderScan(r) {
    const v = $("#v-scan"); v.innerHTML = ""; const im = new Image(); im.src = r.image; im.alt = "Scanned page"; v.appendChild(im);
    UI.compare($("#v-compare"), r.plain, r.image, "Flattened", "Enhanced");
    const rows = [
      ["Output size", `${r.width} × ${r.height} px`],
      ["Page proportions", r.aspect_method === "perspective" ? "recovered from perspective" : "from edge lengths"],
      ["Width / height", fmt(r.width / r.height, 3)],
      ["Implied focal length", r.focal_px ? fmt(r.focal_px, 0) + " px" : "n/a"],
      ["Straightened by", fmt(r.skew_deg, 2) + "°"],
      ["Paper ratio snap", r.paper || "none"],
    ];
    const dl = $("#info"); dl.innerHTML = "";
    rows.forEach(([k, v]) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = k; dd.textContent = v; dl.append(dt, dd); });
  }

  /* ---------- rotation ---------- */
  $("#rotR").addEventListener("click", () => { S.rotate = (S.rotate + 90) % 360; sync(); scheduleScan(); });
  $("#rotL").addEventListener("click", () => { S.rotate = (S.rotate + 270) % 360; sync(); scheduleScan(); });
  $("#autoOrient").addEventListener("click", async () => {
    UI.busy(true);
    try { const o = await UI.post("/api/orientation", payload()); S.rotate = o.rotate; sync(); UI.toast(o.rotate ? `Rotated ${o.rotate}° to make the text upright` : "Page is already upright", "success"); }
    catch (e) { /* toast shown */ } finally { UI.busy(false); }
    scan();
  });

  /* ---------- OCR ---------- */
  $("#btnOcr").addEventListener("click", async () => {
    UI.busy(true);
    try {
      const r = await UI.post("/api/ocr", payload({ lang: $("#lang").value, psm: +$("#psm").value }));
      $("#text").value = r.text || ""; $("#ocrMeta").textContent = `confidence ${fmt(r.confidence, 0)}% · ${r.word_count} words · ${r.lang}`;
      ["#copyText", "#dlText"].forEach((i) => ($(i).disabled = !r.text));
      if (!r.text) UI.toast("No text was found on this page.", "info");
      $("#textCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (e) { /* toast shown */ } finally { UI.busy(false); }
  });
  $("#copyText").addEventListener("click", async () => {
    const t = $("#text");
    try { await navigator.clipboard.writeText(t.value); } catch (e) { t.select(); document.execCommand("copy"); }
    UI.toast("Text copied", "success", 1800);
  });
  $("#dlText").addEventListener("click", () => UI.downloadText(stem() + ".txt", $("#text").value, "text/plain"));

  /* ---------- export ---------- */
  async function exportAs(format, suffix) {
    UI.busy(true);
    try {
      const blob = await UI.post("/api/export", payload({ format, page: $("#page").value, lang: $("#lang").value }), { blob: true });
      const url = URL.createObjectURL(blob); UI.downloadURL(stem() + suffix, url); setTimeout(() => URL.revokeObjectURL(url), 3000);
    } catch (e) { /* toast shown */ } finally { UI.busy(false); }
  }
  $("#dlPng").addEventListener("click", () => exportAs("png", "_scan.png"));
  $("#dlPdf").addEventListener("click", () => exportAs("pdf", "_scan.pdf"));
  $("#dlSearch").addEventListener("click", () => exportAs("searchable_pdf", "_searchable.pdf"));

  /* ---------- status, samples ---------- */
  UI.get("/api/ocr/status").then((st) => {
    S.ocrReady = st.available; const b = $("#ocrBadge");
    if (st.available) {
      b.classList.add("ok"); $("#ocrBadgeText").textContent = "Tesseract " + st.version;
      const sel = $("#lang"); sel.innerHTML = ""; st.languages.forEach((l) => { const o = document.createElement("option"); o.value = l; o.textContent = l; sel.appendChild(o); });
      if (st.languages.includes("eng")) sel.value = "eng";
    } else {
      b.classList.add("warn"); $("#ocrBadgeText").textContent = "OCR unavailable";
      const w = $("#ocrWarn"); w.textContent = st.message; w.classList.remove("hidden");
    }
    sync();
  }).catch(() => {});
  UI.get("/api/samples").then((d) => d.samples.forEach((name) => {
    const b = document.createElement("button"); b.className = "btn small"; b.textContent = name.replace(/\.png$/, "").replace(/_/g, " ");
    b.addEventListener("click", async () => { const blob = await (await fetch("/samples/" + encodeURIComponent(name))).blob(); handleFile(new File([blob], name, { type: "image/png" })); });
    $("#samples").appendChild(b);
  })).catch(() => {});
  $("#v-compare").innerHTML = '<div class="placeholder">Scan a page to compare.</div>';
  sync();
})();
