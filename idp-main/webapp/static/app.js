"use strict";

/* ---------- plain-language knowledge about each defect type ---------- */
const INFO = {
  Dent:      { color: "#e4572e", what: "A spot where the surface has been pushed inward by an impact, without the metal breaking.",
               more: "Often caused by knocks or collisions. Note: this model learned dents mostly from car panels, so check dents on hulls by eye." },
  Fouling:   { color: "#2a9d8f", what: "Marine growth such as barnacles, algae or weed stuck to the hull.",
               more: "It makes the hull rougher, which increases drag and fuel use. This model has almost no fouling training photos, so it often misses it." },
  corrosion: { color: "#c76d1e", what: "Rust or chemical wear that is eating into the metal surface.",
               more: "Usually shows as brown or orange patches. Left alone it can weaken the metal over time." },
  cracks:    { color: "#7b2cbf", what: "A line where the material has split open.",
               more: "Cracks can spread, so they are usually worth a closer look from a qualified inspector." },
  crazing:   { color: "#3a86ff", what: "A web of very fine surface cracks, like the glaze on old pottery.",
               more: "Often a manufacturing or heat-related surface flaw rather than a deep crack." },
  inclusion: { color: "#d62f6e", what: "Foreign material (such as slag or oxide) trapped in the metal when it was made.",
               more: "Appears as dark streaks or specks that don't belong to the base metal." },
  patches:   { color: "#8d6e63", what: "Uneven, rough or discoloured areas on an otherwise smooth surface.",
               more: "A surface-quality flaw. It may be cosmetic or a sign of uneven processing." },
  pitted:    { color: "#00798c", what: "Many small holes or dents eaten into the surface, like pock marks.",
               more: "Typically caused by corrosion or wear working on the surface in small spots." },
  porosity:  { color: "#f4a261", what: "Tiny gas bubbles or holes trapped inside the metal or a weld.",
               more: "This model saw little or no porosity training data, so treat any result with extra caution." },
  rolled:    { color: "#5e60ce", what: "Rolled-in scale: a hard crust of oxide pressed into the surface during steel rolling.",
               more: "Shows as dark, scaly marks that are part of the surface rather than sitting on top of it." },
  scratches: { color: "#2b9348", what: "Long thin marks left by something rubbing or dragging across the surface.",
               more: "Usually shallow. Deep or long scratches deserve a closer look." },
};
const infoFor = l => INFO[l] || { color: "#666", what: "A surface defect.", more: "" };

/* Track record per defect type = the model's measured score (AP, 0..1) on its held-out test photos from the retraining run.
   Fouling and Porosity had no test photos, so they are "not measured". */
const AP = { Dent: 0.18, corrosion: 0.48, cracks: 0.24, crazing: 0.14, inclusion: 0.44, patches: 0.59, pitted: 0.49, rolled: 0.29, scratches: 0.54 };
function track(label) {
  const a = AP[label];
  if (a === undefined) return { lvl: "none", text: "Not measured: the model had little or no training data for this type, so results can't be trusted." };
  if (a < 0.30) return { lvl: "weak", text: `Weak (score ${a.toFixed(2)} out of 1). On test photos the model often gets this type wrong or misses it.` };
  if (a < 0.50) return { lvl: "fair", text: `Fair (score ${a.toFixed(2)} out of 1). Mixed results on test photos.` };
  return { lvl: "good", text: `Good (score ${a.toFixed(2)} out of 1) on its steel test photos. Real-world photos may do worse.` };
}

/* ---------- helpers ---------- */
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pretty = l => l.charAt(0).toUpperCase() + l.slice(1);
function band(score) {
  if (score >= 0.90) return { word: "Very sure", cls: "band-hi", col: "var(--ok)" };
  if (score >= 0.75) return { word: "Fairly sure", cls: "band-hi", col: "var(--ok)" };
  if (score >= 0.60) return { word: "Somewhat sure", cls: "band-mid", col: "var(--warn)" };
  return { word: "Not sure", cls: "band-lo", col: "var(--bad)" };
}
function sizeWord(p) { return p < 1 ? "tiny" : p < 5 ? "small" : p < 15 ? "medium" : "large"; }
function where(b) {
  const cx = b[0] + b[2] / 2, cy = b[1] + b[3] / 2;
  const h = cx < 1 / 3 ? "left" : cx > 2 / 3 ? "right" : "centre";
  const v = cy < 1 / 3 ? "top" : cy > 2 / 3 ? "bottom" : "middle";
  return v === "middle" && h === "centre" ? "centre of the photo" : (v === "middle" ? "middle " + h : v + " " + h);
}
const plural = (n, w) => n + " " + w + (n === 1 ? "" : "s");

/* ---------- state ---------- */
const S = { items: [], active: -1, minConf: 0.5, outline: true, fill: true, numbers: true, focus: null, nextId: 1 };
const active = () => S.items[S.active];
const visible = it => (it && it.result ? it.result.detections.filter(d => d.score >= S.minConf) : []);

/* ---------- startup ---------- */
async function pollHealth() {
  const pill = $("#health"), label = pill.querySelector("span");
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.ready) { pill.className = "pill pill-ok"; label.textContent = "Models ready (" + h.device.toUpperCase() + ")"; return; }
    if (h.error) { pill.className = "pill pill-bad"; label.textContent = "Models failed to load"; pill.title = h.error; return; }
    label.textContent = "Loading models…";
  } catch { pill.className = "pill pill-bad"; label.textContent = "Server not reachable"; }
  setTimeout(pollHealth, 1500);
}
async function loadSamples() {
  try {
    const list = await (await fetch("/api/samples")).json();
    $("#sampleList").innerHTML = list.map(s =>
      `<button class="sample" type="button" data-url="${s.url}" data-name="${esc(s.name)}"><img src="${s.url}" alt=""><span>${esc(s.title)}</span></button>`).join("");
    $("#sampleList").onclick = async e => {
      const b = e.target.closest(".sample"); if (!b) return;
      const blob = await (await fetch(b.dataset.url)).blob();
      addFiles([new File([blob], b.dataset.name, { type: blob.type })]);
    };
  } catch { /* samples are optional */ }
}

/* ---------- adding + analysing photos ---------- */
function addFiles(files) {
  const imgs = [...files].filter(f => f.type.startsWith("image/"));
  if (!imgs.length) return;
  const first = S.items.length;
  for (const f of imgs) S.items.push({ id: S.nextId++, name: f.name, url: URL.createObjectURL(f), file: f, status: "queued", result: null, error: null });
  $("#intro").hidden = true; $("#work").hidden = false;
  select(first);
  runQueue();
}
let running = false;
async function runQueue() {
  if (running) return; running = true;
  for (;;) {
    const it = S.items.find(x => x.status === "queued"); if (!it) break;
    it.status = "busy"; render();
    try {
      const fd = new FormData(); fd.append("file", it.file);
      const r = await fetch("/api/analyze", { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || "Something went wrong.");
      it.result = j; it.status = "done";
    } catch (e) { it.status = "error"; it.error = e.message; }
    render();
  }
  running = false;
}
function select(i) { S.active = i; S.focus = null; render(); }

/* ---------- rendering ---------- */
function render() {
  renderStrip(); renderStage(); renderPanel();
}
function renderStrip() {
  $("#strip").innerHTML = S.items.map((it, i) => {
    let tag = "";
    if (it.status === "busy" || it.status === "queued") tag = `<span class="tag busy">…</span>`;
    else if (it.status === "error") tag = `<span class="tag err">!</span>`;
    else { const n = visible(it).length; tag = `<span class="tag ${n ? "" : "zero"}">${n || "✓"}</span>`; }
    return `<button class="thumb ${i === S.active ? "active" : ""}" data-i="${i}" type="button" title="${esc(it.name)}"><img src="${it.url}" alt="">${tag}</button>`;
  }).join("");
  $("#strip").onclick = e => { const b = e.target.closest(".thumb"); if (b) select(+b.dataset.i); };
}
function overlaySVG(it, dets) {
  const { width: W, height: H } = it.result;
  let g = "";
  for (const d of dets) {
    const c = infoFor(d.label).color, on = S.focus === d.id ? " on" : "";
    const pts = d.polygons.map(p => `<polygon points="${p.map(q => (q[0] * W).toFixed(1) + "," + (q[1] * H).toFixed(1)).join(" ")}"
      fill="${S.fill ? c : "transparent"}" fill-opacity="0.34" stroke="${S.outline ? c : "none"}" stroke-width="2.4" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`).join("");
    g += `<g class="shape${on}" data-id="${d.id}">${pts}</g>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="${S.focus ? "dim" : ""}">${g}</svg>`;
}
/* number pins are HTML (not SVG) so they stay a readable fixed size on any photo */
function pinsHTML(dets) {
  if (!S.numbers) return "";
  const clamp = v => Math.min(Math.max(v * 100, 3), 97);
  return dets.map(d => `<span class="pin${S.focus === d.id ? " on" : ""}" data-id="${d.id}" style="--c:${infoFor(d.label).color};left:${clamp(d.box[0])}%;top:${clamp(d.box[1])}%">${d.id}</span>`).join("");
}
function renderStage() {
  const it = active(), stage = $("#stage");
  if (!it) { stage.innerHTML = `<div class="empty">Select a photo</div>`; return; }
  if (it.status === "busy" || it.status === "queued") {
    stage.innerHTML = `<div class="busy"><div class="spinner"></div>Analysing <b>${esc(it.name)}</b>…<br><small>The first photo can take a little longer.</small></div>`; return;
  }
  if (it.status === "error") { stage.innerHTML = `<div class="err">${esc(it.error)}</div>`; return; }
  const dets = visible(it);
  stage.innerHTML = `<div class="wrap${Math.max(it.result.width, it.result.height) < 460 ? " small" : ""}${S.focus ? " dimmed" : ""}"><img src="${it.url}" alt="${esc(it.name)}">${overlaySVG(it, dets)}${pinsHTML(dets)}</div>`;
  const wrap = stage.querySelector(".wrap");
  const idOf = e => { const t = e.target.closest(".shape,.pin"); return t ? +t.dataset.id : null; };
  wrap.onmouseover = e => { const id = idOf(e); if (id !== null) setFocus(id, true); };
  wrap.onmouseleave = () => setFocus(null, true);
  wrap.onclick = e => { const id = idOf(e); if (id !== null) setFocus(S.focus === id ? null : id); };
}
function setFocus(id, soft) {
  S.focus = id;
  const svg = document.querySelector("#stage svg");
  document.querySelector("#stage .wrap")?.classList.toggle("dimmed", id !== null);
  document.querySelectorAll("#stage .pin").forEach(p => p.classList.toggle("on", +p.dataset.id === id));
  if (svg) { svg.classList.toggle("dim", id !== null); svg.querySelectorAll(".shape").forEach(g => g.classList.toggle("on", +g.dataset.id === id)); }
  document.querySelectorAll(".defect").forEach(c => c.classList.toggle("on", +c.dataset.id === id));
  if (id !== null && !soft) document.querySelector(`.defect[data-id="${id}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function verdictHTML(it, dets) {
  const all = it.result.detections.length, hidden = all - dets.length;
  const meta = `<div class="meta">Checked in ${(it.result.elapsed_ms / 1000).toFixed(1)} s · photo ${it.result.width}×${it.result.height} px` +
               `${hidden ? ` · ${plural(hidden, "less certain finding")} hidden by the slider` : ""}</div>`;
  if (!dets.length) {
    return `<div class="verdict none"><div class="kicker">Result</div><h2>No defects found at ${Math.round(S.minConf * 100)}% confidence</h2>
      <p>The model did not spot any of the 11 defect types in this photo.</p>
      <div class="caution"><b>This does not prove the surface is clean.</b> The model can miss defects, especially fouling and porosity, and photos that look
      very different from its training images. ${S.minConf > 0.3 ? "Lower the slider to see weaker guesses, and have" : "Even the weakest guesses found nothing here, so have"} a person check anything important.</div>${meta}</div>`;
  }
  const counts = {}; dets.forEach(d => counts[d.label] = (counts[d.label] || 0) + 1);
  const chips = Object.entries(counts).map(([l, n]) => `<span class="chip"><i style="background:${infoFor(l).color}"></i>${n} × ${pretty(l)}</span>`).join("");
  const top = dets[0], big = [...dets].sort((a, b) => b.area_pct - a.area_pct)[0];
  const lowOnly = dets.every(d => d.score < 0.6);
  const shaky = dets.some(d => ["weak", "none"].includes(track(d.label).lvl));
  return `<div class="verdict found"><div class="kicker">Result</div><h2>${plural(dets.length, "possible defect")} found</h2>
    <p>Most confident: <b>#${top.id} ${pretty(top.label)}</b> (${band(top.score).word.toLowerCase()}, ${Math.round(top.score * 100)}%).
    Largest: <b>#${big.id} ${pretty(big.label)}</b>, covering ${big.area_pct}% of the photo.</p>
    <div class="chips">${chips}</div>
    ${lowOnly ? `<div class="caution">All of these are low-confidence guesses. Treat them as “worth a look”, not as confirmed defects.</div>` : ""}
    ${shaky ? `<div class="caution"><b>Check by eye:</b> some findings are for defect types this model is known to get wrong often (marked “Weak” or “Not measured” below). A high “sure” percentage does not fix that.</div>` : ""}${meta}</div>`;
}
function defectHTML(d) {
  const inf = infoFor(d.label), b = band(d.score), pct = Math.round(d.score * 100);
  return `<button class="defect ${S.focus === d.id ? "on" : ""}" data-id="${d.id}" type="button" style="--c:${inf.color}">
    <div class="d-head"><span class="num">${d.id}</span><span class="d-title">${pretty(d.label)}</span><span class="d-sure ${b.cls}">${b.word} · ${pct}%</span></div>
    <div class="meter" aria-hidden="true"><div style="width:${pct}%;background:${b.col}"></div></div>
    <div class="facts"><span>Covers <b>${d.area_pct}%</b> of the photo (${sizeWord(d.area_pct)})</span><span>Located: <b>${where(d.box)}</b></span></div>
    <p class="d-what"><b>What it is:</b> ${inf.what}</p>
    <p class="d-more">${inf.more}</p>
    <div class="track track-${track(d.label).lvl}"><b>Model's track record for ${pretty(d.label)}:</b> ${track(d.label).text}</div></button>`;
}
function legendHTML(dets) {
  const seen = [...new Set(dets.map(d => d.label))];
  if (!seen.length) return "";
  return `<div class="legend"><h3>Colour key</h3><div class="chips" style="margin:0">${seen.map(l => `<span class="chip"><i style="background:${infoFor(l).color}"></i>${pretty(l)}</span>`).join("")}</div></div>`;
}
function renderPanel() {
  const it = active(), p = $("#panel");
  if (!it) { p.innerHTML = ""; return; }
  if (it.status !== "done") { p.innerHTML = it.status === "error" ? `<div class="err">${esc(it.error)}</div>` : ""; return; }
  const dets = visible(it);
  p.innerHTML = verdictHTML(it, dets) + dets.map(defectHTML).join("") + legendHTML(dets);
  p.querySelectorAll(".defect").forEach(c => {
    c.onmouseenter = () => setFocus(+c.dataset.id, true);
    c.onmouseleave = () => setFocus(null, true);
    c.onclick = () => setFocus(S.focus === +c.dataset.id ? null : +c.dataset.id, true);
  });
}

/* ---------- downloads ---------- */
function download(name, blob) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const stem = n => n.replace(/\.[^.]+$/, "");
function downloadImage() {
  const it = active(); if (!it || !it.result) return;
  const img = $("#stage img"), { width: W, height: H } = it.result;
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const x = cv.getContext("2d"); x.drawImage(img, 0, 0, W, H);
  const r = Math.max(13, Math.max(W, H) * 0.017);
  for (const d of visible(it)) {
    const c = infoFor(d.label).color;
    for (const poly of d.polygons) {
      x.beginPath(); poly.forEach((q, i) => i ? x.lineTo(q[0] * W, q[1] * H) : x.moveTo(q[0] * W, q[1] * H)); x.closePath();
      if (S.fill) { x.globalAlpha = 0.34; x.fillStyle = c; x.fill(); x.globalAlpha = 1; }
      if (S.outline) { x.lineWidth = Math.max(2, W / 400); x.strokeStyle = c; x.stroke(); }
    }
    if (S.numbers) {
      const bx = Math.min(Math.max(d.box[0] * W + r, r), W - r), by = Math.min(Math.max(d.box[1] * H + r, r), H - r);
      x.beginPath(); x.arc(bx, by, r, 0, 7); x.fillStyle = c; x.fill(); x.lineWidth = 2; x.strokeStyle = "#fff"; x.stroke();
      x.fillStyle = "#fff"; x.font = `700 ${r * 1.15}px system-ui,sans-serif`; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(d.id, bx, by);
    }
  }
  cv.toBlob(b => download(stem(it.name) + "_marked.png", b));
}
function downloadReport() {
  const it = active(); if (!it || !it.result) return;
  const rep = {
    photo: it.name, analysed_at: new Date().toISOString(), minimum_confidence: S.minConf,
    note: "Screening aid only. Not a safety assessment. Confirm important findings with a qualified inspector.",
    findings: visible(it).map(d => ({ number: d.id, type: d.label, confidence: d.score, how_sure: band(d.score).word,
      percent_of_photo: d.area_pct, location: where(d.box), description: infoFor(d.label).what, box_normalised: d.box })),
  };
  download(stem(it.name) + "_report.json", new Blob([JSON.stringify(rep, null, 2)], { type: "application/json" }));
}

/* ---------- wiring ---------- */
function wire() {
  const drop = $("#drop"), input = $("#file"), more = $("#fileMore");
  input.onchange = () => { addFiles(input.files); input.value = ""; };
  more.onchange = () => { addFiles(more.files); more.value = ""; };
  drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  ["dragenter", "dragover"].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  document.addEventListener("drop", e => addFiles(e.dataTransfer.files));
  $("#addMore").onclick = () => more.click();
  $("#clearAll").onclick = () => { S.items.forEach(i => URL.revokeObjectURL(i.url)); S.items = []; S.active = -1; $("#work").hidden = true; $("#intro").hidden = false; };
  $("#conf").oninput = e => { S.minConf = e.target.value / 100; $("#confVal").textContent = e.target.value + "%"; render(); };
  $("#optOutline").onchange = e => { S.outline = e.target.checked; renderStage(); };
  $("#optFill").onchange = e => { S.fill = e.target.checked; renderStage(); };
  $("#optNumbers").onchange = e => { S.numbers = e.target.checked; renderStage(); };
  $("#dlImg").onclick = downloadImage; $("#dlJson").onclick = downloadReport;
  $("#aboutBtn").onclick = () => $("#about").showModal();
}
wire(); pollHealth(); loadSamples();
