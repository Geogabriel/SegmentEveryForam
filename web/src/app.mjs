// SEF in the browser, stage 1: detection, review (zoom, remove, add with a box, undo), scale bar and the
// measurements CSV. Uses sef_core (detection), sef_measure (outlines, measurements) and sef_scalebar.

const $ = (id) => document.getElementById(id);
const COLORS = [[74, 222, 167], [255, 172, 80], [115, 173, 255], [234, 151, 226]];
const SELECTED = [255, 215, 0];
const CLICK_TOLERANCE = 0.008, ZOOM_MIN_WINDOW_PX = 80, LARGE_SPECIMEN_RATIO = 10, EDGE_MARGIN_PX = 2;
const TABLE_COLUMNS = [["area_mm2", "Area", "area"], ["perimeter_mm", "Perimeter", "length"], ["major_diameter_mm", "Major axis", "length"],
  ["minor_diameter_mm", "Minor axis", "length"], ["max_feret_diameter_mm", "Max Feret", "length"], ["min_feret_diameter_mm", "Min Feret", "length"],
  ["equivalent_diameter_mm", "Eq. diameter", "length"], ["aspect_ratio", "Aspect ratio", "ratio"], ["circularity", "Circularity", "ratio"],
  ["roundness", "Roundness", "ratio"]];

const S = { files: {}, sessions: {}, ep: null, image: null, feats: null, specimens: [], history: [], points: [], scaleSource: null,
  bars: [], selected: null, view: null, busy: false, initialCount: 0, edits: { removed_by_click: 0, removed_by_number: 0, added_with_box: 0 },
  sizeFilters: [], segmentation: null, base: null, drag: null };

// ---------- small helpers ----------
const plural = (n, word, many = word + "s") => `${n} ${n === 1 ? word : many}`;
function numbersText(indices) { // [0, 1, 2, 5] -> "1-3, 6"
  const n = [...indices].map((i) => i + 1).sort((a, b) => a - b), parts = [];
  for (let i = 0; i < n.length; i++) { let j = i; while (j + 1 < n.length && n[j + 1] === n[j] + 1) j++; parts.push(j > i ? `${n[i]}-${n[j]}` : `${n[i]}`); i = j; }
  return parts.join(", ");
}
function say(text, kind = "") { const el = $("status"); el.textContent = text; el.className = "card" + (kind ? " " + kind : ""); }
function fail(text) { say(text, "error"); throw Object.assign(new Error(text), { shown: true }); }
const tick = () => new Promise((r) => setTimeout(r, 0));
const num = (id) => { const v = $(id).value.trim(); if (v === "") return null; const x = Number(v); return Number.isFinite(x) ? x : NaN; };

// ---------- models ----------
function modelRole(name) {
  const n = name.toLowerCase();
  return n.includes("unet") ? "unet" : n.includes("encoder") ? "enc" : n.includes("decoder") ? "dec" : null;
}
$("f-models").addEventListener("change", (e) => {
  for (const f of e.target.files) { const role = modelRole(f.name); if (role) { S.files[role] = f; delete S.sessions[role]; } }
  const have = ["unet", "enc", "dec"].filter((r) => S.files[r]);
  $("models-note").textContent = have.length === 3
    ? `Ready: ${S.files.unet.name}, ${S.files.enc.name}, ${S.files.dec.name}.`
    : `Picked ${have.length} of 3. Choose unet.onnx, sam_encoder.onnx and sam_decoder.onnx together.`;
  $("l-models").classList.toggle("ready", have.length === 3);
  refreshButtons();
});
for (const r of document.querySelectorAll("input[name=ep]")) r.addEventListener("change", () => { S.sessions = {}; S.feats = null; });
if (!navigator.gpu) { document.querySelector("input[value=wasm]").checked = true; document.querySelector("input[value=webgpu]").disabled = true; }

async function sessions() {
  const ep = document.querySelector("input[name=ep]:checked").value;
  if (S.ep !== ep) { S.sessions = {}; S.ep = ep; }
  for (const role of ["unet", "enc", "dec"])
    if (!S.sessions[role]) S.sessions[role] = await ort.InferenceSession.create(new Uint8Array(await S.files[role].arrayBuffer()), { executionProviders: [ep] });
  return S.sessions;
}

// ---------- image ----------
async function readImage(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "none", colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(bmp, 0, 0);
  const rgba = g.getImageData(0, 0, bmp.width, bmp.height).data, rgb = new Uint8Array(bmp.width * bmp.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  return { rgb, rgba, width: bmp.width, height: bmp.height, name: file.name };
}
async function useImage(file) {
  if (!/\.(png|jpe?g)$/i.test(file.name)) fail("Choose a PNG or JPEG image (browsers cannot open TIFF files).");
  S.image = await readImage(file);
  S.feats = null; S.specimens = []; S.history = []; S.selected = null; S.initialCount = 0; S.segmentation = null;
  S.edits = { removed_by_click: 0, removed_by_number: 0, added_with_box: 0 }; S.sizeFilters = [];
  S.view = { x0: 0, y0: 0, x1: S.image.width, y1: S.image.height };
  S.bars = findScaleBars(S.image.rgb, S.image.height, S.image.width);
  S.points = S.bars.length ? S.bars[0].points.map((p) => [...p]) : [];
  S.scaleSource = S.bars.length ? "detected" : null;
  $("sample").value = file.name.replace(/\.[^.]+$/, "");
  $("l-image").classList.add("ready"); $("image-note").textContent = `${file.name}, ${S.image.width} × ${S.image.height} px`;
  $("workspace").classList.remove("hidden");
  rebuild();
  say(S.bars.length ? `Found a printed scale bar (${S.bars[0].length_px.toFixed(1)} px, marked in yellow). Enter its length in µm, then click Detect specimens.`
    : "No printed scale bar found: mark one with the Mark scale bar tool, or enter a known calibration. Then click Detect specimens.");
  refreshButtons();
}
$("f-image").addEventListener("change", (e) => e.target.files[0] && guard(() => useImage(e.target.files[0])));
for (const ev of ["dragover", "drop"]) document.addEventListener(ev, (e) => {
  e.preventDefault();
  if (ev === "drop" && e.dataTransfer.files[0]) guard(() => useImage(e.dataTransfer.files[0]));
});

// ---------- detection ----------
$("detect").addEventListener("click", () => guard(detect));
async function detect() {
  if (!S.image) fail("Choose an image first.");
  if (["unet", "enc", "dec"].some((r) => !S.files[r])) fail("Choose the three model files first.");
  S.busy = true; refreshButtons();
  const t0 = performance.now();
  say("Loading the models…"); await tick();
  const { unet, enc, dec } = await sessions();
  const { rgb, width: W, height: H } = S.image, t1 = performance.now();
  const { prob, tiles } = await unetInterior(ort, unet, rgb, H, W, { batch: 8, progress: async (a, b) => { say(`Finding specimens (U-Net): tile ${a} of ${b}`); await tick(); } });
  const boxes = promptBoxes(prob, H, W);
  say(`Outlining ${plural(boxes.length, "candidate")} (SAM): encoding the image…`); await tick();
  const sam = await samMasks(ort, enc, dec, rgb, H, W, boxes, { progress: async (a, b) => { if (a % 3 === 0 || a === b) { say(`Outlining specimens (SAM): ${a} of ${b}`); await tick(); } } });
  S.feats = sam.feats;
  const nested = removeNested(sam.specimens);
  S.history = []; S.selected = null;
  S.specimens = nested.kept.map((s) => ({ ...s, ring: traceRing(s.mask) }));
  S.initialCount = S.specimens.length;
  S.edits = { removed_by_click: 0, removed_by_number: 0, added_with_box: 0 }; S.sizeFilters = [];
  const seconds = (performance.now() - t1) / 1000, small = nested.removed.length - nested.groups;
  S.segmentation = { source: "U-Net and SAM 2.1 box prompts", masks_from_models: sam.specimens.length, device: S.ep, sam_size: "tiny",
    nested_masks_removed: small, merged_group_masks_removed: nested.groups, oversized_masks_dropped: sam.oversized, seconds: +seconds.toFixed(2),
    detection_timing: { tiles, boxes: boxes.length, unet_s: +((performance.now() - t1) / 1000 - (sam.ms.samEncode + sam.ms.samDecode) / 1000).toFixed(2),
      sam_encode_s: +(sam.ms.samEncode / 1000).toFixed(2), sam_masks_s: +(sam.ms.samDecode / 1000).toFixed(2), model_loading_s: +((t1 - t0) / 1000).toFixed(2) } };
  rebuild();
  let text = `Detected ${S.specimens.length} specimens with ${S.ep === "webgpu" ? "the graphics card (WebGPU)" : "the processor (WebAssembly)"} in ${seconds.toFixed(1)} s`;
  if (small) text += ` (and dropped ${plural(small, "small mask")} lying inside larger ones)`;
  if (nested.groups) text += `; ${plural(nested.groups, "mask")} covering a pile of touching specimens left out and the specimens inside kept`;
  if (sam.oversized) text += `; ${plural(sam.oversized, "mask")} that spread far beyond the candidate specimen left out`;
  const large = largeSpecimens();
  if (large.length) text += `. Specimen${large.length > 1 ? "s" : ""} ${numbersText(large)} ${large.length > 1 ? "are" : "is"} more than ${LARGE_SPECIMEN_RATIO} times the median specimen area; check that each is one specimen`;
  const edge = edgeSpecimens();
  if (edge.length) text += `. ${plural(edge.length, "specimen")} ${edge.length > 1 ? "touch" : "touches"} the image edge (${numbersText(edge)}); their outlines are cut off, so consider Remove specimens on the image edge`;
  say(text + ".");
}
function largeSpecimens() {
  if (S.specimens.length < 3) return [];
  const a = S.specimens.map((s) => s.mask.area).sort((p, q) => p - q), n = a.length, med = n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  return S.specimens.map((s, i) => [s.mask.area, i]).filter(([v]) => v > LARGE_SPECIMEN_RATIO * med).map(([, i]) => i);
}
const edgeSpecimens = () => S.specimens.map((s, i) => [touchesEdge(s.ring, S.image.width, S.image.height, EDGE_MARGIN_PX), i]).filter(([e]) => e).map(([, i]) => i);

// ---------- review ----------
function remember() { S.history.push({ specimens: S.specimens.slice(), points: S.points.map((p) => [...p]), scaleSource: S.scaleSource, edits: { ...S.edits }, sizeFilters: S.sizeFilters.slice() }); if (S.history.length > 50) S.history.shift(); }
$("undo").addEventListener("click", () => guard(() => {
  const last = S.history.pop(); if (!last) fail("Nothing to undo.");
  Object.assign(S, last); S.selected = null; rebuild(); say(`Undid the last edit; ${plural(S.specimens.length, "specimen")} in the current review.`);
}));

function pointToRing(x, y, ring) {
  let best = Infinity;
  for (let i = 0; i < ring.length - 1; i++) {
    const [ax, ay] = ring[i], [bx, by] = ring[i + 1], dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy;
    const t = L ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / L)) : 0;
    best = Math.min(best, Math.hypot(x - ax - t * dx, y - ay - t * dy));
  }
  return best;
}
function maskAt(x, y) { // topmost mask covering the pixel, else the nearest within the click tolerance
  const px = Math.round(x), py = Math.round(y);
  for (let i = S.specimens.length - 1; i >= 0; i--) {
    const m = S.specimens[i].mask;
    if (px >= m.x && py >= m.y && px < m.x + m.w && py < m.y + m.h && m.data[(py - m.y) * m.w + px - m.x]) return i;
  }
  const v = S.view, tol = CLICK_TOLERANCE * Math.max(v.x1 - v.x0, v.y1 - v.y0);
  let best = null, bd = Infinity;
  S.specimens.forEach((s, i) => {
    const m = s.mask;
    if (x < m.x - tol - 1 || x > m.x + m.w + tol || y < m.y - tol - 1 || y > m.y + m.h + tol) return;
    const d = pointToRing(x, y, s.ring); if (d <= tol && d < bd) { bd = d; best = i; }
  });
  return best;
}

function parseNumbers(text, count) {
  const numbers = new Set();
  for (const part of (text || "").replace(/;/g, ",").replace(/ /g, ",").split(",")) {
    if (!part) continue;
    const [lo, hi] = part.split("-");
    let a = Number(lo), b = Number(hi === undefined || hi === "" ? lo : hi);
    if (!Number.isInteger(a) || !Number.isInteger(b) || part.split("-").length > 2) fail(`"${part}" is not a specimen number. Type numbers like 100, 101 or 5-7.`);
    if (a > b) [a, b] = [b, a];
    for (let k = a; k <= b; k++) numbers.add(k);
  }
  if (!numbers.size) fail("Type the numbers of the specimens to remove, for example 100, 101.");
  const missing = [...numbers].filter((k) => k < 1 || k > count).sort((p, q) => p - q);
  if (missing.length) fail(`There is no specimen ${numbersText(missing.map((k) => k - 1))}; the masks are numbered 1 to ${count}.`);
  return [...numbers].sort((p, q) => p - q);
}
$("remove-numbers").addEventListener("click", () => guard(() => {
  if (!S.specimens.length) fail("Detect specimens first.");
  const numbers = parseNumbers($("numbers").value, S.specimens.length), drop = new Set(numbers.map((k) => k - 1));
  remember(); S.specimens = S.specimens.filter((_, i) => !drop.has(i)); S.edits.removed_by_number += drop.size; S.selected = null;
  $("numbers").value = ""; rebuild();
  say(`Removed ${plural(drop.size, "specimen")} (${numbersText([...drop])}); ${plural(S.specimens.length, "specimen")} remain. The others are renumbered.`);
}));
$("remove-edge").addEventListener("click", () => guard(() => {
  if (!S.specimens.length) fail("Detect specimens first.");
  const edge = new Set(edgeSpecimens());
  if (!edge.size) { say("No specimens touch the image edge."); return; }
  remember(); S.specimens = S.specimens.filter((_, i) => !edge.has(i)); S.selected = null;
  S.sizeFilters.push({ filter: "image_edge", margin_px: EDGE_MARGIN_PX, removed: edge.size }); rebuild();
  say(`Removed ${plural(edge.size, "specimen")} touching the image edge (${numbersText([...edge])}); ${S.specimens.length} remain. Undo brings them back.`);
}));

// ---------- zoom ----------
function zoomAt(x, y) {
  const { width: W, height: H } = S.image, v = S.view;
  const w = Math.max(ZOOM_MIN_WINDOW_PX, (v.x1 - v.x0) / 2), h = Math.max(ZOOM_MIN_WINDOW_PX * H / W, (v.y1 - v.y0) / 2);
  const x0 = Math.min(Math.max(0, x - w / 2), W - w), y0 = Math.min(Math.max(0, y - h / 2), H - h);
  S.view = { x0, y0, x1: x0 + w, y1: y0 + h }; draw();
}
$("zoom-out").addEventListener("click", () => {
  if (!S.image) return;
  const { width: W, height: H } = S.image, v = S.view, cx = (v.x0 + v.x1) / 2, cy = (v.y0 + v.y1) / 2;
  const w = Math.min(W, (v.x1 - v.x0) * 2), h = Math.min(H, (v.y1 - v.y0) * 2), x0 = Math.min(Math.max(0, cx - w / 2), W - w), y0 = Math.min(Math.max(0, cy - h / 2), H - h);
  S.view = { x0, y0, x1: x0 + w, y1: y0 + h }; draw();
});
$("whole").addEventListener("click", () => { if (S.image) { S.view = { x0: 0, y0: 0, x1: S.image.width, y1: S.image.height }; draw(); } });

// ---------- clicks on the image ----------
const canvas = $("view");
function imagePoint(e) {
  const r = canvas.getBoundingClientRect(), v = S.view;
  return [v.x0 + ((e.clientX - r.left) / r.width) * (v.x1 - v.x0) - 0.5, v.y0 + ((e.clientY - r.top) / r.height) * (v.y1 - v.y0) - 0.5];
}
const tool = () => document.querySelector("input[name=tool]:checked").value;
// An arrow, except a cross for the tools that need a precise point.
for (const r of document.querySelectorAll("input[name=tool]")) r.addEventListener("change", () => canvas.classList.toggle("precise", ["box", "scale"].includes(tool())));
canvas.addEventListener("mousedown", (e) => { if (S.image && tool() === "box" && !S.busy) { S.drag = { a: imagePoint(e), b: imagePoint(e) }; draw(); } });
canvas.addEventListener("mousemove", (e) => { if (S.drag) { S.drag.b = imagePoint(e); draw(); } });
window.addEventListener("mouseup", (e) => {
  if (!S.drag) return;
  const { a } = S.drag, b = imagePoint(e); S.drag = null;
  guard(() => addWithBox(a, b));
});
canvas.addEventListener("click", (e) => {
  if (!S.image || S.busy || tool() === "box") return;
  const [x, y] = imagePoint(e);
  if (x < -0.5 || y < -0.5 || x > S.image.width - 0.5 || y > S.image.height - 0.5) return;
  guard(() => onClick(tool(), x, y));
});
function onClick(mode, x, y) {
  if (mode === "zoom") return zoomAt(x, y);
  if (mode === "scale") return markScale(x, y);
  if (!S.specimens.length) fail("Detect specimens first.");
  const i = maskAt(x, y);
  if (mode === "inspect") {
    S.selected = i; rebuild(false);
    if (i === null) { say("No specimen there."); return; }
    const row = rows()[i], ppm = calibration();
    say(ppm ? `Specimen ${i + 1}: area ${(row.area_mm2 * 1e6).toFixed(0)} µm², max Feret ${(row.max_feret_diameter_mm * 1e3).toFixed(1)} µm, min Feret ${(row.min_feret_diameter_mm * 1e3).toFixed(1)} µm, circularity ${row.circularity.toFixed(3)}.`
      : `Specimen ${i + 1}: area ${(row.area_mm2 / 1e6).toFixed(0)} px², max Feret ${(row.max_feret_diameter_mm / 1e3).toFixed(1)} px. Set the scale to see sizes in µm.`);
    return;
  }
  if (mode === "remove") {
    if (i === null) fail("Click inside the mask you want to remove.");
    remember(); S.specimens.splice(i, 1); S.edits.removed_by_click++; S.selected = null; rebuild();
    say(`Removed specimen ${i + 1}; ${plural(S.specimens.length, "specimen")} in the current review.`);
  }
}
async function addWithBox(a, b) {
  const { width: W, height: H } = S.image;
  const box = [Math.max(0, Math.min(a[0], b[0])), Math.max(0, Math.min(a[1], b[1])), Math.min(W - 1, Math.max(a[0], b[0])), Math.min(H - 1, Math.max(a[1], b[1]))].map(Math.round);
  if (box[2] - box[0] < 4 || box[3] - box[1] < 4) { draw(); fail("Drag a box around the specimen (press, drag and release)."); }
  if (!S.feats) fail("Detect specimens first: the box tool uses the image encoding made then.");
  S.busy = true; refreshButtons(); say("Outlining the specimen in the box…"); await tick();
  const r = await boxMask(ort, S.sessions.dec, S.feats, H, W, box);
  if (!r || r.mask.area < 3) fail("SAM found no specimen in that box. Try a slightly larger box.");
  remember(); S.specimens.push({ score: r.score, box, mask: r.mask, ring: traceRing(r.mask) }); S.edits.added_with_box++;
  S.selected = S.specimens.length - 1; rebuild();
  say(`Added specimen ${S.specimens.length}; ${plural(S.specimens.length, "specimen")} in the current review.`);
}

// ---------- scale ----------
function markScale(x, y) {
  const clicked = [x, y], [sx, sy] = snapToScaleBar(S.bars, x, y), snapped = sx !== x || sy !== y;
  S.scaleSource = snapped ? "clicked, snapped to the bar end" : "clicked";
  remember();
  if (S.points.length !== 1) { S.points = [[sx, sy]]; say((snapped ? "Snapped to the end of the scale bar. " : "") + "Click the other end of the scale bar."); }
  else if (sx === S.points[0][0] && sy === S.points[0][1]) { S.history.pop(); fail("Choose a different point for the other end of the scale bar."); }
  else { S.points.push([sx, sy]); say((snapped ? "Snapped to the end of the scale bar. " : "") + `Scale bar spans ${barPx().toFixed(1)} pixels. Enter its printed length in µm.`); checkScaleLength(); }
  rebuild(false);
  void clicked;
}
const barPx = () => (S.points.length === 2 ? Math.hypot(S.points[1][0] - S.points[0][0], S.points[1][1] - S.points[0][1]) : null);
function calibration() { // pixels per metre, or null
  const known = num("known"), um = num("scale-um");
  if (known && known > 0) return known * 1e6;
  if (S.points.length === 2 && um && um > 0) return barPx() / (um * 1e-6);
  return null;
}
function checkScaleLength() {
  const um = num("scale-um");
  if (S.points.length === 2 && um && Math.abs(um - barPx()) < 1)
    $("scale-warn").textContent = `${um} µm is the scale bar's length in pixels. Enter the length printed on the bar instead (for example 500). If the bar really is labelled ${um} µm, ignore this message.`;
  else $("scale-warn").textContent = "";
}
for (const id of ["scale-um", "known"]) $(id).addEventListener("input", () => { checkScaleLength(); renderTable(); renderScale(); });

// ---------- measurements ----------
function rows() {
  const ppm = calibration() || 1, meta = { image_id: "", sample_id: "", species: "", depth_ccsf: null, Age_Ma: null };
  return foramRows(S.specimens.map((s) => s.ring), ppm, meta, S.image.width, S.image.height);
}
function renderTable() {
  const table = $("table");
  if (!S.image || !S.specimens.length) { table.innerHTML = ""; $("table-note").textContent = ""; return; }
  const ppm = calibration(), data = rows(), edge = new Set(edgeSpecimens());
  const unit = { area: ppm ? " (mm²)" : " (px²)", length: ppm ? " (mm)" : " (px)", ratio: "" };
  const head = ["#", ...(edge.size ? ["Edge"] : []), ...TABLE_COLUMNS.map(([, n, k]) => n + unit[k])];
  const fmt = (v, k) => (k === "ratio" ? v.toFixed(3) : ppm ? v.toFixed(k === "area" ? 5 : 4) : (k === "area" ? v / 1e6 : v / 1e3).toFixed(k === "area" ? 0 : 1));
  table.innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    data.map((r, i) => `<tr data-i="${i}"${i === S.selected ? ' class="sel"' : ""}><td>${i + 1}</td>${edge.size ? `<td>${edge.has(i) ? "yes" : ""}</td>` : ""}${TABLE_COLUMNS.map(([c, , k]) => `<td>${fmt(r[c], k)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  $("table-note").textContent = ppm ? "" : "Sizes are in pixels until the scale is set.";
}
$("table").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) { S.selected = +tr.dataset.i; rebuild(false); } });

function exportCSV() {
  if (!S.specimens.length) fail("Detect specimens and keep at least one before exporting.");
  const ppm = calibration();
  if (!ppm) fail(S.points.length === 2 ? "Enter the scale bar's printed length in µm (or a known calibration) before exporting." : "Mark both scale-bar endpoints or enter a known calibration before exporting.");
  const imageId = S.image.name.replace(/\.[^.]+$/, ""), sample = $("sample").value.trim() || imageId;
  const value = (id) => { const v = $(id).value.trim(); if (v === "") return null; const x = Number(v); return Number.isFinite(x) ? x : v; };
  const meta = { image_id: imageId, sample_id: sample, species: $("species").value.trim(), depth_ccsf: value("depth"), Age_Ma: value("age") };
  const csv = toCSV(foramRows(S.specimens.map((s) => s.ring), ppm, meta, S.image.width, S.image.height));
  const safe = sample.replace(/[^\w.-]+/g, "_").replace(/^[._]+|[._]+$/g, "") || "sample";
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `SEF_${safe}_foram_data.csv`; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  say(`Saved SEF_${safe}_foram_data.csv: ${plural(S.specimens.length, "specimen")}, ${(ppm * 1e-6).toFixed(4)} px per µm.`);
  return csv;
}
$("export").addEventListener("click", () => guard(exportCSV));

// ---------- drawing ----------
function rebuild(full = true) { // redraw the masks onto the full-size picture, then the view
  if (!S.image) return;
  const { width: W, height: H, rgba } = S.image;
  if (!S.base || S.base.width !== W || S.base.height !== H) S.base = new OffscreenCanvas(W, H);
  const out = new ImageData(new Uint8ClampedArray(rgba), W, H), d = out.data;
  S.specimens.forEach(({ mask: m }, n) => {
    const [r, g, b] = n === S.selected ? SELECTED : COLORS[n % COLORS.length];
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
      if (!m.data[y * m.w + x]) continue;
      const edge = y === 0 || x === 0 || y === m.h - 1 || x === m.w - 1 || !m.data[(y - 1) * m.w + x] || !m.data[(y + 1) * m.w + x] || !m.data[y * m.w + x - 1] || !m.data[y * m.w + x + 1];
      const p = ((y + m.y) * W + x + m.x) * 4, a = edge ? 1 : n === S.selected ? 0.45 : 0.28;
      d[p] = d[p] * (1 - a) + r * a; d[p + 1] = d[p + 1] * (1 - a) + g * a; d[p + 2] = d[p + 2] * (1 - a) + b * a;
    }
  });
  S.base.getContext("2d").putImageData(out, 0, 0);
  S.centres = S.specimens.map(({ mask: m }) => { let sy = 0, sx = 0, k = 0; for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) { sy += y; sx += x; k++; } return [m.x + sx / k, m.y + sy / k]; });
  draw(); renderTable(); renderScale(); refreshButtons();
  $("count").textContent = S.specimens.length ? `${plural(S.specimens.length, "specimen")}` : "";
  void full;
}
function draw() {
  if (!S.image || !S.base) return;
  // Fit the view in the column and in about 80 % of the window's height, so the whole picture is on screen.
  const v = S.view, aspect = (v.y1 - v.y0) / (v.x1 - v.x0), dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(200, Math.min($("viewer").clientWidth, (window.innerHeight * 0.8) / aspect)), cssH = cssW * aspect;
  canvas.style.width = cssW + "px"; canvas.style.height = cssH + "px"; canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
  const g = canvas.getContext("2d"), k = canvas.width / (v.x1 - v.x0);
  g.imageSmoothingEnabled = k < 1;
  g.drawImage(S.base, v.x0, v.y0, v.x1 - v.x0, v.y1 - v.y0, 0, 0, canvas.width, canvas.height);
  const P = (x, y) => [(x + 0.5 - v.x0) * k, (y + 0.5 - v.y0) * k];
  g.font = `bold ${Math.round(13 * dpr)}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 3 * dpr; g.strokeStyle = "#000"; g.fillStyle = "#fff";
  (S.centres || []).forEach(([x, y], n) => { const [cx, cy] = P(x, y); if (cx > -20 && cy > -20 && cx < canvas.width + 20 && cy < canvas.height + 20) { g.strokeText(String(n + 1), cx, cy); g.fillText(String(n + 1), cx, cy); } });
  if (S.points.length) {
    g.strokeStyle = "#ffd400"; g.fillStyle = "#ffd400"; g.lineWidth = 2 * dpr;
    const pts = S.points.map(([x, y]) => P(x, y));
    if (pts.length === 2) { g.beginPath(); g.moveTo(...pts[0]); g.lineTo(...pts[1]); g.stroke(); }
    for (const [x, y] of pts) { g.beginPath(); g.arc(x, y, 4 * dpr, 0, 2 * Math.PI); g.fill(); }
  }
  if (S.drag) {
    const [ax, ay] = P(...S.drag.a), [bx, by] = P(...S.drag.b);
    g.strokeStyle = "#ffd400"; g.lineWidth = 2 * dpr; g.setLineDash([6 * dpr, 4 * dpr]); g.strokeRect(ax, ay, bx - ax, by - ay); g.setLineDash([]);
  }
}
window.addEventListener("resize", draw);
function renderScale() {
  const px = barPx(), ppm = calibration();
  $("scale-info").textContent = (px ? `Scale bar: ${px.toFixed(1)} px (${S.scaleSource || "marked"}).` : "No scale bar marked.") +
    (ppm ? ` Calibration: ${(ppm * 1e-6).toFixed(4)} px per µm.` : "");
}
function refreshButtons() {
  const models = ["unet", "enc", "dec"].every((r) => S.files[r]);
  $("detect").disabled = S.busy || !models || !S.image;
  $("export").disabled = S.busy || !S.specimens.length;
}
async function guard(fn) {
  try { await fn(); } catch (e) { if (!e.shown) { console.error(e); say("Something went wrong: " + (e && e.message ? e.message : e), "error"); } }
  finally { S.busy = false; refreshButtons(); }
}

// Hooks for automated tests: load outlines from a label image instead of detecting.
window.SEF = { state: S, rebuild, exportCSV, onClick, parseNumbers, maskAt,
  loadLabels(labels) { // labels: Uint16Array H*W, 0 = background
    const { width: W, height: H } = S.image, out = [];
    let n = 0; for (let i = 0; i < labels.length; i++) if (labels[i] > n) n = labels[i];
    for (let k = 1; k <= n; k++) {
      let x0 = W, y0 = H, x1 = -1, y1 = -1;
      for (let i = 0; i < labels.length; i++) if (labels[i] === k) { const y = (i / W) | 0, x = i - y * W; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      if (x1 < 0) continue;
      const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h); let area = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (labels[(y + y0) * W + x + x0] === k) { data[y * w + x] = 1; area++; }
      const mask = largestComponent({ x: x0, y: y0, w, h, data, area });
      out.push({ score: 1, box: [x0, y0, x1, y1], mask, ring: traceRing(mask) });
    }
    S.specimens = out; S.initialCount = out.length; rebuild();
  } };
