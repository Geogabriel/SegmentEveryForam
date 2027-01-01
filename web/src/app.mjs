// SEF in the browser, stage 2: detection, review (zoom, remove, add with a box, merge, split, fix with a brush,
// class tags, undo), scale bar, and the export (measurements CSV, or the desktop app's whole ZIP).
// Uses sef_core (detection), sef_measure (outlines, measurements), sef_scalebar, sef_edit and sef_export.

const $ = (id) => document.getElementById(id);
const COLORS = [[74, 222, 167], [255, 172, 80], [115, 173, 255], [234, 151, 226]];
const SELECTED = [255, 215, 0];
const DEFAULT_CLASSES = ["planktic", "benthic", "fragment", "other"];
const CLASS_COLORS = [[0, 190, 170], [240, 130, 40], [90, 140, 255], [220, 90, 200], [150, 200, 60], [230, 70, 70], [150, 110, 230], [170, 120, 70], [60, 200, 230], [240, 200, 60]];
const UNTAGGED_COLOR = [160, 160, 160], ADD_PAINT = [0, 200, 83], CUT_PAINT = [255, 23, 68];
const APP_VERSION = "browser test build, stage 3", ORT_VERSION = "1.31.1", LOG_FORMAT = 1;
const CLICK_TOLERANCE = 0.008, ZOOM_MIN_WINDOW_PX = 80, LARGE_SPECIMEN_RATIO = 10, EDGE_MARGIN_PX = 2;
const TABLE_COLUMNS = [["area_mm2", "Area", "area"], ["perimeter_mm", "Perimeter", "length"], ["major_diameter_mm", "Major axis", "length"],
  ["minor_diameter_mm", "Minor axis", "length"], ["max_feret_diameter_mm", "Max Feret", "length"], ["min_feret_diameter_mm", "Min Feret", "length"],
  ["equivalent_diameter_mm", "Eq. diameter", "length"], ["aspect_ratio", "Aspect ratio", "ratio"], ["circularity", "Circularity", "ratio"],
  ["roundness", "Roundness", "ratio"]];

const S = { files: {}, sessions: {}, ep: null, image: null, feats: null, specimens: [], history: [], points: [], scaleSource: null,
  bars: [], selected: null, view: null, busy: false, initialCount: 0, initial: new Set(), edits: {},
  sizeFilters: [], segmentation: null, base: null, drag: null, classes: DEFAULT_CLASSES.slice(), tagClass: DEFAULT_CLASSES[0],
  mergeFirst: null, fixing: null, imageFile: null, hashes: new Map(), detection: null, marked: new Set() };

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

// ---------- models: downloaded from Hugging Face once and kept by the browser, or picked from this computer ----------
// The files are pinned by size and SHA-256 (when known), so a changed file on the server is never used unnoticed.
const MODEL_REPO = "Geogabriel/SegmentEveryForam-onnx", MODEL_REVISION = "__MODEL_REVISION__";
const MODELS = __MODEL_LIST__; // role -> { file, bytes, sha256 }
const MODEL_CACHE = "sef-models-v1", ROLES = ["unet", "enc", "dec"];
const modelBase = new URLSearchParams(location.search).get("models") || `https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/`;
const modelUrl = (role) => new URL(MODELS[role].file, new URL(modelBase, location.href)).href;
const totalMB = () => (ROLES.every((r) => MODELS[r].bytes) ? Math.round(ROLES.reduce((a, r) => a + MODELS[r].bytes, 0) / 1e6) : 165);

function modelRole(name) {
  const n = name.toLowerCase();
  return n.includes("unet") ? "unet" : n.includes("encoder") ? "enc" : n.includes("decoder") ? "dec" : null;
}
async function openCache() { try { return self.caches ? await caches.open(MODEL_CACHE) : null; } catch { return null; } }
async function cachedRoles() { const c = await openCache(); if (!c) return []; const out = []; for (const r of ROLES) if (await c.match(modelUrl(r))) out.push(r); return out; }
async function downloadModel(role, report) { // with progress; checked against the pinned size and hash before it is kept
  const url = modelUrl(role), response = await fetch(url, { mode: "cors" });
  if (!response.ok) throw new Error(`Could not download ${MODELS[role].file} (HTTP ${response.status}).`);
  const total = +response.headers.get("content-length") || MODELS[role].bytes || 0, reader = response.body.getReader(), chunks = [];
  let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; report(got, total); }
  const bytes = new Uint8Array(got); let o = 0; for (const c of chunks) { bytes.set(c, o); o += c.length; }
  if (MODELS[role].bytes && got !== MODELS[role].bytes) throw new Error(`${MODELS[role].file} arrived with ${got} bytes, not the expected ${MODELS[role].bytes}. Try again.`);
  if (MODELS[role].sha256 && (await sha256(bytes)) !== MODELS[role].sha256) throw new Error(`${MODELS[role].file} does not match the expected file (SHA-256). Try again.`);
  const c = await openCache(); if (c) try { await c.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(got) } })); } catch { /* full storage: works without keeping */ }
  return bytes;
}
// The models' bytes, from the browser's store, Hugging Face or the files picked here; sent to the worker once.
async function ensureModels() {
  if (S.modelsSent) return;
  const files = {}, info = {};
  if (S.picked) {
    for (const r of ROLES) { files[r] = await S.picked[r].arrayBuffer(); info[r] = { file: S.picked[r].name, bytes: S.picked[r].size, source: "picked from this computer" }; }
  } else {
    const c = await openCache(), done = {};
    for (const r of ROLES) {
      const hit = c && (await c.match(modelUrl(r)));
      if (hit) { files[r] = await hit.arrayBuffer(); done[r] = files[r].byteLength; continue; }
      files[r] = (await downloadModel(r, (got, total) => { done[r] = got;
        const all = ROLES.reduce((a, k) => a + (done[k] || 0), 0);
        say(`Downloading the models (first time only): ${(all / 1e6).toFixed(0)} of ${totalMB()} MB…`); })).buffer;
    }
    for (const r of ROLES) info[r] = { file: MODELS[r].file, bytes: files[r].byteLength, source: modelUrl(r) };
  }
  for (const r of ROLES) info[r].sha256 = await sha256(new Uint8Array(files[r]));
  S.modelInfo = info;
  await call("models", { files }, Object.values(files));
  S.modelsSent = true; showModels();
}
async function showModels() {
  if (S.picked) { $("models-note").textContent = `Using ${ROLES.map((r) => S.picked[r].name).join(", ")} from this computer.`; $("l-models").classList.add("ready"); return; }
  const have = await cachedRoles();
  $("models-note").textContent = have.length === 3 ? "Ready: kept in this browser from an earlier visit." :
    `About ${totalMB()} MB, downloaded from Hugging Face the first time you detect specimens, then kept in this browser.`;
  $("models-state").classList.toggle("ready", have.length === 3);
}
$("f-models").addEventListener("change", (e) => {
  const picked = { ...(S.pickedPartial || {}) };
  for (const f of e.target.files) { const role = modelRole(f.name); if (role) picked[role] = f; }
  const have = ROLES.filter((r) => picked[r]);
  if (have.length === 3) { S.picked = picked; S.pickedPartial = null; S.modelsSent = false; S.feats = false; showModels(); }
  else { S.pickedPartial = picked; $("models-note").textContent = `Picked ${have.length} of 3. Choose unet.onnx, sam_encoder.onnx and sam_decoder.onnx together.`; }
  refreshButtons();
});
for (const r of document.querySelectorAll("input[name=ep]")) r.addEventListener("change", () => { S.feats = false; });

// ---------- the worker ----------
const worker = new Worker(URL.createObjectURL(new Blob([document.getElementById("worker-src").textContent], { type: "text/javascript" })), { type: "module" });
const pending = new Map(); let nextId = 0;
worker.onmessage = (e) => { const { id, progress, result, error } = e.data, p = pending.get(id); if (!p) return;
  if (progress !== undefined) { say(progress); return; }
  pending.delete(id); error ? p.reject(Object.assign(new Error(error), {})) : p.resolve(result); };
worker.onerror = (e) => { for (const p of pending.values()) p.reject(new Error(e.message || "The background worker stopped.")); pending.clear(); };
function call(type, args, transfer = []) { return new Promise((resolve, reject) => { const id = nextId++; pending.set(id, { resolve, reject }); worker.postMessage({ id, type, args }, transfer); }); }
const workerReady = call("init", { ortUrl: new URL(ORT_URL, location.href).href, wasmPaths: new URL(ORT_WASM, location.href).href, threads: Math.min(8, navigator.hardwareConcurrency || 4) })
  .then((r) => { S.runtime = r; if (!r.webgpu) { document.querySelector("input[value=wasm]").checked = true; document.querySelector("input[value=webgpu]").disabled = true; } return r; });
async function sessions() {
  await workerReady; await ensureModels();
  const device = document.querySelector("input[name=ep]:checked").value;
  await call("load", { device }); S.ep = device;
}
showModels();

// ---------- image ----------
// TIFF, which browsers cannot open themselves, goes through UTIF (with pako for Deflate). As in the desktop app
// (Pillow), the first page is used and any transparency channel is dropped. 16-bit greyscale is scaled so that its
// brightest pixel is 255 (load_image); 16-bit colour becomes 8-bit by its high byte, as Pillow does.
const isTiff = (file) => /\.tiff?$/i.test(file.name) || /^image\/tiff$/i.test(file.type);
async function readTiff(file) {
  const buf = await file.arrayBuffer();
  let ifd;
  try {
    const ifds = UTIF.decode(buf);
    ifd = ifds.find((d) => d.t256 && d.t257);
    if (!ifd) throw new Error("no image in the file");
    if ([6, 7].includes(ifd.t259 && ifd.t259[0])) fail("This TIFF is JPEG-compressed, which the browser version cannot read yet. Save it as PNG, or as an uncompressed or LZW TIFF, or use the desktop app.");
    UTIF.decodeImage(buf, ifd);
  } catch (e) { if (e.shown) throw e; fail(`Could not read this TIFF file (${e.message || e}). Save it as PNG or an uncompressed or LZW TIFF and try again.`); }
  const width = ifd.width, height = ifd.height, rgb = new Uint8Array(width * height * 3);
  const bits = ifd.t258 ? ifd.t258[0] : 1, samples = ifd.t277 ? ifd.t277[0] : 1, photometric = ifd.t262 ? ifd.t262[0] : 1;
  if (bits === 16 && samples === 1 && photometric === 1) { // 16-bit greyscale: scaled so the brightest pixel is 255, as the desktop app
    const v = new DataView(ifd.data.buffer, ifd.data.byteOffset, ifd.data.byteLength), n = width * height; // UTIF has made it little-endian
    let top = 0; for (let i = 0; i < n; i++) { const x = v.getUint16(2 * i, true); if (x > top) top = x; }
    const rgba = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n; i++) { const g = top ? Math.floor((v.getUint16(2 * i, true) * 255 + (top >> 1)) / top) : 0;
      rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = g; rgba[4 * i] = rgba[4 * i + 1] = rgba[4 * i + 2] = g; rgba[4 * i + 3] = 255; }
    return { rgb, rgba, width, height, name: file.name };
  }
  const rgba = new Uint8ClampedArray(UTIF.toRGBA8(ifd));
  if (!width || !height || rgba.length !== width * height * 4) fail("This TIFF uses a format the page cannot read yet. Save it as PNG and try again.");
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; rgba[i + 3] = 255; }
  return { rgb, rgba, width, height, name: file.name };
}
async function readImage(file) {
  if (isTiff(file)) return readTiff(file);
  const bmp = await createImageBitmap(file, { imageOrientation: "none", colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(bmp, 0, 0);
  const rgba = g.getImageData(0, 0, bmp.width, bmp.height).data, rgb = new Uint8Array(bmp.width * bmp.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  return { rgb, rgba, width: bmp.width, height: bmp.height, name: file.name };
}
async function useImage(file) {
  if (!/\.(png|jpe?g|tiff?)$/i.test(file.name)) fail("Choose a PNG, JPEG or TIFF image.");
  S.image = await readImage(file);
  if (S.feats) call("forget").catch(() => {});
  S.imageFile = file; S.feats = false; S.specimens = []; S.history = []; S.selected = null; S.initialCount = 0; S.initial = new Set(); S.segmentation = null;
  S.edits = {}; S.sizeFilters = []; S.mergeFirst = null; S.fixing = null; S.detection = null; S.marked = new Set(); S.classes = DEFAULT_CLASSES.slice(); renderClasses();
  S.view = { x0: 0, y0: 0, x1: S.image.width, y1: S.image.height };
  S.original = new OffscreenCanvas(S.image.width, S.image.height); // the photo without masks, for Compare with original
  S.original.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(S.image.rgba), S.image.width, S.image.height), 0, 0);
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
  S.busy = true; refreshButtons();
  const t0 = performance.now();
  say("Loading the models…"); await tick();
  await sessions();
  const { rgb, width: W, height: H } = S.image, t1 = performance.now();
  // Runs in the worker; a copy of the pixels goes there, so the page keeps its own.
  const sam = await call("detect", { rgb: rgb.slice(), height: H, width: W });
  const { prob, edge, tiles, boxes } = sam;
  S.feats = true; // the encoding of this image is in the worker, for the box and point tools
  const nested = removeNested(sam.specimens);
  S.history = []; S.selected = null;
  S.specimens = nested.kept.map((s) => ({ ...s, ring: traceRing(s.mask) }));
  S.initialCount = S.specimens.length; S.initial = new Set(S.specimens.map((s) => s.mask));
  // Kept for the segmentation-steps figure in the export.
  S.detection = { prob, edge, boxes, masks: S.specimens.map((s) => s.mask), dropped: nested.removed.length }; S.marked = new Set();
  S.edits = {}; S.sizeFilters = []; S.mergeFirst = null; S.fixing = null;
  const seconds = sam.seconds, small = nested.removed.length - nested.groups;
  S.segmentation = { source: "U-Net and SAM 2.1 box prompts", masks_from_models: sam.specimens.length, device: S.ep, sam_size: "tiny",
    nested_masks_removed: small, merged_group_masks_removed: nested.groups, oversized_masks_dropped: sam.oversized, seconds: +seconds.toFixed(2),
    detection_timing: { tiles, boxes: boxes.length, unet_s: +(seconds - (sam.ms.samEncode + sam.ms.samDecode) / 1000).toFixed(2),
      sam_encode_s: +(sam.ms.samEncode / 1000).toFixed(2), sam_masks_s: +(sam.ms.samDecode / 1000).toFixed(2), model_loading_s: +((t1 - t0) / 1000).toFixed(2), threads: S.ep === "wasm" ? S.runtime.threads : undefined } };
  rebuild();
  let text = `Detected ${S.specimens.length} specimens with ${S.ep === "webgpu" ? "the graphics card (WebGPU)" : "the processor (WebAssembly)"} in ${seconds.toFixed(1)} s`;
  if (small) text += ` (and dropped ${plural(small, "small mask")} lying inside larger ones)`;
  if (nested.groups) text += `; ${plural(nested.groups, "mask")} covering a pile of touching specimens left out and the specimens inside kept`;
  if (sam.oversized) text += `; ${plural(sam.oversized, "mask")} that spread far beyond the candidate specimen left out`;
  const large = largeSpecimens();
  if (large.length) text += `. Specimen${large.length > 1 ? "s" : ""} ${numbersText(large)} ${large.length > 1 ? "are" : "is"} more than ${LARGE_SPECIMEN_RATIO} times the median specimen area; check that each is one specimen`;
  const onEdge = edgeSpecimens();
  if (onEdge.length) text += `. ${plural(onEdge.length, "specimen")} ${onEdge.length > 1 ? "touch" : "touches"} the image edge (${numbersText(onEdge)}); their outlines are cut off, so consider Remove specimens on the image edge`;
  say(text + ".");
}
function largeSpecimens() {
  if (S.specimens.length < 3) return [];
  const a = S.specimens.map((s) => s.mask.area).sort((p, q) => p - q), n = a.length, med = n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  return S.specimens.map((s, i) => [s.mask.area, i]).filter(([v]) => v > LARGE_SPECIMEN_RATIO * med).map(([, i]) => i);
}
const edgeSpecimens = () => S.specimens.map((s, i) => [touchesEdge(s.ring, S.image.width, S.image.height, EDGE_MARGIN_PX), i]).filter(([e]) => e).map(([, i]) => i);

// ---------- review ----------
function remember() { S.marked = new Set(); S.history.push({ specimens: S.specimens.slice(), points: S.points.map((p) => [...p]), scaleSource: S.scaleSource, edits: { ...S.edits }, sizeFilters: S.sizeFilters.slice() }); if (S.history.length > 50) S.history.shift(); }
function countEdit(kind, n = 1) { S.edits[kind] = (S.edits[kind] || 0) + n; }
$("undo").addEventListener("click", () => guard(() => {
  const last = S.history.pop(); if (!last) fail("Nothing to undo.");
  Object.assign(S, last); S.selected = null; S.mergeFirst = null; if (S.fixing) endFix(); rebuild(); renderTagCounts(); say(`Undid the last edit; ${plural(S.specimens.length, "specimen")} in the current review.`);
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
  remember(); S.specimens = S.specimens.filter((_, i) => !drop.has(i)); countEdit("removed_by_number", drop.size); S.selected = null;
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
for (const r of document.querySelectorAll("input[name=tool]")) r.addEventListener("change", () => {
  canvas.classList.toggle("precise", ["box", "scale"].includes(tool()));
  if (S.mergeFirst !== null) { S.mergeFirst = null; S.selected = null; rebuild(false); }
  if (S.fixing && tool() !== "fix") endFix();
  $("tag-panel").classList.toggle("hidden", tool() !== "tag");
  if (tool() === "tag") renderTagCounts();
});
canvas.addEventListener("mousedown", (e) => {
  if (S.fixing) { S.fixing.painting = true; paintAt(imagePoint(e), null); return; }
  if (S.image && tool() === "box" && !S.busy) { S.drag = { a: imagePoint(e), b: imagePoint(e) }; draw(); }
});
canvas.addEventListener("mousemove", (e) => {
  if (S.fixing) { const p = imagePoint(e); if (S.fixing.painting) paintAt(p, S.fixing.last); S.fixing.cursor = p; draw(); return; }
  if (S.drag) { S.drag.b = imagePoint(e); draw(); }
});
canvas.addEventListener("mouseleave", () => { if (S.fixing) { S.fixing.cursor = null; draw(); } });
window.addEventListener("mouseup", (e) => {
  if (S.fixing) { S.fixing.painting = false; S.fixing.last = null; return; }
  if (!S.drag) return;
  const { a } = S.drag, b = imagePoint(e); S.drag = null;
  guard(() => addWithBox(a, b));
});
canvas.addEventListener("click", (e) => {
  if (!S.image || S.busy || tool() === "box" || S.fixing) return;
  const [x, y] = imagePoint(e);
  if (x < -0.5 || y < -0.5 || x > S.image.width - 0.5 || y > S.image.height - 0.5) return;
  guard(() => onClick(tool(), x, y));
});
function onClick(mode, x, y) {
  if (mode === "zoom") return zoomAt(x, y);
  if (mode === "scale") return markScale(x, y);
  if (mode === "add") return addWithPoint(x, y); // also when detection found nothing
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
  if (mode === "merge") return mergeClick(i);
  if (mode === "split") return splitClick(i);
  if (mode === "fix") return startFix(i);
  if (mode === "tag") return tagClick(i);
  if (mode === "remove") {
    if (i === null) fail("Click inside the mask you want to remove.");
    remember(); S.specimens.splice(i, 1); S.selected = null; rebuild();
    say(`Removed specimen ${i + 1}; ${plural(S.specimens.length, "specimen")} in the current review.`);
  }
}
// "Add a missed specimen": SAM's outline of the specimen under one click (one_point_prompt).
async function addWithPoint(x, y) {
  const { width: W, height: H } = S.image, px = Math.round(x), py = Math.round(y);
  const covered = S.specimens.some(({ mask: m }) => px >= m.x && py >= m.y && px < m.x + m.w && py < m.y + m.h && m.data[(py - m.y) * m.w + px - m.x]);
  if (covered) fail("Click an unmasked specimen to add it.");
  if (!S.feats) fail("Detect specimens first: adding uses the image encoding made then.");
  S.busy = true; refreshButtons(); say("Outlining the specimen…"); await tick();
  const r = await call("point", { x, y, height: H, width: W }), m = r && r.mask;
  if (!m || m.area < 3) fail("SAM did not find a specimen at that point. Try the box tool instead.");
  if (!(px >= m.x && py >= m.y && px < m.x + m.w && py < m.y + m.h && m.data[(py - m.y) * m.w + px - m.x])) fail("SAM did not find a specimen containing that point.");
  remember(); S.specimens.push({ score: r.score, box: [m.x, m.y, m.x + m.w - 1, m.y + m.h - 1], mask: m, ring: traceRing(m) });
  S.selected = S.specimens.length - 1; rebuild();
  say(`${plural(S.specimens.length, "specimen")} in the current review. If SAM outlined only part of the specimen, click Undo and use Add a specimen with a box.`);
}
async function addWithBox(a, b) {
  const { width: W, height: H } = S.image;
  const box = [Math.max(0, Math.min(a[0], b[0])), Math.max(0, Math.min(a[1], b[1])), Math.min(W - 1, Math.max(a[0], b[0])), Math.min(H - 1, Math.max(a[1], b[1]))].map(Math.round);
  if (box[2] - box[0] < 4 || box[3] - box[1] < 4) { draw(); fail("Drag a box around the specimen (press, drag and release)."); }
  if (!S.feats) fail("Detect specimens first: the box tool uses the image encoding made then.");
  S.busy = true; refreshButtons(); say("Outlining the specimen in the box…"); await tick();
  const r = await call("box", { box, height: H, width: W });
  if (!r || r.mask.area < 3) fail("SAM found no specimen in that box. Try a slightly larger box.");
  remember(); S.specimens.push({ score: r.score, box, mask: r.mask, ring: traceRing(r.mask) });
  S.selected = S.specimens.length - 1; rebuild();
  say(`Added specimen ${S.specimens.length}; ${plural(S.specimens.length, "specimen")} in the current review.`);
}

// ---------- merge, split, fix, tag ----------
const anyTagged = () => S.specimens.some((s) => s.tag);
// Masks made from others keep the class of the first tagged one they came from.
const carryTag = (olds, piece) => { const tag = olds.map((s) => s.tag).find(Boolean); return tag ? { ...piece, tag } : piece; };
const specimen = (mask) => ({ score: null, box: [mask.x, mask.y, mask.x + mask.w - 1, mask.y + mask.h - 1], mask, ring: traceRing(mask) });
const listText = (numbers) => (numbers.length === 1 ? numbers[0] : numbers.slice(0, -1).join(", ") + " and " + numbers[numbers.length - 1]);

function mergeClick(i) {
  if (i === null) fail("Click inside a mask to merge it.");
  const first = S.mergeFirst;
  if (first === null || first === i) {
    if (first === i) { S.mergeFirst = S.selected = null; rebuild(false); say("Merge cancelled."); return; }
    S.mergeFirst = S.selected = i; rebuild(false); say(`Specimen ${i + 1} selected. Click the mask to merge into it.`); return;
  }
  const merged = mergeMasks(S.specimens[first].mask, S.specimens[i].mask);
  if (!merged) { S.mergeFirst = S.selected = null; rebuild(false); fail("Those masks are too far apart to merge. Use the brush to join them: choose Fix a mask (brush and eraser)."); }
  remember();
  const [keep, drop] = [Math.min(first, i), Math.max(first, i)];
  S.specimens[keep] = carryTag([S.specimens[first], S.specimens[i]], specimen(merged));
  S.specimens.splice(drop, 1); countEdit("merged");
  S.mergeFirst = null; S.selected = keep; rebuild();
  say(`Merged specimens ${first + 1} and ${i + 1} into specimen ${keep + 1}. ${plural(S.specimens.length, "specimen")} in the current review.`);
}

function splitClick(i) {
  if (i === null) fail("Click inside the mask you want to split.");
  const pieces = splitMask(S.specimens[i].mask);
  if (!pieces.length) fail(`No narrow neck found in specimen ${i + 1}, so it was not split. To cut it by hand, use Fix a mask (brush and eraser) and paint a red line where it should be cut.`);
  remember();
  const old = S.specimens[i];
  S.specimens[i] = carryTag([old], specimen(pieces[0]));
  for (const p of pieces.slice(1)) S.specimens.push(carryTag([old], specimen(p)));
  countEdit("split"); countEdit("split_off", pieces.length - 1);
  S.selected = null; rebuild();
  const n = S.specimens.length, numbers = pieces.slice(1).map((_, k) => String(n - pieces.length + 2 + k));
  say(`Split specimen ${i + 1} into ${pieces.length}; the new piece${numbers.length > 1 ? "s are" : " is"} specimen ${listText(numbers)}. ${plural(n, "specimen")} in the current review. If the cut is wrong, click Undo.`);
}

function startFix(i) {
  if (i === null) fail("Click inside the mask you want to fix.");
  const { width: W, height: H } = S.image, m = S.specimens[i].mask;
  const pad = Math.max(40, 0.4 * Math.max(m.w, m.h)), x0 = Math.max(0, Math.trunc(m.x - 0.5 - pad)), y0 = Math.max(0, Math.trunc(m.y - 0.5 - pad));
  const x1 = Math.min(W, Math.ceil(m.x + m.w - 0.5 + pad)), y1 = Math.min(H, Math.ceil(m.y + m.h - 0.5 + pad)), w = x1 - x0, h = y1 - y0;
  S.fixing = { index: i, mask: m, bounds: [x0, y0, x1, y1], add: new Uint8Array(w * h), cut: new Uint8Array(w * h), view: S.view, overlay: new OffscreenCanvas(w, h) };
  S.view = { x0, y0, x1, y1 }; S.selected = i;
  $("fix-panel").classList.remove("hidden"); canvas.classList.add("paint"); rebuild(false);
  say(`Specimen ${i + 1} is open for fixing. Paint green to add to the mask and red to cut it away, then click Apply fix.`);
}
function endFix() {
  if (!S.fixing) return;
  S.view = S.fixing.view; S.fixing = null;
  $("fix-panel").classList.add("hidden"); canvas.classList.remove("paint"); draw();
}
const brush = () => +$("brush").value;
$("brush").addEventListener("input", () => { $("brush-px").textContent = brush(); draw(); });
function paintAt([x, y], last) { // stamp the brush along the stroke from the last point
  const f = S.fixing, [x0, y0, x1, y1] = f.bounds, w = x1 - x0, h = y1 - y0, r = brush() / 2, add = document.querySelector("input[name=paint]:checked").value === "add";
  const [on, off] = add ? [f.add, f.cut] : [f.cut, f.add], from = last || [x, y], steps = Math.max(1, Math.ceil(Math.hypot(x - from[0], y - from[1]) / Math.max(0.5, r / 2)));
  for (let s = 0; s <= steps; s++) {
    const cx = from[0] + ((x - from[0]) * s) / steps - x0, cy = from[1] + ((y - from[1]) * s) / steps - y0;
    for (let py = Math.max(0, Math.floor(cy - r)); py <= Math.min(h - 1, Math.ceil(cy + r)); py++)
      for (let px = Math.max(0, Math.floor(cx - r)); px <= Math.min(w - 1, Math.ceil(cx + r)); px++)
        if ((px - cx) ** 2 + (py - cy) ** 2 <= Math.max(r * r, 0.25)) { on[py * w + px] = 1; off[py * w + px] = 0; }
  }
  f.last = [x, y];
  const img = new ImageData(w, h), d = img.data;
  for (let i = 0; i < w * h; i++) { const c = f.add[i] ? ADD_PAINT : f.cut[i] ? CUT_PAINT : null; if (c) { d[4 * i] = c[0]; d[4 * i + 1] = c[1]; d[4 * i + 2] = c[2]; d[4 * i + 3] = 150; } }
  f.overlay.getContext("2d").putImageData(img, 0, 0); draw();
}
$("fix-clear").addEventListener("click", () => { if (S.fixing) { S.fixing.add.fill(0); S.fixing.cut.fill(0); S.fixing.overlay.getContext("2d").clearRect(0, 0, S.fixing.overlay.width, S.fixing.overlay.height); draw(); } });
$("fix-cancel").addEventListener("click", () => { endFix(); say("Fix cancelled; the mask is unchanged."); });
$("fix-apply").addEventListener("click", () => guard(applyFix));
function applyFix() {
  const f = S.fixing; if (!f) fail("Choose Fix a mask (brush and eraser) and click a mask first.");
  const i = f.index;
  if (S.specimens[i]?.mask !== f.mask) { endFix(); fail("The masks changed since this one was opened. Click the mask again."); }
  if (!f.add.some(Boolean) && !f.cut.some(Boolean)) fail("Paint on the mask first: green adds to it, red cuts it away.");
  const [x0, y0, x1, y1] = f.bounds, w = x1 - x0, h = y1 - y0;
  const pieces = applyPaint(f.mask, { x: x0, y: y0, w, h, data: f.add }, { x: x0, y: y0, w, h, data: f.cut });
  if (!pieces.length) fail("That would remove the whole mask. Use Remove a mask instead.");
  remember();
  const old = S.specimens[i];
  S.specimens[i] = carryTag([old], specimen(pieces[0]));
  for (const p of pieces.slice(1)) S.specimens.push(carryTag([old], specimen(p)));
  countEdit("fixed"); if (pieces.length > 1) countEdit("split_off", pieces.length - 1);
  endFix(); S.selected = i; rebuild();
  const n = S.specimens.length, numbers = pieces.slice(1).map((_, k) => String(n - pieces.length + 2 + k));
  let text = `Updated specimen ${i + 1}.`;
  if (numbers.length === 1) text += ` The cut left 2 pieces, so the other one became specimen ${numbers[0]}.`;
  else if (numbers.length) text += ` The cut left ${pieces.length} pieces, so the others became specimens ${listText(numbers)}.`;
  say(`${text} ${plural(n, "specimen")} in the current review.`);
}

function classColor(name) { const k = S.classes.indexOf(name); return CLASS_COLORS[(k < 0 ? S.classes.length : k) % CLASS_COLORS.length]; }
function renderClasses() {
  if (!S.classes.includes(S.tagClass)) S.tagClass = S.classes[0];
  $("classes").innerHTML = S.classes.map((c) => { const [r, g, b] = classColor(c);
    return `<label><input type="radio" name="tag-class" value="${c.replace(/"/g, "&quot;")}"${c === S.tagClass ? " checked" : ""}><span class="swatch" style="background:rgb(${r},${g},${b})"></span>${c.replace(/</g, "&lt;")}</label>`; }).join("");
  for (const r of document.querySelectorAll("input[name=tag-class]")) r.addEventListener("change", () => { S.tagClass = r.value; });
}
function tagCountsText() {
  const tags = S.specimens.map((s) => s.tag || null), parts = S.classes.map((c) => [c, tags.filter((t) => t === c).length]).filter(([, n]) => n).map(([c, n]) => `${c} ${n}`);
  return `Tagged so far: ${parts.length ? parts.join(", ") : "none"}; ${tags.filter((t) => !t).length} untagged.`;
}
function renderTagCounts() { $("tag-counts").textContent = S.specimens.length ? tagCountsText() : ""; }
$("add-class").addEventListener("click", () => guard(() => {
  const name = $("new-class").value.trim(); if (!name) fail("Type a class name first.");
  const existing = S.classes.find((c) => c.toLowerCase() === name.toLowerCase());
  if (existing) { S.tagClass = existing; renderClasses(); say(`"${existing}" is already a class.`); return; }
  S.classes.push(name); S.tagClass = name; $("new-class").value = ""; renderClasses();
  say(`Added the class "${name}". Click masks to tag them.`);
}));
function tagClick(i) {
  const name = S.tagClass; if (!name) fail("Choose a class to tag with.");
  if (i === null) fail("Click inside a mask to tag it.");
  remember();
  const s = S.specimens[i];
  // A new object, so Undo brings the old tag back.
  if (s.tag === name) { const { tag, ...rest } = s; void tag; S.specimens[i] = rest; } else S.specimens[i] = { ...s, tag: name };
  S.selected = null; rebuild(); renderTagCounts();
  say(`Specimen ${i + 1} ${s.tag === name ? `is no longer tagged ${name}` : `tagged ${name}`}. ${tagCountsText()}`);
}

// ---------- filter by measurement (as the desktop app: specimens outside the range are outlined in red first) ----------
function filterValues() { // values of one table column, in the table's units, and the unit
  const column = $("filter-choice").value, kind = TABLE_COLUMNS.find(([c]) => c === column)[2], ppm = calibration();
  const f = ppm || kind === "ratio" ? 1 : kind === "area" ? 1e-6 : 1e-3;
  return { column, kind, values: rows().map((r) => r[column] * f), unit: { area: ppm ? "mm²" : "px²", length: ppm ? "mm" : "px", ratio: "" }[kind] };
}
const outsideRange = (values, lo, hi) => values.map((v, i) => [v, i]).filter(([v]) => (lo !== null && v < lo) || (hi !== null && v > hi)).map(([, i]) => i);
function previewFilter() {
  if (!S.specimens.length || !$("filter-choice").value) return;
  const lo = num("filter-low"), hi = num("filter-high");
  if (lo !== null && hi !== null && lo > hi) fail("The lower limit is above the upper limit.");
  const { values, unit } = filterValues(), outside = outsideRange(values, lo, hi), name = $("filter-choice").selectedOptions[0].textContent;
  S.marked = new Set(outside); rebuild(false);
  const bounds = `${name} from ${lo === null ? "–" : lo} to ${hi === null ? "–" : hi} ${unit}`.trim();
  say(outside.length ? `${plural(outside.length, "specimen")} outside ${bounds}, outlined in red: ${numbersText(outside)}. Click Remove specimens outside the range to delete them.` : `All ${values.length} specimens are within ${bounds}.`);
}
$("filter-choice").addEventListener("change", () => guard(() => {
  if (!S.specimens.length || !$("filter-choice").value) return;
  const { kind, values } = filterValues(), d = kind === "area" ? 5 : 4, step = 10 ** d, v = values.filter(Number.isFinite);
  // Round outwards, so the filled range keeps every specimen until it is narrowed.
  $("filter-low").value = String(+(Math.floor(Math.min(...v) * step) / step).toFixed(d)); $("filter-high").value = String(+(Math.ceil(Math.max(...v) * step) / step).toFixed(d));
  previewFilter();
}));
for (const id of ["filter-low", "filter-high"]) $(id).addEventListener("input", () => guard(previewFilter));
$("filter-apply").addEventListener("click", () => guard(() => {
  if (!S.specimens.length) fail("Detect specimens first.");
  if (!$("filter-choice").value) fail("Choose a measurement to filter by.");
  const lo = num("filter-low"), hi = num("filter-high");
  if (lo === null && hi === null) fail("Enter a lower limit, an upper limit, or both.");
  if (lo !== null && hi !== null && lo > hi) fail("The lower limit is above the upper limit.");
  const { column, values, unit } = filterValues(), outside = new Set(outsideRange(values, lo, hi)), name = $("filter-choice").selectedOptions[0].textContent;
  if (!outside.size) { S.marked = new Set(); rebuild(false); say(`No specimens are outside that range of ${name}.`); return; }
  remember(); S.specimens = S.specimens.filter((_, i) => !outside.has(i)); S.selected = null;
  S.sizeFilters.push({ measurement: column, min: lo, max: hi, unit, removed: outside.size }); rebuild();
  say(`Removed ${plural(outside.size, "specimen")} outside the range of ${name}; ${S.specimens.length} remain. Undo brings them back.`);
}));

$("remove-small").addEventListener("click", () => guard(() => {
  if (!S.specimens.length) fail("Detect specimens first.");
  const min = num("min-size"); if (!(min > 0)) fail("Enter a minimum size above 0 µm.");
  const ppm = calibration(); if (!ppm) fail("Set the scale first: mark the scale bar and enter its length, or enter a known calibration.");
  const small = new Set(rows().map((r, i) => [r.equivalent_diameter_mm * 1000, i]).filter(([d]) => d < min).map(([, i]) => i));
  if (!small.size) { say(`No specimens are smaller than ${min} µm (equivalent diameter).`); return; }
  remember(); S.specimens = S.specimens.filter((_, i) => !small.has(i)); S.selected = null;
  S.sizeFilters.push({ min_equivalent_diameter_um: min, removed: small.size }); rebuild();
  say(`Removed ${plural(small.size, "specimen")} smaller than ${min} µm (equivalent diameter); ${S.specimens.length} remain. Undo brings them back.`);
}));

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
function rows(ppm = calibration() || 1, meta = { image_id: "", sample_id: "", species: "", depth_ccsf: null, Age_Ma: null }) {
  const out = foramRows(S.specimens.map((s) => s.ring), ppm, meta, S.image.width, S.image.height);
  if (anyTagged()) out.forEach((r, i) => { r.class = S.specimens[i].tag || ""; });
  return out;
}
// The CSV's columns: a class column after foram_id once any specimen is tagged, as in the desktop app.
const csvColumns = () => (anyTagged() ? [...COLUMNS.slice(0, COLUMNS.indexOf("foram_id") + 1), "class", ...COLUMNS.slice(COLUMNS.indexOf("foram_id") + 1)] : COLUMNS);
function renderTable() {
  const table = $("table");
  if (!S.image || !S.specimens.length) { table.innerHTML = ""; $("table-note").textContent = ""; renderSummary(); return; }
  const ppm = calibration(), data = rows(), edge = new Set(edgeSpecimens());
  const unit = { area: ppm ? " (mm²)" : " (px²)", length: ppm ? " (mm)" : " (px)", ratio: "" };
  const tagged = anyTagged(), head = ["#", ...(tagged ? ["Class"] : []), ...(edge.size ? ["Edge"] : []), ...TABLE_COLUMNS.map(([, n, k]) => n + unit[k])];
  const fmt = (v, k) => (k === "ratio" ? v.toFixed(3) : ppm ? v.toFixed(k === "area" ? 5 : 4) : (k === "area" ? v / 1e6 : v / 1e3).toFixed(k === "area" ? 0 : 1));
  table.innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    data.map((r, i) => `<tr data-i="${i}"${i === S.selected ? ' class="sel"' : ""}><td>${i + 1}</td>${tagged ? `<td style="text-align:left">${(r.class || "").replace(/</g, "&lt;")}</td>` : ""}${edge.size ? `<td>${edge.has(i) ? "yes" : ""}</td>` : ""}${TABLE_COLUMNS.map(([c, , k]) => `<td>${fmt(r[c], k)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  $("table-note").textContent = ppm ? "" : "Sizes are in pixels until the scale is set.";
  renderSummary();
}
// ---------- summary and size distribution (as the desktop app's, for all specimens or one class) ----------
const ALL_SPECIMENS = "All specimens";
function renderSummary() {
  const table = $("summary"), pick = $("summary-group");
  if (!S.image || !S.specimens.length) { table.innerHTML = ""; $("histogram").removeAttribute("src"); $("summary-title").textContent = "Summary"; return; }
  const ppm = calibration(), data = rows(), tags = S.specimens.map((s) => s.tag || null);
  const present = S.classes.filter((c) => tags.includes(c)), groups = [ALL_SPECIMENS, ...present, ...(present.length && tags.includes(null) ? ["Untagged"] : [])];
  const group = groups.includes(pick.value) ? pick.value : ALL_SPECIMENS;
  pick.innerHTML = groups.map((g) => `<option${g === group ? " selected" : ""}>${g.replace(/</g, "&lt;")}</option>`).join("");
  const idx = data.map((_, i) => i).filter((i) => group === ALL_SPECIMENS || tags[i] === (group === "Untagged" ? null : group));
  const subset = idx.map((i) => data[i]), n = subset.length;
  $("summary-title").textContent = `Summary of ${plural(n, "specimen")}${group !== ALL_SPECIMENS ? ` (${group})` : ""}${ppm ? "" : " (pixels until the scale is set)"}`;
  // Mean, SD, median and 95th percentile of each column of the measurement table, rounded as on the desktop.
  const unit = { area: ppm ? " (mm²)" : " (px²)", length: ppm ? " (mm)" : " (px)", ratio: "" };
  const scaleOf = (k) => (ppm || k === "ratio" ? 1 : k === "area" ? 1e-6 : 1e-3);
  const body = TABLE_COLUMNS.map(([c, name, k]) => {
    const v = subset.map((r) => r[c] * scaleOf(k)).filter(Number.isFinite).sort((a, b) => a - b), d = k === "ratio" ? 3 : ppm ? (k === "area" ? 5 : 4) : 1;
    const mean = v.reduce((a, b) => a + b, 0) / v.length, sd = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : NaN;
    const q = (p) => { const pos = (v.length - 1) * p, lo = Math.floor(pos); return v[lo] + (v[Math.ceil(pos)] - v[lo]) * (pos - lo); };
    const f = (x) => (v.length && Number.isFinite(x) ? x.toFixed(d) : "");
    return `<tr><td>${name}${unit[k]}</td><td>${f(mean)}</td><td>${f(sd)}</td><td>${f(q(0.5))}</td><td>${f(q(0.95))}</td></tr>`;
  });
  table.innerHTML = "<thead><tr><th>Measurement</th><th>Mean</th><th>SD</th><th>Median</th><th>95th pct.</th></tr></thead><tbody>" + body.join("") + "</tbody>";
  // Size distribution: µm once calibrated, pixels before; the selected specimen marked when it is in the group.
  const column = $("hist-choice").value, factor = ppm ? 1000 : 1e-3, name = $("hist-choice").selectedOptions[0].textContent;
  const values = subset.map((r) => r[column] * factor), hi = idx.indexOf(S.selected);
  const job = (S.histJob = (S.histJob || 0) + 1);
  sizeHistogram(values, `${name} (${ppm ? "µm" : "px"})`, hi >= 0 ? values[hi] : null, [500, 360]).then((png) => {
    if (job !== S.histJob) return; // a newer one is on its way
    const old = $("histogram").src; $("histogram").src = URL.createObjectURL(new Blob([png], { type: "image/png" })); if (old.startsWith("blob:")) URL.revokeObjectURL(old);
  });
}
for (const id of ["summary-group", "hist-choice"]) $(id).addEventListener("change", renderSummary);

$("table").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) { S.selected = +tr.dataset.i; rebuild(false); } });

function exportSetup() { // calibration, metadata, file-safe sample name and the measurement rows
  if (!S.specimens.length) fail("Detect specimens and keep at least one before exporting.");
  const ppm = calibration();
  if (!ppm) fail(S.points.length === 2 ? "Enter the scale bar's printed length in µm (or a known calibration) before exporting." : "Mark both scale-bar endpoints or enter a known calibration before exporting.");
  const imageId = S.image.name.replace(/\.[^.]+$/, ""), sample = $("sample").value.trim() || imageId;
  const value = (id) => { const v = $(id).value.trim(); if (v === "") return null; const x = Number(v); return Number.isFinite(x) ? x : v; };
  const meta = { image_id: imageId, sample_id: sample, species: $("species").value.trim(), depth_ccsf: value("depth"), Age_Ma: value("age") };
  const safe = sample.replace(/[^\w.-]+/g, "_").replace(/^[._]+|[._]+$/g, "") || "sample";
  return { ppm, meta, safe, data: rows(ppm, meta) };
}
function download(bytes, name, type) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([bytes], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
// The measurements and the processing log, without the heavier ZIP.
async function exportCSV() {
  const { ppm, meta, safe, data } = exportSetup(), csv = toCSV(data, csvColumns());
  const log = await processingLog(ppm, meta, data.length, false);
  download(csv, `SEF_${safe}_foram_data.csv`, "text/csv");
  await new Promise((r) => setTimeout(r, 400)); // two downloads in a row: Chrome may ask once to allow them
  download(log, `SEF_${safe}_processing_log.json`, "application/json");
  say(`Saved SEF_${safe}_foram_data.csv and SEF_${safe}_processing_log.json: ${plural(S.specimens.length, "specimen")}, ${(ppm * 1e-6).toFixed(4)} px per µm. If only the CSV arrived, allow this site to download multiple files (the browser asks in the address bar).`);
  return { csv, log };
}

async function fileHash(file) {
  if (!S.hashes.has(file)) S.hashes.set(file, await sha256(new Uint8Array(await file.arrayBuffer())));
  return S.hashes.get(file);
}
function reviewCounts() { // as the desktop app's review_counts: masks are compared by identity
  const kept = S.specimens.filter((s) => S.initial.has(s.mask)).length;
  return { masks_after_segmentation: S.initial.size, kept_from_segmentation: kept, added_by_hand: S.specimens.length - kept, removed: S.initial.size - kept, exported: S.specimens.length };
}
async function processingLog(ppm, meta, n, cropsAndMasks = true) {
  const review = { ...reviewCounts(), size_filters: S.sizeFilters, mask_edits: { ...S.edits } };
  if (anyTagged()) {
    const tags = S.specimens.map((s) => s.tag || null), counts = {};
    for (const c of S.classes) { const k = tags.filter((t) => t === c).length; if (k) counts[c] = k; }
    review.classes = { defined: S.classes.slice(), counts, untagged: tags.filter((t) => !t).length };
  }
  const known = num("known");
  const calibrationLog = known && known > 0 ? { method: "known calibration" } : { method: "scale bar", scale_bar_endpoints_px: S.points.map((p) => [...p]),
    scale_bar_length_px: +barPx().toFixed(2), scale_bar_length_um: num("scale-um"), scale_bar_marked: S.scaleSource || "clicked" };
  Object.assign(calibrationLog, { pixels_per_meter: ppm, pixels_per_um: ppm * 1e-6 });
  const models = {};
  for (const [role, key] of [["unet", "unet"], ["sam_encoder", "enc"], ["sam_decoder", "dec"]])
    if (S.modelInfo && S.modelInfo[key]) models[role] = { ...S.modelInfo[key] };
  if (Object.keys(models).length) models.device = S.ep;
  const log = { log_format: LOG_FORMAT, created: new Date().toISOString().replace(/\.\d+Z$/, "+00:00"),
    software: { segmenteveryforam: APP_VERSION, onnxruntime_web: ORT_VERSION, browser: navigator.userAgent }, interface: "browser",
    image: { file: S.image.name, width: S.image.width, height: S.image.height, sha256: S.imageFile ? await fileHash(S.imageFile) : null },
    models: Object.keys(models).length ? models : null, segmentation: S.segmentation, review, calibration: calibrationLog,
    sample: meta, export: { crops_and_masks: cropsAndMasks, specimens: n } };
  for (const k of Object.keys(log)) if (log[k] === null) delete log[k];
  return JSON.stringify(log, null, 2) + "\n";
}
const stamp = (d) => d.toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "");

// The desktop app's ZIP: measurements, summary, figures, label mask, crops and masks with a manifest, processing log.
async function exportZip() {
  const { ppm, meta, safe, data } = exportSetup(), { rgb, rgba, width: W, height: H, name } = S.image, n = data.length;
  S.busy = true; refreshButtons(); say("Preparing the ZIP…"); await tick();
  const files = [{ name: "foram_data.csv", data: toCSV(data, csvColumns()) }, { name: "foram_summary.csv", data: summaryCSV(sampleSummary(data), pyFloat) }];
  files.push({ name: "size_distribution.png", data: await sizeHistogram(data.map((r) => r.max_feret_diameter_mm * 1000), "Max Feret diameter (µm)") });
  const masks = S.specimens.map((s) => s.mask), colors = S.specimens.map((s, i) => specimenColor(s, i));
  files.push({ name: "labelled_specimens.png", data: await labelledFigure(rgba, W, H, masks, colors, masks.map(labelPoint), `${meta.sample_id}: ${n} specimens, numbered by foram_id`) });
  if (S.detection) { const d = S.detection;
    files.push({ name: "segmentation_steps.png", data: await segmentationSteps(rgba, W, H, d.prob, d.edge, d.boxes, d.masks, d.dropped) }); }
  files.push({ name: `${meta.image_id}_labels.png`, data: await encodePNG(labelImage16(masks, W, H), W, H, 1, 16) });
  const now = new Date(), folder = `specimens/${name.replace(/\.[^.]+$/, "")}_${stamp(now)}_${crypto.randomUUID().replace(/-/g, "").slice(0, 8)}`;
  const field = (v) => { const t = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t; };
  const manifest = ["foram_id,sample_id,image_id,source_image,morphometrics_csv,crop_file,mask_file,x_min,y_min,x_max_exclusive,y_max_exclusive"];
  for (let i = 0; i < n; i++) {
    if (i % 10 === 0) { say(`Preparing the ZIP: specimen ${i + 1} of ${n}…`); await tick(); }
    const id = String(i + 1).padStart(4, "0"), b = cropBounds(masks[i], W, H), p = cropPair(rgb, W, masks[i], b);
    files.push({ name: `${folder}/foram_${id}.png`, data: await encodePNG(p.crop, p.w, p.h, 3) }, { name: `${folder}/foram_${id}_mask.png`, data: await encodePNG(p.mask, p.w, p.h, 1) });
    manifest.push([i + 1, meta.sample_id, meta.image_id, name, "foram_data.csv", `foram_${id}.png`, `foram_${id}_mask.png`, ...b].map(field).join(","));
  }
  files.push({ name: `${folder}/manifest.csv`, data: manifest.join("\n") + "\n" });
  files.push({ name: "processing_log.json", data: await processingLog(ppm, meta, n) });
  const zip = await makeZip(files, now);
  download(zip, `SEF_${safe}.zip`, "application/zip");
  say(`Saved SEF_${safe}.zip: measurements, summary statistics, crops, masks, figures and the processing log for ${plural(n, "specimen")}. Calibration: ${(ppm * 1e-6).toFixed(4)} px per µm.`);
  return { files, zip };
}
$("export-zip").addEventListener("click", () => guard(exportZip));
$("export").addEventListener("click", () => guard(exportCSV));

// ---------- drawing ----------
function rebuild(full = true) { // redraw the masks onto the full-size picture, then the view
  if (!S.image) return;
  const { width: W, height: H, rgba } = S.image;
  if (!S.base || S.base.width !== W || S.base.height !== H) S.base = new OffscreenCanvas(W, H);
  const out = new ImageData(new Uint8ClampedArray(rgba), W, H), d = out.data;
  S.specimens.forEach((s, n) => {
    const m = s.mask, marked = S.marked.has(n), [r, g, b] = n === S.selected ? SELECTED : specimenColor(s, n);
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
      if (!m.data[y * m.w + x]) continue;
      const edge = y === 0 || x === 0 || y === m.h - 1 || x === m.w - 1 || !m.data[(y - 1) * m.w + x] || !m.data[(y + 1) * m.w + x] || !m.data[y * m.w + x - 1] || !m.data[y * m.w + x + 1];
      const p = ((y + m.y) * W + x + m.x) * 4, a = edge ? 1 : n === S.selected ? (S.fixing ? 0.12 : 0.45) : 0.28; // see-through while painting
      if (marked) { // outside the filter's range: a red band 3 px wide inside the outline, visible at any zoom
        const near = (dx, dy) => { const X = x + dx, Y = y + dy; return X < 0 || Y < 0 || X >= m.w || Y >= m.h || !m.data[Y * m.w + X]; };
        if (edge || near(-2, 0) || near(2, 0) || near(0, -2) || near(0, 2) || near(-3, 0) || near(3, 0) || near(0, -3) || near(0, 3)) { d[p] = 255; d[p + 1] = 40; d[p + 2] = 40; continue; }
      }
      d[p] = d[p] * (1 - a) + r * a; d[p + 1] = d[p + 1] * (1 - a) + g * a; d[p + 2] = d[p + 2] * (1 - a) + b * a;
    }
  });
  S.base.getContext("2d").putImageData(out, 0, 0);
  S.centres = S.specimens.map(({ mask: m }) => { let sy = 0, sx = 0, k = 0; for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) { sy += y; sx += x; k++; } return [m.x + sx / k, m.y + sy / k]; });
  draw(); renderTable(); renderScale(); refreshButtons();
  $("count").textContent = S.specimens.length ? `${plural(S.specimens.length, "specimen")}` : "";
  void full;
}
// Review colours, or class colours once any specimen is tagged (untagged ones grey), as in the desktop app.
function specimenColor(s, n) { return anyTagged() ? (s.tag ? classColor(s.tag) : UNTAGGED_COLOR) : COLORS[n % COLORS.length]; }
function draw() {
  if (!S.image || !S.base) return;
  // Fit the view in the column and in about 80 % of the window's height, so the whole picture is on screen.
  const v = S.view, aspect = (v.y1 - v.y0) / (v.x1 - v.x0), dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(200, Math.min($("viewer").clientWidth, (window.innerHeight * 0.8) / aspect)), cssH = cssW * aspect;
  canvas.style.width = cssW + "px"; canvas.style.height = cssH + "px"; canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
  const g = canvas.getContext("2d"), k = canvas.width / (v.x1 - v.x0);
  g.imageSmoothingEnabled = k < 1;
  g.drawImage(S.base, v.x0, v.y0, v.x1 - v.x0, v.y1 - v.y0, 0, 0, canvas.width, canvas.height);
  // Compare with original: the photo without masks left of the handle, as the desktop app's before/after slider.
  const split = (+$("compare").value / 100) * canvas.width;
  if (split > 0 && S.original) {
    g.save(); g.beginPath(); g.rect(0, 0, split, canvas.height); g.clip();
    g.drawImage(S.original, v.x0, v.y0, v.x1 - v.x0, v.y1 - v.y0, 0, 0, canvas.width, canvas.height); g.restore();
  }
  const P = (x, y) => [(x + 0.5 - v.x0) * k, (y + 0.5 - v.y0) * k];
  g.font = `bold ${Math.round(13 * dpr)}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 3 * dpr; g.strokeStyle = "#000"; g.fillStyle = "#fff";
  (S.centres || []).forEach(([x, y], n) => { const [cx, cy] = P(x, y); if (cx < split) return; if (cx > -20 && cy > -20 && cx < canvas.width + 20 && cy < canvas.height + 20) { g.strokeText(String(n + 1), cx, cy); g.fillText(String(n + 1), cx, cy); } });
  if (S.points.length) {
    g.strokeStyle = "#ffd400"; g.fillStyle = "#ffd400"; g.lineWidth = 2 * dpr;
    const pts = S.points.map(([x, y]) => P(x, y));
    if (pts.length === 2) { g.beginPath(); g.moveTo(...pts[0]); g.lineTo(...pts[1]); g.stroke(); }
    for (const [x, y] of pts) { g.beginPath(); g.arc(x, y, 4 * dpr, 0, 2 * Math.PI); g.fill(); }
  }
  if (S.fixing) {
    const f = S.fixing, [x0, y0, x1, y1] = f.bounds, [ox, oy] = P(x0 - 0.5, y0 - 0.5);
    g.imageSmoothingEnabled = false; g.drawImage(f.overlay, ox, oy, (x1 - x0) * k, (y1 - y0) * k);
    if (f.cursor) { const [cx, cy] = P(...f.cursor); g.strokeStyle = "#fff"; g.lineWidth = 1.5 * dpr; g.beginPath(); g.arc(cx, cy, Math.max(2, (brush() / 2) * k), 0, 2 * Math.PI); g.stroke(); }
  }
  if (split > 0) { // the handle
    g.fillStyle = "#fff"; g.fillRect(split - dpr, 0, 2 * dpr, canvas.height);
    g.beginPath(); g.arc(split, canvas.height / 2, 9 * dpr, 0, 2 * Math.PI); g.fill();
    g.fillStyle = "#333"; g.font = `bold ${Math.round(11 * dpr)}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("‹›", split, canvas.height / 2);
  }
  if (S.drag) {
    const [ax, ay] = P(...S.drag.a), [bx, by] = P(...S.drag.b);
    g.strokeStyle = "#ffd400"; g.lineWidth = 2 * dpr; g.setLineDash([6 * dpr, 4 * dpr]); g.strokeRect(ax, ay, bx - ax, by - ay); g.setLineDash([]);
  }
}
window.addEventListener("resize", draw);
$("compare").addEventListener("input", draw);
function renderScale() {
  const px = barPx(), ppm = calibration();
  $("scale-info").textContent = (px ? `Scale bar: ${px.toFixed(1)} px (${S.scaleSource || "marked"}).` : "No scale bar marked.") +
    (ppm ? ` Calibration: ${(ppm * 1e-6).toFixed(4)} px per µm.` : "");
}
function refreshButtons() {
  $("detect").disabled = S.busy || !S.image;
  $("export").disabled = S.busy || !S.specimens.length;
  $("export-zip").disabled = S.busy || !S.specimens.length;
}
async function guard(fn) {
  try { await fn(); } catch (e) { if (!e.shown) { console.error(e); say("Something went wrong: " + (e && e.message ? e.message : e), "error"); } }
  finally { S.busy = false; refreshButtons(); }
}

// Hooks for automated tests: load outlines from a label image instead of detecting.
window.SEF = { state: S, rebuild, exportCSV, exportZip, onClick, addWithPoint, parseNumbers, maskAt, startFix, paintAt, applyFix, endFix,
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
    S.specimens = out; S.initialCount = out.length; S.initial = new Set(out.map((s) => s.mask)); S.detection = null; S.marked = new Set(); rebuild();
  } };
