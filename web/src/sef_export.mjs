// The export: summary statistics (summarize_foram_morphometrics), PNG and ZIP files, and figures.

const METRICS = ["area_mm2", "perimeter_mm", "major_diameter_mm", "minor_diameter_mm", "equivalent_diameter_mm",
  "aspect_ratio", "elongation", "roundness", "circularity", "perimeter_area_ratio", "max_feret_diameter_mm", "min_feret_diameter_mm"];

function quantile(sorted, q) { // pandas' default linear interpolation
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// One row per group (all rows when groupBy is null) with counts and the statistics of each metric.
export function summarize(rows, groupBy = null) {
  const groups = new Map();
  if (!groupBy) groups.set(null, rows);
  else for (const r of rows) { const k = r[groupBy]; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); } // first-seen order, like sort=False
  const out = [];
  for (const [key, group] of groups) {
    const row = {};
    if (groupBy) row[groupBy] = key;
    row.n_specimens = group.length;
    row.image_ids = [...new Set(group.map((r) => r.image_id).filter((v) => v !== null && v !== undefined).map(String))].sort().join(",");
    for (const m of METRICS) {
      const v = group.map((r) => r[m]).filter((x) => Number.isFinite(x));
      if (!v.length) { for (const s of ["mean", "median", "std", "p25", "p75", "p95", "iqr"]) row[`${s}_${m}`] = NaN; continue; }
      const sorted = v.slice().sort((a, b) => a - b), n = v.length, mean = v.reduce((a, b) => a + b, 0) / n;
      row[`mean_${m}`] = mean;
      row[`median_${m}`] = quantile(sorted, 0.5);
      row[`std_${m}`] = n > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : NaN;
      const p25 = quantile(sorted, 0.25), p75 = quantile(sorted, 0.75);
      row[`p25_${m}`] = p25; row[`p75_${m}`] = p75; row[`p95_${m}`] = quantile(sorted, 0.95); row[`iqr_${m}`] = p75 - p25;
    }
    out.push(row);
  }
  return out;
}

export const summaryColumns = (rows) => Object.keys(rows[0] || {});

// ---------- PNG ----------
const CRC_TABLE = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
export function crc32(bytes, crc = 0) { let c = crc ^ 0xffffffff; for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }

async function compress(bytes, format) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream(format));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// PNG of a greyscale (channels 1) or RGB (channels 3) image; depth 8 or 16 (16 for greyscale only, big-endian).
export async function encodePNG(pixels, width, height, channels, depth = 8) {
  const bpp = channels * (depth / 8), stride = width * bpp, raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    const o = y * (stride + 1) + 1;
    if (depth === 8) raw.set(pixels.subarray(y * stride, (y + 1) * stride), o);
    else for (let x = 0; x < width; x++) { const v = pixels[y * width + x]; raw[o + 2 * x] = v >> 8; raw[o + 2 * x + 1] = v & 255; }
  }
  const idat = await compress(raw, "deflate");
  const chunk = (type, data) => {
    const out = new Uint8Array(12 + data.length), dv = new DataView(out.buffer);
    dv.setUint32(0, data.length); for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8); dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length))); return out;
  };
  const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width); dv.setUint32(4, height); ihdr[8] = depth; ihdr[9] = channels === 3 ? 2 : 0;
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", idat), chunk("IEND", new Uint8Array())];
  return concat(parts);
}

function concat(parts) { const n = parts.reduce((a, p) => a + p.length, 0), out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out; }

// ---------- ZIP ----------
// files: [{name, data: Uint8Array | string}]. Deflated entries, UTF-8 names, local time stamps.
export async function makeZip(files, date = new Date()) {
  const enc = new TextEncoder(), local = [], central = [];
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = ((date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  let offset = 0;
  for (const f of files) {
    const data = typeof f.data === "string" ? enc.encode(f.data) : f.data, name = enc.encode(f.name);
    const packed = await compress(data, "deflate-raw"), crc = crc32(data);
    const head = new Uint8Array(30 + name.length), h = new DataView(head.buffer);
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, 8, true);
    h.setUint16(10, time, true); h.setUint16(12, day, true); h.setUint32(14, crc, true);
    h.setUint32(18, packed.length, true); h.setUint32(22, data.length, true); h.setUint16(26, name.length, true); head.set(name, 30);
    const cd = new Uint8Array(46 + name.length), c = new DataView(cd.buffer);
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true); c.setUint16(10, 8, true);
    c.setUint16(12, time, true); c.setUint16(14, day, true); c.setUint32(16, crc, true); c.setUint32(20, packed.length, true);
    c.setUint32(24, data.length, true); c.setUint16(28, name.length, true); c.setUint32(42, offset, true); cd.set(name, 46);
    local.push(head, packed); central.push(cd); offset += head.length + packed.length;
  }
  const cdSize = central.reduce((a, p) => a + p.length, 0), end = new Uint8Array(22), e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true);
  e.setUint32(12, cdSize, true); e.setUint32(16, offset, true);
  return concat([...local, ...central, end]);
}

// ---------- figures ----------
const pngBytes = async (c) => new Uint8Array(await (await c.convertToBlob({ type: "image/png" })).arrayBuffer());

// The image with the masks shaded and each specimen numbered by foram_id, under a title (labelled_specimens.png).
// masks: [{x, y, w, h, data}], colors: [[r, g, b]], points: [[x, y]] inside each mask.
export async function labelledFigure(rgba, width, height, masks, colors, points, title) {
  const out = new Uint8ClampedArray(rgba);
  masks.forEach((m, n) => {
    const [r, g, b] = colors[n];
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
      if (!m.data[y * m.w + x]) continue;
      const edge = y === 0 || x === 0 || y === m.h - 1 || x === m.w - 1 || !m.data[(y - 1) * m.w + x] || !m.data[(y + 1) * m.w + x] || !m.data[y * m.w + x - 1] || !m.data[y * m.w + x + 1];
      const p = ((y + m.y) * width + x + m.x) * 4, a = edge ? 0.9 : 0.35;
      out[p] = out[p] * (1 - a) + r * a; out[p + 1] = out[p + 1] * (1 - a) + g * a; out[p + 2] = out[p + 2] * (1 - a) + b * a;
    }
  });
  const scale = Math.min(1, 2400 / width), W = Math.round(width * scale), H = Math.round(height * scale), top = Math.max(36, Math.round(W / 40));
  const img = new OffscreenCanvas(width, height); img.getContext("2d").putImageData(new ImageData(out, width, height), 0, 0);
  const c = new OffscreenCanvas(W, H + top), g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H + top); g.drawImage(img, 0, top, W, H);
  g.fillStyle = "#111"; g.font = `${Math.round(top * 0.45)}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(title, W / 2, top / 2);
  // Numbers about a third of a typical specimen's width, as in the desktop app (6 to 18 pt at 12 inches wide).
  const sizes = masks.map((m) => Math.sqrt(m.area)).sort((p, q) => p - q), typical = sizes.length ? sizes[(sizes.length - 1) >> 1] : 50;
  const font = Math.max(W / 864 * 6 * 200 / 72, Math.min(W / 864 * 18 * 200 / 72, typical * scale / 3));
  g.font = `bold ${Math.round(font)}px system-ui, sans-serif`; g.lineJoin = "round"; g.lineWidth = Math.max(2, font / 5);
  points.forEach(([x, y], n) => { const X = (x + 0.5) * scale, Y = (y + 0.5) * scale + top; g.strokeStyle = "#000"; g.strokeText(String(n + 1), X, Y); g.fillStyle = "#fff"; g.fillText(String(n + 1), X, Y); });
  return pngBytes(c);
}

// numpy.histogram_bin_edges(values, "auto"), with at most 30 bins as in the desktop app.
export function histogramEdges(values) {
  const v = values.slice().sort((a, b) => a - b), n = v.length, lo = v[0], hi = v[n - 1];
  const even = (k) => Array.from({ length: k + 1 }, (_, i) => lo + ((hi - lo) * i) / k);
  if (hi === lo) return [lo - 0.5, lo + 0.5];
  const sturges = (hi - lo) / (Math.log2(n) + 1), fd = 2 * (quantile(v, 0.75) - quantile(v, 0.25)) * n ** (-1 / 3);
  const width = fd > 0 ? Math.min(fd, sturges) : sturges, k = Math.max(1, Math.ceil((hi - lo) / width));
  return even(k + 1 > 31 ? 30 : k);
}

// The size distribution as in the desktop app: histogram, median (dashed) and 95th percentile (dotted) (size_distribution.png).
// size: the figure in CSS pixels before the 2x scale (the ZIP's is the desktop's 5 x 3.4 inches at 150 dpi).
export async function sizeHistogram(values, label, highlight = null, size = [750, 510]) {
  const v = values.filter(Number.isFinite), s = 2, W = size[0] * s, H = size[1] * s;
  const c = new OffscreenCanvas(W, H), g = c.getContext("2d"), L = 70 * s, R = 20 * s, T = 34 * s, B = 52 * s;
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  g.fillStyle = "#222"; g.textAlign = "center"; g.font = `${13 * s}px system-ui, sans-serif`;
  g.fillText(`${v.length} specimens`, (L + W - R) / 2, 20 * s);
  g.font = `${12 * s}px system-ui, sans-serif`; g.fillText(label, (L + W - R) / 2, H - 12 * s);
  g.save(); g.translate(18 * s, (T + H - B) / 2); g.rotate(-Math.PI / 2); g.fillText("Number of specimens", 0, 0); g.restore();
  if (!v.length) return pngBytes(c);
  const edges = histogramEdges(v), k = edges.length - 1, counts = new Array(k).fill(0), lo = edges[0], hi = edges[k];
  for (const x of v) { let i = Math.floor(((x - lo) / (hi - lo)) * k); if (i >= k) i = k - 1; while (i > 0 && x < edges[i]) i--; while (i < k - 1 && x >= edges[i + 1]) i++; counts[i]++; }
  const top = Math.max(...counts), pad = (hi - lo) * 0.05, X = (x) => L + ((x - lo + pad) / (hi - lo + 2 * pad)) * (W - L - R), Y = (n) => H - B - (n / (top * 1.05)) * (H - T - B);
  g.fillStyle = "#3cb4a0"; g.strokeStyle = "#fff"; g.lineWidth = 1.6;
  counts.forEach((n, i) => { if (n) { g.fillRect(X(edges[i]), Y(n), X(edges[i + 1]) - X(edges[i]), H - B - Y(n)); g.strokeRect(X(edges[i]), Y(n), X(edges[i + 1]) - X(edges[i]), H - B - Y(n)); } });
  const sorted = v.slice().sort((a, b) => a - b), median = quantile(sorted, 0.5), p95 = quantile(sorted, 0.95);
  g.strokeStyle = "#404040"; g.lineWidth = 1.2 * s;
  for (const [x, dash] of [[median, [6 * s, 4 * s]], [p95, [1.5 * s, 3 * s]]]) { g.setLineDash(dash); g.beginPath(); g.moveTo(X(x), T); g.lineTo(X(x), H - B); g.stroke(); }
  g.setLineDash([]); g.strokeStyle = "#333"; g.lineWidth = 1 * s; g.beginPath(); g.moveTo(L, T); g.lineTo(L, H - B); g.lineTo(W - R, H - B); g.stroke();
  g.fillStyle = "#222"; g.font = `${10 * s}px system-ui, sans-serif`; g.textBaseline = "top";
  const step = niceStep((hi - lo) / 5); for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) { g.fillText(fmtTick(t, step), X(t), H - B + 5 * s); g.beginPath(); g.moveTo(X(t), H - B); g.lineTo(X(t), H - B + 4 * s); g.stroke(); }
  g.textAlign = "right"; g.textBaseline = "middle"; const ystep = Math.max(1, niceStep(top / 5));
  for (let n = 0; n <= top; n += ystep) { g.fillText(String(n), L - 7 * s, Y(n)); g.beginPath(); g.moveTo(L - 4 * s, Y(n)); g.lineTo(L, Y(n)); g.stroke(); }
  g.textAlign = "left"; g.font = `${10 * s}px system-ui, sans-serif`;
  const key = [[`median ${sig4(median)}`, [6 * s, 4 * s], "#404040", 1.2], [`95th percentile ${sig4(p95)}`, [1.5 * s, 3 * s], "#404040", 1.2]];
  if (Number.isFinite(highlight)) { // the selected specimen, in the review's highlight colour
    g.setLineDash([]); g.strokeStyle = "#ffd900"; g.lineWidth = 2.5 * s; g.beginPath(); g.moveTo(X(highlight), T); g.lineTo(X(highlight), H - B); g.stroke();
    key.push([`selected ${sig4(highlight)}`, [], "#ffd900", 2.5]);
  }
  g.fillStyle = "rgba(255,255,255,0.85)"; g.fillRect(W - R - 182 * s, T + 1 * s, 180 * s, key.length * 16 * s + 3 * s); g.fillStyle = "#222";
  key.forEach(([text, dash, color, width], i) => { const y = T + 10 * s + i * 16 * s, x = W - R - 175 * s; g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = width * s; g.beginPath(); g.moveTo(x, y); g.lineTo(x + 26 * s, y); g.stroke(); g.setLineDash([]); g.fillText(text, x + 32 * s, y); });
  return pngBytes(c);
}
const niceStep = (raw) => { const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; };
const fmtTick = (t, step) => (step >= 1 ? String(Math.round(t)) : t.toFixed(Math.max(0, -Math.floor(Math.log10(step)))));
const sig4 = (x) => String(Number(x.toPrecision(4)));

// The three automatic steps side by side, as the desktop app's plot_segmentation_steps (segmentation_steps.png):
// A. U-Net interior and boundary probabilities, B. the box prompts, C. the masks SAM returned (after the nested rule).
const TAB20 = [[31,119,180],[174,199,232],[255,127,14],[255,187,120],[44,160,44],[152,223,138],[214,39,40],[255,152,150],[148,103,189],[197,176,213],
  [140,86,75],[196,156,148],[227,119,194],[247,182,210],[127,127,127],[199,199,199],[188,189,34],[219,219,141],[23,190,207],[158,218,229]];
export async function segmentationSteps(rgba, width, height, interior, boundary, boxes, masks, dropped) {
  const panelW = 1000, scale = panelW / width, panelH = Math.round(height * scale), gap = 20, top = 46, bottom = 46;
  const c = new OffscreenCanvas(3 * panelW + 2 * gap, panelH + top + bottom), g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
  const panel = (k, pixels, title) => {
    const img = new OffscreenCanvas(width, height); img.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
    const x = k * (panelW + gap); g.imageSmoothingEnabled = true; g.drawImage(img, x, top, panelW, panelH);
    g.fillStyle = "#111"; g.font = "26px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(title, x + panelW / 2, top / 2);
    return x;
  };
  const blend = (out, p, [r, gg, b], a) => { out[p] = out[p] * (1 - a) + r * a; out[p + 1] = out[p + 1] * (1 - a) + gg * a; out[p + 2] = out[p + 2] * (1 - a) + b * a; };
  // A
  const A = new Uint8ClampedArray(rgba);
  for (let i = 0; i < width * height; i++) {
    const pi = interior[i], pb = boundary[i];
    if (pb >= pi) blend(A, 4 * i, [255, 217, 0], 0.8 * pb); else blend(A, 4 * i, [0, 191, 166], 0.55 * pi);
  }
  panel(0, A, "A. U-Net prediction");
  g.font = "22px system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "left";
  [[[0, 191, 166], "Interior"], [[255, 217, 0], "Boundary"]].forEach(([[r, gg, b], name], i) => {
    const x = panelW / 2 - 130 + i * 150, y = top + panelH + bottom / 2;
    g.fillStyle = `rgb(${r},${gg},${b})`; g.fillRect(x, y - 9, 30, 18); g.fillStyle = "#222"; g.fillText(name, x + 40, y);
  });
  // B
  const xB = panel(1, new Uint8ClampedArray(rgba), `B. ${boxes.length} box prompts for SAM`);
  g.strokeStyle = "cyan"; g.lineWidth = 1.5;
  for (const [x0, y0, x1, y1] of boxes) g.strokeRect(xB + (x0 + 0.5) * scale, top + (y0 + 0.5) * scale, (x1 - x0) * scale, (y1 - y0) * scale);
  // C
  const C = new Uint8ClampedArray(rgba);
  masks.forEach((m, n) => { const col = TAB20[n % 20];
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) blend(C, ((y + m.y) * width + x + m.x) * 4, col, 0.45); });
  panel(2, C, `C. ${masks.length} SAM masks${dropped ? ` (${dropped} nested mask${dropped !== 1 ? "s" : ""} dropped)` : ""}`);
  return pngBytes(c);
}

// ---------- specimen crops ----------
// Crop bounds as the desktop app's export_specimens: the outline's bounds widened by `padding` pixels,
// with exclusive right and bottom edges, inside the image.
export function cropBounds(m, width, height, padding = 12) {
  return [Math.max(0, m.x - 1 - padding), Math.max(0, m.y - 1 - padding), Math.min(width, m.x + m.w + padding + 1), Math.min(height, m.y + m.h + padding + 1)];
}

// The crop of the RGB image and its mask (255 inside) for one specimen.
export function cropPair(rgb, width, m, [x0, y0, x1, y1]) {
  const w = x1 - x0, h = y1 - y0, crop = new Uint8Array(w * h * 3), mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) crop.set(rgb.subarray(((y + y0) * width + x0) * 3, ((y + y0) * width + x1) * 3), y * w * 3);
  for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) { const X = m.x + x - x0, Y = m.y + y - y0; if (X >= 0 && Y >= 0 && X < w && Y < h) mask[Y * w + X] = 255; }
  return { w, h, crop, mask };
}

// The whole-image label mask: pixel value = foram_id, later specimens drawn over earlier ones.
export function labelImage16(masks, width, height) {
  const out = new Uint16Array(width * height);
  masks.forEach((m, n) => { for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) out[(y + m.y) * width + x + m.x] = n + 1; });
  return out;
}

export async function sha256(bytes) {
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// foram_summary.csv as pandas writes it: counts as integers, names as text, statistics as Python floats.
export function summaryCSV(rows, pyFloat) {
  const columns = summaryColumns(rows), text = new Set(["class", "image_ids"]);
  const field = (v) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const lines = [columns.join(",")];
  for (const r of rows) lines.push(columns.map((c) => (c === "n_specimens" ? String(r[c]) : text.has(c) ? field(String(r[c] ?? "")) : pyFloat(r[c]))).join(","));
  return lines.join("\n") + "\n";
}

// The all-specimens row, then one row per class when any specimen is tagged (as the desktop app does).
export function sampleSummary(rows) {
  const all = summarize(rows);
  if (!rows.some((r) => r.class)) return all;
  return [{ class: "all specimens", ...all[0] }, ...summarize(rows, "class")];
}
