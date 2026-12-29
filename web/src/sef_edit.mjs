// Editing masks: split touching specimens, merge two masks, apply brush strokes.
// Follows web_app.split_mask, merge_polygons and apply_fix, on pixel masks {x, y, w, h, data, area}.

export const SPLIT_DEPTH = 0.12, SPLIT_MIN_SIZE = 0.3, MIN_PIECE_FRACTION = 0.05;

// Exact Euclidean distance from each pixel to the nearest pixel where `on` is 0
// (scipy.ndimage.distance_transform_edt), by Felzenszwalb and Huttenlocher's two passes.
export function distanceTransform(on, w, h) {
  const INF = 1e20, f = new Float64Array(Math.max(w, h)), d = new Float64Array(Math.max(w, h));
  const v = new Int32Array(Math.max(w, h)), z = new Float64Array(Math.max(w, h) + 1);
  const grid = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) grid[i] = on[i] ? INF : 0;
  const pass = (n, get, set) => {
    for (let q = 0; q < n; q++) f[q] = get(q);
    let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) { k--; s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
      k++; v[k] = q; z[k] = s; z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; d[q] = (q - v[k]) ** 2 + f[v[k]]; }
    for (let q = 0; q < n; q++) set(q, d[q]);
  };
  for (let x = 0; x < w; x++) pass(h, (y) => grid[y * w + x], (y, val) => { grid[y * w + x] = val; });
  for (let y = 0; y < h; y++) pass(w, (x) => grid[y * w + x], (x, val) => { grid[y * w + x] = val; });
  for (let i = 0; i < w * h; i++) grid[i] = Math.sqrt(grid[i]);
  return grid;
}

// Greyscale reconstruction by dilation of `marker` under `mask`, 8-connected (skimage.morphology.reconstruction).
function reconstruct(marker, mask, w, h) {
  const r = Float64Array.from(marker);
  for (let i = 0; i < r.length; i++) if (r[i] > mask[i]) r[i] = mask[i];
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { // forward: neighbours above and to the left
      const i = y * w + x; let m = r[i];
      if (x > 0) m = Math.max(m, r[i - 1]);
      if (y > 0) { m = Math.max(m, r[i - w]); if (x > 0) m = Math.max(m, r[i - w - 1]); if (x < w - 1) m = Math.max(m, r[i - w + 1]); }
      m = Math.min(m, mask[i]); if (m > r[i]) { r[i] = m; changed = true; }
    }
    for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) { // backward: below and to the right
      const i = y * w + x; let m = r[i];
      if (x < w - 1) m = Math.max(m, r[i + 1]);
      if (y < h - 1) { m = Math.max(m, r[i + w]); if (x < w - 1) m = Math.max(m, r[i + w + 1]); if (x > 0) m = Math.max(m, r[i + w - 1]); }
      m = Math.min(m, mask[i]); if (m > r[i]) { r[i] = m; changed = true; }
    }
  }
  return r;
}

// Regional maxima at least h high (skimage.morphology.h_maxima for a float image).
export function hMaxima(img, w, h, depth) {
  let lo = Infinity, hi = -Infinity;
  for (const v of img) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const out = new Uint8Array(w * h);
  if (depth > hi - lo) return out;
  const shifted = new Float64Array(img.length);
  for (let i = 0; i < img.length; i++) shifted[i] = img[i] - depth - 2 * 1e-15 * Math.abs(img[i]); // 2 * np.finfo(float64).resolution * |image|
  const rec = reconstruct(shifted, img, w, h);
  for (let i = 0; i < img.length; i++) out[i] = img[i] - rec[i] >= depth ? 1 : 0;
  return out;
}

// 4-connected labels in raster order (scipy.ndimage.label).
function label4(on, w, h) {
  const lab = new Int32Array(w * h), stack = [];
  let n = 0;
  for (let i = 0; i < on.length; i++) {
    if (!on[i] || lab[i]) continue;
    n++; lab[i] = n; stack.push(i);
    while (stack.length) {
      const p = stack.pop(), y = (p / w) | 0, x = p - y * w;
      for (const q of [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1])
        if (q >= 0 && on[q] && !lab[q]) { lab[q] = n; stack.push(q); }
    }
  }
  return { lab, n };
}

// Marker watershed on `cost` inside `inside`, 4-connected, leaving a one-pixel dividing line (label 0)
// where two basins meet (skimage.segmentation.watershed(..., watershed_line=True)).
function watershed(cost, markers, inside, w, h) {
  const out = Int32Array.from(markers), heap = [];
  let age = 0;
  const push = (v, a, i) => { heap.push([v, a, i]); let c = heap.length - 1; while (c > 0) { const p = (c - 1) >> 1; if (less(heap[c], heap[p])) { [heap[c], heap[p]] = [heap[p], heap[c]]; c = p; } else break; } };
  const less = (a, b) => a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]);
  const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let c = 0; for (;;) { const l = 2 * c + 1, r = l + 1; let m = c; if (l < heap.length && less(heap[l], heap[m])) m = l; if (r < heap.length && less(heap[r], heap[m])) m = r; if (m === c) break; [heap[c], heap[m]] = [heap[m], heap[c]]; c = m; } } return top; };
  const nb = (i) => { const y = (i / w) | 0, x = i - y * w; return [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]; };
  const LINE = -1;
  for (let i = 0; i < out.length; i++) if (out[i] > 0) push(cost[i], 0, i);
  while (heap.length) {
    const [, , i] = pop();
    const own = out[i];
    if (own <= 0) continue;
    if (markers[i] === 0) { // a flooded pixel touching another basin becomes part of the line
      if (nb(i).some((q) => q >= 0 && out[q] > 0 && out[q] !== own)) { out[i] = LINE; continue; }
    }
    for (const q of nb(i)) if (q >= 0 && inside[q] && out[q] === 0) { out[q] = own; push(cost[q], ++age, q); }
  }
  for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0;
  return out;
}

function trimmed(win, on) { // a window mask -> the mask of its largest 4-connected part, trimmed to its pixels
  const { lab, n } = label4(on, win.w, win.h);
  if (!n) return null;
  const area = new Int32Array(n + 1);
  for (const v of lab) if (v) area[v]++;
  let best = 1; for (let k = 2; k <= n; k++) if (area[k] > area[best]) best = k;
  let x0 = win.w, y0 = win.h, x1 = -1, y1 = -1;
  for (let i = 0; i < lab.length; i++) if (lab[i] === best) { const y = (i / win.w) | 0, x = i - y * win.w; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = lab[(y + y0) * win.w + x + x0] === best ? 1 : 0;
  return { x: win.x + x0, y: win.y + y0, w, h, data, area: area[best] };
}

// All 4-connected parts of a window mask, largest first.
function parts(win, on) { // every 4-connected part, largest first
  const { lab, n } = label4(on, win.w, win.h), box = [];
  for (let k = 0; k <= n; k++) box.push([win.w, win.h, -1, -1, 0]);
  for (let i = 0; i < lab.length; i++) {
    const k = lab[i]; if (!k) continue;
    const y = (i / win.w) | 0, x = i - y * win.w, b = box[k];
    if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; b[4]++;
  }
  const out = [];
  for (let k = 1; k <= n; k++) {
    const [x0, y0, x1, y1, area] = box[k], w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = lab[(y + y0) * win.w + x + x0] === k ? 1 : 0;
    out.push({ x: win.x + x0, y: win.y + y0, w, h, data, area });
  }
  return out.sort((a, b) => b.area - a.area);
}

// The mask placed in a window padded by `pad` pixels.
function windowOf(m, pad) {
  const w = m.w + 2 * pad, h = m.h + 2 * pad, on = new Uint8Array(w * h);
  for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) on[(y + pad) * w + x + pad] = m.data[y * m.w + x];
  return { win: { x: m.x - pad, y: m.y - pad, w, h }, on };
}

// Split a mask covering touching specimens along the narrow necks between them.
// Returns the pieces, largest first, or [] when there is no clear neck.
export function splitMask(m) {
  const { win, on } = windowOf(m, 2), { w, h } = win;
  const dist = distanceTransform(on, w, h);
  let widest = 0; for (const v of dist) if (v > widest) widest = v;
  if (widest < 3) return [];
  const { lab: peaks, n } = label4(hMaxima(dist, w, h, SPLIT_DEPTH * widest), w, h);
  const heights = new Float64Array(n + 1);
  for (let i = 0; i < peaks.length; i++) if (peaks[i] && dist[i] > heights[peaks[i]]) heights[peaks[i]] = dist[i];
  const keep = []; for (let k = 1; k <= n; k++) if (heights[k] >= SPLIT_MIN_SIZE * widest) keep.push(k);
  if (keep.length < 2) return [];
  const keepSet = new Set(keep), markers = new Int32Array(peaks.length), cost = new Float64Array(dist.length);
  for (let i = 0; i < peaks.length; i++) { markers[i] = keepSet.has(peaks[i]) ? peaks[i] : 0; cost[i] = -dist[i]; }
  const basins = watershed(cost, markers, on, w, h);
  let pieces = [];
  for (const k of keep) {
    const one = new Uint8Array(basins.length); for (let i = 0; i < basins.length; i++) one[i] = basins[i] === k ? 1 : 0;
    const p = trimmed(win, one); if (p) pieces.push(p);
  }
  pieces.sort((a, b) => b.area - a.area);
  pieces = pieces.filter((p) => p.area >= MIN_PIECE_FRACTION * m.area);
  return pieces.length > 1 ? pieces : [];
}

// Join two masks into one, closing a gap of up to `maxGap` pixels: grow both by the gap, join, shrink back.
// Returns null when they are further apart than that.
export function mergeMasks(a, b, maxGap = 16) {
  const pad = maxGap + 2, x0 = Math.min(a.x, b.x) - pad, y0 = Math.min(a.y, b.y) - pad;
  const w = Math.max(a.x + a.w, b.x + b.w) + pad - x0, h = Math.max(a.y + a.h, b.y + b.h) + pad - y0;
  const win = { x: x0, y: y0, w, h }, union = new Uint8Array(w * h);
  for (const m of [a, b]) for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) union[(y + m.y - y0) * w + x + m.x - x0] = 1;
  const one = (on) => label4(on, w, h).n === 1;
  if (one(union)) return trimmed(win, union);
  const outside = new Uint8Array(w * h); for (let i = 0; i < union.length; i++) outside[i] = union[i] ? 0 : 1;
  const toMask = distanceTransform(outside, w, h); // distance from each pixel to the masks
  for (let gap = 1; gap <= maxGap; gap *= 2) {
    const grown = new Uint8Array(w * h); for (let i = 0; i < grown.length; i++) grown[i] = toMask[i] <= gap ? 1 : 0;
    const toEdge = distanceTransform(grown, w, h); // shrink back: keep pixels more than `gap` inside the grown shape
    const closed = new Uint8Array(w * h); for (let i = 0; i < closed.length; i++) closed[i] = toEdge[i] > gap || union[i] ? 1 : 0;
    if (one(closed)) return trimmed(win, closed);
  }
  return null;
}

// Brush strokes on a mask: `add` and `cut` are window masks {x, y, w, h, data}. Returns the pieces, largest first,
// without crumbs under MIN_PIECE_FRACTION of the largest; [] when nothing is left.
export function applyPaint(m, add, cut) {
  const x0 = Math.min(m.x, add.x), y0 = Math.min(m.y, add.y);
  const w = Math.max(m.x + m.w, add.x + add.w) - x0, h = Math.max(m.y + m.h, add.y + add.h) - y0;
  const on = new Uint8Array(w * h);
  for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) on[(y + m.y - y0) * w + x + m.x - x0] = 1;
  for (const [src, val] of [[add, 1], [cut, 0]]) for (let y = 0; y < src.h; y++) for (let x = 0; x < src.w; x++) {
    if (!src.data[y * src.w + x]) continue;
    const X = x + src.x - x0, Y = y + src.y - y0; if (X >= 0 && Y >= 0 && X < w && Y < h) on[Y * w + X] = val;
  }
  const pieces = parts({ x: x0, y: y0, w, h }, on);
  return pieces.filter((p) => p.area >= MIN_PIECE_FRACTION * (pieces[0]?.area || 0));
}

// A point well inside the mask (the pixel furthest from its edge), for writing the specimen's number.
export function labelPoint(m) {
  const { win, on } = windowOf(m, 1), dist = distanceTransform(on, win.w, win.h);
  let best = 0; for (let i = 1; i < dist.length; i++) if (dist[i] > dist[best]) best = i;
  return [win.x + (best % win.w), win.y + ((best / win.w) | 0)];
}
