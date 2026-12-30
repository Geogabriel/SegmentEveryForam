// SEF detection in JavaScript, following segmenteveryforam.predict_with_box_prompts.
// Pure functions: the caller passes ONNX Runtime's `ort` and the three sessions.

const TILE = 256, HALF = 128;

function hanning(n) {
  const h = new Float64Array(n);
  for (let i = 0; i < n; i++) h[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return h;
}

// Every tile predict_image sends to the U-Net, in the same order, with its blending weight.
export function unetTiles(height, width) {
  const padRows = TILE - (height % TILE), padCols = TILE - (width % TILE);
  const r = (height + padRows) / TILE, c = (width + padCols) / TILE;
  const tiles = [];
  for (const [offset, count] of [[0, c + 1], [HALF, c]]) {
    for (let i = 0; i < count; i++)
      for (let j = 1; j < 2 * r - 2; j++) tiles.push({ y: j * HALF, x: i * TILE + offset, w: "full" });
    for (const [y, w] of [[0, "up"], [(2 * r - 2) * HALF, "down"]])
      for (let i = 0; i < count; i++) tiles.push({ y, x: i * TILE + offset, w });
  }
  return { tiles, paddedHeight: r * TILE, paddedWidth: c * TILE + 2 * HALF };
}

function weights() {
  const h = hanning(TILE), full = new Float64Array(TILE * TILE), up = new Float64Array(TILE * TILE), down = new Float64Array(TILE * TILE);
  for (let i = 0; i < TILE; i++)
    for (let j = 0; j < TILE; j++) {
      const w = h[i] * h[j];
      full[i * TILE + j] = w;
      up[i * TILE + j] = i < HALF ? h[j] : w;
      down[i * TILE + j] = i >= HALF ? h[j] : w;
    }
  return { full, up, down };
}

// U-Net probability of the "specimen interior" class (channel 1), H x W, as predict_image blends it.
// rgb: Uint8ClampedArray or Uint8Array, H*W*3 (RGB, row-major).
export async function unetInterior(ort, session, rgb, height, width, { batch = 8, progress } = {}) {
  const { tiles, paddedHeight: PH, paddedWidth: PW } = unetTiles(height, width);
  const W = weights(), acc = new Float64Array(PH * PW), accEdge = new Float64Array(PH * PW);
  const inputName = session.inputNames[0];
  for (let start = 0; start < tiles.length; start += batch) {
    const chunk = tiles.slice(start, start + batch);
    const data = new Float32Array(chunk.length * TILE * TILE * 3);
    chunk.forEach((t, b) => {
      for (let i = 0; i < TILE; i++) {
        const y = t.y + i; // padded row; image rows are 0..height-1
        for (let j = 0; j < TILE; j++) {
          const x = t.x + j - HALF; // padded column minus the left half-tile of zeros
          if (y < height && x >= 0 && x < width) {
            const s = (y * width + x) * 3, d = ((b * TILE + i) * TILE + j) * 3;
            data[d] = rgb[s] / 255; data[d + 1] = rgb[s + 1] / 255; data[d + 2] = rgb[s + 2] / 255;
          }
        }
      }
    });
    const out = await session.run({ [inputName]: new ort.Tensor("float32", data, [chunk.length, TILE, TILE, 3]) });
    const logits = out[session.outputNames[0]].data;
    chunk.forEach((t, b) => {
      const w = W[t.w];
      for (let i = 0; i < TILE; i++)
        for (let j = 0; j < TILE; j++) {
          const p = ((b * TILE + i) * TILE + j) * 3;
          const a = logits[p], c1 = logits[p + 1], c2 = logits[p + 2], m = Math.max(a, c1, c2);
          const e0 = Math.exp(a - m), e1 = Math.exp(c1 - m), e2 = Math.exp(c2 - m);
          acc[(t.y + i) * PW + t.x + j] += (e1 / (e0 + e1 + e2)) * w[i * TILE + j];
          accEdge[(t.y + i) * PW + t.x + j] += (e2 / (e0 + e1 + e2)) * w[i * TILE + j];
        }
    });
    if (progress) await progress(Math.min(start + batch, tiles.length), tiles.length);
  }
  // prob: the interior class (detection uses it); edge: the boundary class, for the segmentation-steps figure.
  const prob = new Float32Array(height * width), edge = new Float32Array(height * width);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) { prob[y * width + x] = acc[y * PW + x + HALF]; edge[y * width + x] = accEdge[y * PW + x + HALF]; }
  return { prob, edge, tiles: tiles.length };
}

// 4-connected components of mask, labelled in raster order like skimage.measure.label.
export function components(mask, height, width) {
  const labels = new Int32Array(height * width), regions = [], stack = new Int32Array(height * width);
  let next = 0;
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    next++;
    let top = 0, area = 0, y0 = height, x0 = width, y1 = -1, x1 = -1;
    stack[top++] = start; labels[start] = next;
    while (top) {
      const p = stack[--top], y = (p / width) | 0, x = p - y * width;
      area++;
      if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x;
      const nb = [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, y > 0 ? p - width : -1, y < height - 1 ? p + width : -1];
      for (const q of nb) if (q >= 0 && mask[q] && !labels[q]) { labels[q] = next; stack[top++] = q; }
    }
    regions.push({ label: next, area, bbox: [y0, x0, y1 + 1, x1 + 1] }); // skimage bbox: min_row, min_col, max_row+1, max_col+1
  }
  return { labels, regions };
}

// Prompt boxes [x0, y0, x1, y1] as predict_with_box_prompts makes them.
export function promptBoxes(prob, height, width, { minGrainArea = 50, padding = 4 } = {}) {
  const mask = new Uint8Array(prob.length);
  for (let i = 0; i < prob.length; i++) mask[i] = prob[i] >= 0.5 ? 1 : 0;
  return components(mask, height, width).regions
    .filter((r) => r.area >= minGrainArea)
    .map(({ bbox: [y0, x0, y1, x1] }) => [Math.max(0, x0 - padding), Math.max(0, y0 - padding),
      Math.min(width - 1, x1 - 1 + padding), Math.min(height - 1, y1 - 1 + padding)]);
}

// Antialiased bilinear resize along one axis (PyTorch's interpolate(antialias=True), as PIL does it).
function resizeWeights(inSize, outSize) {
  const scale = inSize / outSize, support = scale >= 1 ? scale : 1, invscale = scale >= 1 ? 1 / scale : 1;
  const taps = [];
  for (let i = 0; i < outSize; i++) {
    const center = scale * (i + 0.5);
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0), xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const w = [];
    let total = 0;
    for (let j = xmin; j < xmax; j++) {
      const v = Math.max(0, 1 - Math.abs((j - center + 0.5) * invscale));
      w.push(v); total += v;
    }
    taps.push({ start: xmin, w: w.map((v) => (total ? v / total : 0)) });
  }
  return taps;
}

// SAM 2's input: the image resized to 1024 x 1024 (antialiased bilinear) and normalized, 1x3x1024x1024.
export function samInput(rgb, height, width, size = 1024) {
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  const tx = resizeWeights(width, size), ty = resizeWeights(height, size);
  const out = new Float32Array(3 * size * size), row = new Float32Array(width);
  const horiz = new Float32Array(height * size);
  for (let ch = 0; ch < 3; ch++) {
    for (let y = 0; y < height; y++) { // horizontal pass, as PyTorch does first
      for (let x = 0; x < width; x++) row[x] = rgb[(y * width + x) * 3 + ch] / 255;
      for (let i = 0; i < size; i++) {
        const { start, w } = tx[i]; let v = 0;
        for (let k = 0; k < w.length; k++) v += w[k] * row[start + k];
        horiz[y * size + i] = v;
      }
    }
    for (let i = 0; i < size; i++) { // vertical pass
      const { start, w } = ty[i];
      for (let x = 0; x < size; x++) {
        let v = 0;
        for (let k = 0; k < w.length; k++) v += w[k] * horiz[(start + k) * size + x];
        out[ch * size * size + i * size + x] = (v - mean[ch]) / std[ch];
      }
    }
  }
  return out;
}

// Bilinear (align_corners=False) source index and weight for each output pixel, as F.interpolate.
export function upsampleTaps(inSize, outSize) {
  const scale = inSize / outSize, i0 = new Int32Array(outSize), i1 = new Int32Array(outSize), l1 = new Float32Array(outSize);
  for (let o = 0; o < outSize; o++) {
    let real = scale * (o + 0.5) - 0.5;
    if (real < 0) real = 0;
    const a = Math.floor(real);
    i0[o] = a; i1[o] = a < inSize - 1 ? a + 1 : a; l1[o] = real - a;
  }
  return { i0, i1, l1 };
}

// The low-res logits (256 x 256) upsampled to the image and thresholded at 0, as a crop around its pixels.
export function maskCrop(logits, offset, height, width, taps) {
  const L = 256;
  let ly0 = L, ly1 = -1, lx0 = L, lx1 = -1;
  for (let i = 0; i < L; i++) for (let j = 0; j < L; j++)
    if (logits[offset + i * L + j] > 0) { if (i < ly0) ly0 = i; if (i > ly1) ly1 = i; if (j < lx0) lx0 = j; if (j > lx1) lx1 = j; }
  if (ly1 < 0) return null;
  const { ty, tx } = taps; // output rows/cols whose source cells touch the positive cells
  let y0 = height, y1 = -1, x0 = width, x1 = -1;
  for (let y = 0; y < height; y++) if (ty.i1[y] >= ly0 && ty.i0[y] <= ly1) { if (y < y0) y0 = y; y1 = y; }
  for (let x = 0; x < width; x++) if (tx.i1[x] >= lx0 && tx.i0[x] <= lx1) { if (x < x0) x0 = x; x1 = x; }
  const h = y1 - y0 + 1, w = x1 - x0 + 1, data = new Uint8Array(h * w);
  let area = 0, my0 = h, my1 = -1, mx0 = w, mx1 = -1;
  for (let y = 0; y < h; y++) {
    const Y = y + y0, a = ty.i0[Y], b = ty.i1[Y], ly = ty.l1[Y];
    for (let x = 0; x < w; x++) {
      const X = x + x0, c = tx.i0[X], d = tx.i1[X], lx = tx.l1[X];
      const top = logits[offset + a * L + c] * (1 - lx) + logits[offset + a * L + d] * lx;
      const bot = logits[offset + b * L + c] * (1 - lx) + logits[offset + b * L + d] * lx;
      if (top * (1 - ly) + bot * ly > 0) {
        data[y * w + x] = 1; area++;
        if (y < my0) my0 = y; if (y > my1) my1 = y; if (x < mx0) mx0 = x; if (x > mx1) mx1 = x;
      }
    }
  }
  if (!area) return null;
  const ch = my1 - my0 + 1, cw = mx1 - mx0 + 1, crop = new Uint8Array(ch * cw); // trim to the mask's own pixels
  for (let y = 0; y < ch; y++) crop.set(data.subarray((y + my0) * w + mx0, (y + my0) * w + mx0 + cw), y * cw);
  return { y: y0 + my0, x: x0 + mx0, h: ch, w: cw, data: crop, area };
}

export function overlap(a, b) {
  const y0 = Math.max(a.y, b.y), y1 = Math.min(a.y + a.h, b.y + b.h), x0 = Math.max(a.x, b.x), x1 = Math.min(a.x + a.w, b.x + b.w);
  let n = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++)
    if (a.data[(y - a.y) * a.w + x - a.x] && b.data[(y - b.y) * b.w + x - b.x]) n++;
  return n;
}

export function largestComponent(m) {
  const { labels, regions } = components(m.data, m.h, m.w);
  if (regions.length <= 1) return m;
  const best = regions.reduce((p, q) => (q.area > p.area ? q : p));
  const [y0, x0, y1, x1] = best.bbox, h = y1 - y0, w = x1 - x0, data = new Uint8Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = labels[(y + y0) * m.w + x + x0] === best.label ? 1 : 0;
  return { y: m.y + y0, x: m.x + x0, h, w, data, area: best.area };
}

// SAM on each box, then SEF's rules: best of 3 masks, oversized and small masks dropped,
// duplicates (IoU >= 0.7) removed keeping the higher score, largest connected part kept.
export async function samMasks(ort, encoder, decoder, rgb, height, width, boxes,
  { minArea = 400, duplicateIou = 0.7, maxMaskToBox = 25, progress } = {}) {
  const t0 = performance.now();
  const feats = await encoder.run({ image: new ort.Tensor("float32", samInput(rgb, height, width), [1, 3, 1024, 1024]) });
  const tEncode = performance.now() - t0;
  const taps = { ty: upsampleTaps(256, height), tx: upsampleTaps(256, width) };
  const sx = 1024 / width, sy = 1024 / height, labels = new ort.Tensor("int32", new Int32Array([2, 3]), [1, 2]);
  const proposals = [];
  let oversized = 0;
  const t1 = performance.now();
  for (let k = 0; k < boxes.length; k++) {
    const [x0, y0, x1, y1] = boxes[k];
    const out = await decoder.run({
      image_embed: feats.image_embed, high_res_0: feats.high_res_0, high_res_1: feats.high_res_1,
      point_coords: new ort.Tensor("float32", new Float32Array([x0 * sx, y0 * sy, x1 * sx, y1 * sy]), [1, 2, 2]),
      point_labels: labels,
    });
    const scores = out.scores.data;
    let best = 0;
    for (let i = 1; i < 3; i++) if (scores[i] > scores[best]) best = i;
    const m = maskCrop(out.masks.data, best * 256 * 256, height, width, taps);
    if (progress) await progress(k + 1, boxes.length);
    if (!m) continue;
    if (m.area > maxMaskToBox * (x1 - x0 + 1) * (y1 - y0 + 1)) { oversized++; continue; }
    if (m.area >= minArea) proposals.push({ score: scores[best], box: boxes[k], mask: m });
  }
  const tDecode = performance.now() - t1;
  const kept = [];
  for (const p of proposals.sort((a, b) => b.score - a.score)) {
    const dup = kept.some((q) => { const i = overlap(p.mask, q.mask); return i / (p.mask.area + q.mask.area - i) >= duplicateIou; });
    if (!dup) kept.push(p);
  }
  const specimens = kept.map((p) => ({ score: p.score, box: p.box, mask: largestComponent(p.mask) }));
  return { specimens, oversized, proposals: proposals.length, feats, ms: { samEncode: tEncode, samDecode: tDecode } };
}

// A label image (0 = background, n = specimen n), for comparing with SEF's own export.
export function labelImage(specimens, height, width) {
  const out = new Uint16Array(height * width);
  specimens.forEach(({ mask: m }, n) => {
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) if (m.data[y * m.w + x]) out[(y + m.y) * width + x + m.x] = n + 1;
  });
  return out;
}

// SAM's mask for one box drawn by the user (best of the three masks), largest part kept.
export async function boxMask(ort, decoder, feats, height, width, box) {
  const [x0, y0, x1, y1] = box, sx = 1024 / width, sy = 1024 / height;
  const out = await decoder.run({
    image_embed: feats.image_embed, high_res_0: feats.high_res_0, high_res_1: feats.high_res_1,
    point_coords: new ort.Tensor("float32", new Float32Array([x0 * sx, y0 * sy, x1 * sx, y1 * sy]), [1, 2, 2]),
    point_labels: new ort.Tensor("int32", new Int32Array([2, 3]), [1, 2]),
  });
  const scores = out.scores.data;
  let best = 0;
  for (let i = 1; i < 3; i++) if (scores[i] > scores[best]) best = i;
  const m = maskCrop(out.masks.data, best * 256 * 256, height, width, { ty: upsampleTaps(256, height), tx: upsampleTaps(256, width) });
  return m ? { score: scores[best], mask: largestComponent(m) } : null;
}

// SAM's mask for one clicked point (one_point_prompt): of the three masks, those covering at most half
// the image; the best scoring one, its largest part kept. SAM pads a point prompt as it does in Python.
export async function pointMask(ort, decoder, feats, height, width, x, y) {
  const out = await decoder.run({
    image_embed: feats.image_embed, high_res_0: feats.high_res_0, high_res_1: feats.high_res_1,
    point_coords: new ort.Tensor("float32", new Float32Array([x * (1024 / width), y * (1024 / height)]), [1, 1, 2]),
    point_labels: new ort.Tensor("int32", new Int32Array([1]), [1, 1]),
  });
  const scores = out.scores.data, taps = { ty: upsampleTaps(256, height), tx: upsampleTaps(256, width) };
  let best = null;
  for (let i = 0; i < 3; i++) {
    const m = maskCrop(out.masks.data, i * 256 * 256, height, width, taps);
    if (m && m.area <= 0.5 * height * width && (!best || scores[i] > best.score)) best = { score: scores[i], mask: m };
  }
  return best ? { score: best.score, mask: largestComponent(best.mask) } : null;
}

// Masks lying inside a larger mask, and piles (remove_nested_polygons): a mask with at least 95 % of its
// area inside a larger one is nested in the smallest such mask. Nested masks covering under half of their
// container are dropped; a container holding 3 or more masks and over 10 times the median area is a pile
// of touching specimens, so it is dropped and the specimens inside kept. Returns {kept, removed, groups}.
export function removeNested(specimens, { insideFraction = 0.95, maxCover = 0.5, minGroup = 3, groupRatio = 10 } = {}) {
  const area = specimens.map((s) => s.mask.area), nested = new Map();
  specimens.forEach((s, i) => {
    if (!(area[i] > 0)) return;
    let container = -1;
    specimens.forEach((o, j) => {
      if (j === i || !(area[j] > area[i])) return;
      const a = s.mask, b = o.mask;
      if (a.x >= b.x + b.w || b.x >= a.x + a.w || a.y >= b.y + b.h || b.y >= a.y + a.h) return;
      if (overlap(a, b) >= insideFraction * area[i] && (container < 0 || area[j] < area[container])) container = j;
    });
    if (container >= 0) { if (!nested.has(container)) nested.set(container, []); nested.get(container).push(i); }
  });
  const sorted = area.slice().sort((p, q) => p - q), n = sorted.length;
  const median = n ? (n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2) : 0;
  const removed = new Set();
  let groups = 0;
  for (const [c, members] of nested) {
    if (members.length >= minGroup && area[c] > groupRatio * median) { removed.add(c); groups++; }
    else if (members.reduce((t, k) => t + area[k], 0) < maxCover * area[c]) members.forEach((k) => removed.add(k));
  }
  return { kept: specimens.filter((_, i) => !removed.has(i)), removed: [...removed].sort((p, q) => p - q), groups };
}
