// Printed scale bars, following segmenteveryforam.scale_bar (find_scale_bars, snap_to_scale_bar).

const pyRound = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };

// rgb: Uint8Array H*W*3. Returns candidates best first: {points: [[x0, y], [x1, y]], length_px, thickness, ticks, polarity, score}.
export function findScaleBars(rgb, height, width, { maxThickness = 10, minLengthFraction = 0.02 } = {}) {
  const N = height * width, bright = new Float32Array(N), dark = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
    bright[i] = Math.max(r, g, b); dark[i] = Math.min(r, g, b);
  }
  const minLength = Math.max(20, Math.trunc(minLengthFraction * width)), offset = maxThickness + 3;
  const candidates = [];
  for (const polarity of [1, -1]) {
    const signal = new Float32Array(N);
    for (let i = 0; i < N; i++) signal[i] = polarity === 1 ? bright[i] : -dark[i];
    // Contrast with the background `offset` rows above or below (np.roll wraps around).
    const line = new Uint8Array(N);
    for (let y = 0; y < height; y++) {
      const ya = (y - offset + height) % height, yb = (y + offset) % height;
      for (let x = 0; x < width; x++) {
        const s = signal[y * width + x], m = Math.min(signal[ya * width + x], signal[yb * width + x]);
        line[y * width + x] = s - m > 60 ? 1 : 0;
      }
    }
    // Binary opening with a 1 x minLength line: keep horizontal runs at least minLength long.
    const kept = new Uint8Array(N);
    for (let y = 0; y < height; y++) {
      let x = 0;
      while (x < width) {
        if (!line[y * width + x]) { x++; continue; }
        let e = x; while (e < width && line[y * width + e]) e++;
        if (e - x >= minLength) kept.fill(1, y * width + x, y * width + e);
        x = e;
      }
    }
    // 4-connected labels and their bounding boxes (ndi.label, ndi.find_objects).
    const labels = new Int32Array(N), boxes = [], stack = [];
    let next = 0;
    for (let i = 0; i < N; i++) {
      if (!kept[i] || labels[i]) continue;
      next++; let r0 = height, r1 = -1, c0 = width, c1 = -1;
      stack.push(i); labels[i] = next;
      while (stack.length) {
        const p = stack.pop(), y = (p / width) | 0, x = p - y * width;
        if (y < r0) r0 = y; if (y > r1) r1 = y; if (x < c0) c0 = x; if (x > c1) c1 = x;
        for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, y > 0 ? p - width : -1, y < height - 1 ? p + width : -1])
          if (q >= 0 && kept[q] && !labels[q]) { labels[q] = next; stack.push(q); }
      }
      boxes.push({ index: next, rs: r0, re: r1 + 1, cs: c0, ce: c1 + 1 });
    }
    for (const { index, rs, re, cs, ce } of boxes) {
      const thickness = re - rs, length = ce - cs;
      if (thickness > maxThickness || length < minLength) continue;
      const y = (rs + re - 1) / 2;
      let x0 = cs - 0.5, x1 = ce - 0.5;
      let sum = 0;
      for (let r = rs; r < re; r++) for (let c = cs; c < ce; c++) sum += signal[r * width + c];
      const strongAbove = sum / (thickness * length) - 40;
      const strong = (r, c) => signal[r * width + c] > strongAbove;
      const bandStart = Math.max(0, rs - 4 * maxThickness), bandStop = Math.min(height, re + 4 * maxThickness);
      const tickHeight = (c) => {
        for (let r = rs; r < re; r++) if (!strong(r, c)) return 0;
        let top = rs, bottom = re - 1;
        while (top > bandStart && strong(top - 1, c)) top--;
        while (bottom < bandStop - 1 && strong(bottom + 1, c)) bottom++;
        return bottom - top + 1;
      };
      const tickColumns = (first, last) => { const out = []; for (let c = Math.max(0, first); c < Math.min(width, last); c++) if (tickHeight(c) >= thickness + 4) out.push(c); return out; };
      let ticks = 0;
      const left = tickColumns(cs - 2, cs + 4);
      if (left.length) { x0 = (Math.min(...left) + Math.max(...left)) / 2; ticks++; }
      const right = tickColumns(ce - 4, ce + 2);
      if (right.length) { x1 = (Math.min(...right) + Math.max(...right)) / 2; ticks++; }
      // One flat colour along the bar.
      const middle = pyRound(y), a = cs + 3, b = ce - 3, n = Math.max(0, b - a);
      if (n < 10) continue;
      const mean = [0, 0, 0], sq = [0, 0, 0];
      for (let c = a; c < b; c++) for (let ch = 0; ch < 3; ch++) mean[ch] += rgb[3 * (middle * width + c) + ch];
      for (let ch = 0; ch < 3; ch++) mean[ch] /= n;
      for (let c = a; c < b; c++) for (let ch = 0; ch < 3; ch++) sq[ch] += (rgb[3 * (middle * width + c) + ch] - mean[ch]) ** 2;
      if (Math.max(...sq.map((v) => Math.sqrt(v / n))) > 2.5) continue;
      // The rows just above and below are background, not more of the same colour.
      const sameShare = (row) => {
        let k = 0;
        for (let c = a; c < b; c++) {
          let dmax = 0; for (let ch = 0; ch < 3; ch++) dmax = Math.max(dmax, Math.abs(rgb[3 * (row * width + c) + ch] - mean[ch]));
          if (dmax < 30) k++;
        }
        return k / n;
      };
      if ([rs - 2, re + 1].some((row) => row >= 0 && row < height && sameShare(row) > 0.3)) continue;
      if (polarity === -1) {
        const around = [];
        for (let r = Math.max(0, rs - 3 * offset); r < Math.min(height, re + 3 * offset); r++) for (let c = a; c < b; c++) around.push(signal[r * width + c]);
        around.sort((p, q) => p - q);
        const k = around.length, median = k % 2 ? around[(k - 1) / 2] : (around[k / 2 - 1] + around[k / 2]) / 2;
        let s = 0; for (let r = rs; r < re; r++) for (let c = a; c < b; c++) s += signal[r * width + c];
        if (s / (thickness * n) < median + 60) continue;
      }
      let own = 0;
      for (let r = rs; r < re; r++) for (let c = cs; c < ce; c++) if (labels[r * width + c] === index) own++;
      const straightness = own / (thickness * length);
      candidates.push({ points: [[x0, y], [x1, y]], length_px: x1 - x0, thickness, ticks, polarity, score: length * (1 + ticks) * straightness });
    }
  }
  return candidates.map((c, i) => [c, i]).sort((p, q) => q[0].score - p[0].score || p[1] - q[1]).map((p) => p[0]);
}

// Move a click to the nearest detected bar end within `radius` px.
export function snapToScaleBar(candidates, x, y, radius = 25) {
  let best = null, bd = Infinity;
  for (const c of candidates) for (const p of c.points) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = p; } }
  return best && bd <= radius ? [best[0], best[1]] : [x, y];
}
