import fs from "fs";
import { splitMask } from "../src/sef_edit.mjs";
const cases = JSON.parse(fs.readFileSync("ref2/split.json"));
const toMask = (idx, W) => { let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1; for (const i of idx) { const y = (i / W) | 0, x = i % W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h); for (const i of idx) data[(((i / W) | 0) - y0) * w + (i % W) - x0] = 1; return { x: x0, y: y0, w, h, data, area: idx.length }; };
for (const [name, c] of Object.entries(cases)) {
  const t = performance.now(), got = splitMask(toMask(c.mask, c.W)), ms = performance.now() - t;
  const ious = c.pieces.map((ref) => { const R = new Set(ref); let best = 0;
    for (const g of got) { let inter = 0, n = 0; for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) if (g.data[y * g.w + x]) { n++; if (R.has((y + g.y) * c.W + x + g.x)) inter++; } best = Math.max(best, inter / (n + R.size - inter)); }
    return best.toFixed(3); });
  console.log(`${name}: JS pieces ${got.length} (Python ${c.pieces.length})${c.pieces.length ? `, IoU with Python's pieces ${ious.join(", ")}` : ""}; ${ms.toFixed(0)} ms`);
}
