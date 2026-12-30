import fs from "fs";
import { histogramEdges, labelImage16 } from "../src/sef_export.mjs";

import { largestComponent } from "../src/sef_core.mjs";
for (const c of JSON.parse(fs.readFileSync("ref3/hist.json"))) {
  const e = histogramEdges(c.v); console.log(`n=${c.v.length}: bins JS ${e.length - 1} / numpy ${c.k}, second edge diff ${Math.abs(e[1] - c.e1).toExponential(1)}`);
}
const W = 1936, H = 1460, lab = new Uint16Array(fs.readFileSync("ref/forams_example_3_labels.u16").buffer.slice(0));
let n = 0; for (const v of lab) if (v > n) n = v;
const masks = [];
for (let k = 1; k <= n; k++) { let x0 = W, y0 = H, x1 = -1, y1 = -1; for (let i = 0; i < lab.length; i++) if (lab[i] === k) { const y = (i / W) | 0, x = i - y * W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h); let area = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (lab[(y + y0) * W + x + x0] === k) { data[y * w + x] = 1; area++; }
  masks.push(largestComponent({ x: x0, y: y0, w, h, data, area })); }
const out = labelImage16(masks, W, H); let diff = 0; for (let i = 0; i < out.length; i++) if (out[i] !== lab[i]) diff++;
console.log(`label image: ${n} specimens, ${diff} of ${out.length} pixels differ from the desktop's labels.png`);
for (let i = 0; i < out.length; i++) if (out[i] !== lab[i]) { const y = (i / W) | 0, x = i - y * W; const nb = [lab[i - 1], lab[i + 1], lab[i - W], lab[i + W]]; console.log(`(${x},${y}) desktop ${lab[i]} JS ${out[i]} neighbours ${nb}`); }
