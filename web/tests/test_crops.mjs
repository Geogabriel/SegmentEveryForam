import fs from "fs"; import crypto from "crypto";
import { cropBounds, cropPair } from "../src/sef_export.mjs";
import { largestComponent } from "../src/sef_core.mjs";
const W = 1936, H = 1460, lab = new Uint16Array(fs.readFileSync("ref/forams_example_3_labels.u16").buffer.slice(0)), rgb = new Uint8Array(fs.readFileSync("ref/forams_example_3_rgb.u8"));
const ref = JSON.parse(fs.readFileSync("ref3/crops.json")), sha = (a) => crypto.createHash("sha1").update(a).digest("hex");
let sb = 0, sm = 0, sc = 0;
ref.forEach((r, n) => { const k = n + 1; let x0 = W, y0 = H, x1 = -1, y1 = -1; for (let i = 0; i < lab.length; i++) if (lab[i] === k) { const y = (i / W) | 0, x = i - y * W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h); let area = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (lab[(y + y0) * W + x + x0] === k) { data[y * w + x] = 1; area++; }
  const m = largestComponent({ x: x0, y: y0, w, h, data, area }), b = cropBounds(m, W, H), p = cropPair(rgb, W, m, b);
  sb += b.join() === r.b.join(); sm += sha(p.mask) === r.mask; sc += sha(p.crop) === r.crop; });
console.log(`${ref.length} specimens: crop bounds identical ${sb}, masks identical ${sm}, crop pixels identical ${sc}`);
