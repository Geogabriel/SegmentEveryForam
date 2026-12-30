import fs from "fs";
import { removeNested } from "../src/sef_core.mjs";
const t = JSON.parse(fs.readFileSync("ref/nested.json")), W = t.W;
const specimens = t.masks.map((idx) => {
  let x0 = W, y0 = 1e9, x1 = -1, y1 = -1;
  for (const i of idx) { const y = (i / W) | 0, x = i % W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h);
  for (const i of idx) { const y = (i / W) | 0, x = i % W; data[(y - y0) * w + x - x0] = 1; }
  return { mask: { x: x0, y: y0, w, h, data, area: idx.length } };
});
const r = removeNested(specimens);
console.log("JS removed", r.removed, "groups", r.groups, "| same as Python:", JSON.stringify(r.removed) === JSON.stringify(t.removed) && r.groups === t.groups);
