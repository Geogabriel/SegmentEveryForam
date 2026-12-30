import fs from "fs";
import { traceRing, foramRows, toCSV, COLUMNS } from "../src/sef_measure.mjs";
import { components } from "../src/sef_core.mjs";
const cases = JSON.parse(fs.readFileSync("ref/cases.json"));
const parse = (t) => { const [h, ...r] = t.trim().split("\n"); const cols = h.split(","); return r.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v]))); };
for (const [name, c] of Object.entries(cases)) {
  const b = fs.readFileSync(`ref/${name}_labels.u16`), lab = new Uint16Array(b.buffer, b.byteOffset, b.length / 2);
  const { height: H, width: W } = c, rings = [];
  for (let k = 1; k <= c.specimens; k++) {
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let i = 0; i < lab.length; i++) if (lab[i] === k) { const y = (i / W) | 0, x = i - y * W; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, data = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = lab[(y + y0) * W + x + x0] === k ? 1 : 0;
    // largest 4-connected part, as predict_with_box_prompts keeps
    const { labels, regions } = components(data, h, w), best = regions.reduce((p, q) => (q.area > p.area ? q : p));
    for (let i = 0; i < data.length; i++) data[i] = labels[i] === best.label ? 1 : 0;
    rings.push(traceRing({ x: x0, y: y0, w, h, data }));
  }
  const csv = toCSV(foramRows(rings, c.ppm, c.metadata, W, H));
  fs.writeFileSync(`ref/${name}_js.csv`, csv);
  const ref = fs.readFileSync(`ref/${name}_ref.csv`, "utf8"), A = parse(csv), R = parse(ref);
  let worst = {}, sameText = 0, cells = 0;
  for (let i = 0; i < R.length; i++) for (const col of COLUMNS) {
    cells++; if (A[i][col] === R[i][col]) sameText++;
    const a = parseFloat(A[i][col]), r = parseFloat(R[i][col]);
    if (Number.isFinite(r)) { const d = Math.abs(a - r) / Math.max(Math.abs(r), 1e-12); if (!(worst[col] >= d)) worst[col] = d; }
  }
  const top = Object.entries(worst).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${k} ${v.toExponential(1)}`);
  console.log(`${name}: ${R.length} specimens; identical CSV cells ${sameText}/${cells}; header same: ${csv.split("\n")[0] === ref.split("\n")[0]}; largest relative differences: ${top.join(", ")}`);
}
