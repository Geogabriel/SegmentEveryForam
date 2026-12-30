import fs from "fs";
import { findScaleBars } from "../src/sef_scalebar.mjs";
const cases = JSON.parse(fs.readFileSync("ref/cases.json"));
for (const [name, c] of Object.entries(cases)) {
  const rgb = new Uint8Array(fs.readFileSync(`ref/${name}_rgb.u8`));
  const t = performance.now(), got = findScaleBars(rgb, c.height, c.width), ms = performance.now() - t;
  const ref = c.scale_bars, same = got.length === ref.length && got.every((g, i) =>
    g.ticks === ref[i].ticks && g.points.every((p, j) => p[0] === ref[i].points[j][0] && p[1] === ref[i].points[j][1]) && Math.abs(g.score - ref[i].score) < 1e-9);
  console.log(`${name}: ${got.length} candidates (Python ${ref.length}), identical: ${same}; best ${JSON.stringify(got[0]?.points)} ticks ${got[0]?.ticks}; ${ms.toFixed(0)} ms`);
}
