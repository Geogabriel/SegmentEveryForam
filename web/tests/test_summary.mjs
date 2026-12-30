import fs from "fs";
import { sampleSummary, summaryCSV } from "../src/sef_export.mjs";
import { pyFloat } from "../src/sef_measure.mjs";
const parse = (t) => { const [h, ...ls] = t.trim().split("\n"), cols = h.split(",");
  return ls.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], cols[i] === "class" || cols[i].endsWith("_id") && cols[i] !== "foram_id" ? v : v === "" ? NaN : isNaN(+v) ? v : +v]))); };
for (const [data, ref] of [["/mnt/user-data/uploads/Downloads/SEF_forams_example_3/foram_data.csv", "ref3/summary_untagged.csv"], ["ref3/tagged_foram_data.csv", "ref3/summary_tagged.csv"]]) {
  const js = summaryCSV(sampleSummary(parse(fs.readFileSync(data, "utf8"))), pyFloat), py = fs.readFileSync(ref, "utf8");
  const a = js.trim().split("\n").map((l) => l.split(",")), b = py.trim().split("\n").map((l) => l.split(","));
  let same = 0, diff = 0, worst = 0, text = 0;
  const sameShape = a.length === b.length && a[0].join() === b[0].join();
  for (let r = 0; r < Math.min(a.length, b.length); r++) for (let c = 0; c < b[r].length; c++) {
    if (a[r][c] === b[r][c]) { same++; continue; }
    const x = +a[r][c], y = +b[r][c];
    if (isNaN(x) || isNaN(y)) { text++; console.log("text differs", r, b[0][c], JSON.stringify(a[r][c]), JSON.stringify(b[r][c])); continue; }
    diff++; worst = Math.max(worst, Math.abs(x - y) / Math.max(Math.abs(y), 1e-300));
  }
  console.log(ref, `| same columns and rows: ${sameShape} (${b.length - 1} rows) | identical text ${same}, numbers differing ${diff} (worst relative ${worst.toExponential(1)}), text mismatches ${text}`);
}
