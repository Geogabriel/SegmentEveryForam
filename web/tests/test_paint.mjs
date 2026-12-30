import { applyPaint, fillHoles, labelPoint, splitMask } from "../src/sef_edit.mjs";
const W = 200, H = 120, disk = (cx, cy, r) => (x, y) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r;
const mk = (f, x0 = 0, y0 = 0, w = W, h = H) => { const data = new Uint8Array(w * h); let area = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (f(x + x0, y + y0)) { data[y * w + x] = 1; area++; } return { x: x0, y: y0, w, h, data, area }; };
const blob = mk(disk(100, 60, 40));
// 1. cut a vertical line through the middle: two pieces
const cut = mk((x) => x >= 99 && x <= 101); const r1 = applyPaint(blob, mk(() => 0), cut);
console.log("cut through the middle:", r1.length, "pieces, areas", r1.map((p) => p.area).join(", "));
// 2. add a bump outside: one piece, larger
const r2 = applyPaint(blob, mk(disk(145, 60, 10)), mk(() => 0));
console.log("add a bump:", r2.length, "piece, area", r2[0].area, "vs", blob.area);
// 3. cut off a sliver: crumb under 5% dropped
const r3 = applyPaint(blob, mk(() => 0), mk((x) => x === 66 || x === 67));
console.log("cut a sliver:", r3.length, "piece(s), areas", r3.map((p) => p.area).join(", "));
// 4. erase all: nothing left
console.log("erase all:", applyPaint(blob, mk(() => 0), mk(() => 1)).length, "pieces");
// 5. holes and label point
const ring = mk((x, y) => disk(100, 60, 40)(x, y) && !disk(100, 60, 15)(x, y));
console.log("ring area", ring.area, "filled", fillHoles(ring).area, "| label point of a disk", labelPoint(blob), "| of a ring is inside:", (([x, y]) => ring.data[y * W + x] === 1)(labelPoint(ring)));
console.log("split of a disk:", splitMask(blob).length);
