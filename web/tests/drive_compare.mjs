import puppeteer from "puppeteer-core";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"] });
const p = await b.newPage(); await p.setViewport({ width: 1400, height: 1000 });
const errors = []; p.on("pageerror", (e) => errors.push(e.message));
await p.goto("http://localhost:8765/index_local.html");
await (await p.$("#f-image")).uploadFile("forams_example_3.jpg");
await p.waitForFunction(() => !document.getElementById("workspace").classList.contains("hidden"));
await p.evaluate(async () => { const r = await fetch("ref/forams_example_3_labels.u16"); SEF.loadLabels(new Uint16Array(await r.arrayBuffer())); });
const set = (v) => p.evaluate((v) => { const e = document.getElementById("compare"); e.value = v; e.dispatchEvent(new Event("input")); }, v);
await set(50); await (await p.$("#viewer")).screenshot({ path: "shot_compare.png" });
// left of the handle the canvas shows the photo: compare a left-half pixel with the original and the masked picture
const check = await p.evaluate(() => { const c = document.getElementById("view"), g = c.getContext("2d"), m = SEF.state.specimens[0].mask, v = SEF.state.view, k = c.width / (v.x1 - v.x0);
  let x = m.x, y = m.y; outer: for (y = m.y; y < m.y + m.h; y++) for (x = m.x; x < m.x + m.w; x++) if (m.data[(y - m.y) * m.w + x - m.x] && x > m.x + m.w / 3 && y > m.y + m.h / 3) break outer;
  const px = Math.floor((x + 0.5 - v.x0) * k), py = Math.floor((y + 0.5 - v.y0) * k), on = [...g.getImageData(px, py, 1, 1).data].slice(0, 3);
  const o = SEF.state.image.rgba, i = (y * SEF.state.image.width + x) * 4; return { canvasX: px, half: c.width / 2, canvas: on, original: [o[i], o[i + 1], o[i + 2]] }; });
console.log("specimen 1 pixel, left of the handle:", JSON.stringify(check));
await p.evaluate(() => SEF.onClick("zoom", 300, 900)); await (await p.$("#viewer")).screenshot({ path: "shot_compare_zoom.png" });
await set(0); console.log("errors:", errors); await b.close();
