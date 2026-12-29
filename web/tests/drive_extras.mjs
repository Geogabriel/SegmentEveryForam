import puppeteer from "puppeteer-core"; import fs from "fs";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"], protocolTimeout: 1200000 });
const p = await b.newPage(); await p.setViewport({ width: 1400, height: 1000 });
const errors = []; p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text()); });
const cdp = await p.createCDPSession(); fs.mkdirSync("dl", { recursive: true }); for (const f of fs.readdirSync("dl")) fs.unlinkSync("dl/" + f);
await cdp.send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: process.cwd() + "/dl" });
await p.goto("http://localhost:8765/index_local.html");
const status = () => p.evaluate(() => document.getElementById("status").textContent);
const step = async (label) => console.log(label.padEnd(20), "|", await status());
await (await p.$("#f-models")).uploadFile("unet.onnx", "sam_encoder.onnx", "sam_decoder.onnx");
await (await p.$("#f-image")).uploadFile("forams_example_3.jpg");
await p.waitForFunction(() => !document.getElementById("workspace").classList.contains("hidden"));
await p.evaluate(() => { const r = document.querySelector("input[value=wasm]"); r.checked = true; r.dispatchEvent(new Event("change")); });
const t = Date.now(); await p.click("#detect");
await p.waitForFunction(() => /^Detected|wrong/.test(document.getElementById("status").textContent), { timeout: 1100000 });
await step(`1 detect (${((Date.now() - t) / 1000).toFixed(0)} s)`);
console.log("   boundary sane:", await p.evaluate(() => { const d = SEF.state.detection; let bad = 0, mx = 0; for (let i = 0; i < d.prob.length; i++) { const s = d.prob[i] + d.edge[i]; if (s > 1 + 1e-5 || d.edge[i] < -1e-6) bad++; mx = Math.max(mx, d.edge[i]); } return `out-of-range pixels ${bad}, max boundary ${mx.toFixed(3)}, boxes ${d.boxes.length}, masks ${d.masks.length}, dropped ${d.dropped}`; }));
// keep the detection (for the steps figure), then load the desktop's outlines to have real specimens
await p.evaluate(async () => { const d = SEF.state.detection, r = await fetch("ref/forams_example_3_labels.u16"); SEF.loadLabels(new Uint16Array(await r.arrayBuffer())); SEF.state.detection = d; });
// add a missed specimen: click on a known specimen that is not masked (untrained SAM: any outcome but an error is fine), and on a masked one
const c0 = await p.evaluate(() => SEF.state.centres[0]);
await p.evaluate(([x, y]) => SEF.onClick("add", x, y), c0).catch(() => {}); await step("2a add on a mask");
const n0 = await p.evaluate(() => SEF.state.specimens.length);
for (const [x, y] of [[1270, 150], [300, 1300], [960, 1000]]) { await p.evaluate(([x, y]) => SEF.onClick("add", x, y), [x, y]).catch(() => {}); }
await step("2b add elsewhere"); console.log("   specimens", n0, "->", await p.evaluate(() => SEF.state.specimens.length));
// range filter
await p.type("#scale-um", "100"); await p.evaluate(() => { document.querySelector("details").open = true; });
await p.select("#filter-choice", "max_feret_diameter_mm"); await new Promise((r) => setTimeout(r, 200));
console.log("   filled range", await p.evaluate(() => [document.getElementById("filter-low").value, document.getElementById("filter-high").value]), "|", await status());
await p.evaluate(() => { const e = document.getElementById("filter-low"); e.value = "0.07"; e.dispatchEvent(new Event("input")); });
await step("3a preview"); console.log("   marked", await p.evaluate(() => [...SEF.state.marked].length));
await p.screenshot({ path: "shot_filter.png" });
await p.click("#filter-apply"); await step("3b apply");
console.log("   size_filters", JSON.stringify(await p.evaluate(() => SEF.state.sizeFilters)));
await p.click("#undo"); await step("3c undo");
await p.evaluate(async () => { await SEF.exportZip(); return 0; }); await step("4 ZIP");
await new Promise((r) => setTimeout(r, 1500)); console.log("downloads:", fs.readdirSync("dl"), "| errors:", errors);
await b.close();
