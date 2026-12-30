import puppeteer from "puppeteer-core";
import fs from "fs";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"], protocolTimeout: 900000 });
const p = await b.newPage(); await p.setViewport({ width: 1400, height: 1000 });
const errors = []; p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text()); });
await p.goto("http://localhost:8765/index_local.html");
const status = () => p.evaluate(() => document.getElementById("status").textContent);
await (await p.$("#f-models")).uploadFile("unet.onnx", "sam_encoder.onnx", "sam_decoder.onnx");
await (await p.$("#f-image")).uploadFile("forams_example_3.jpg");
await p.waitForFunction(() => !document.getElementById("workspace").classList.contains("hidden"));
console.log("1 image:", await status());
console.log("  scale points:", JSON.stringify(await p.evaluate(() => SEF.state.points)));
await p.evaluate(() => { document.querySelector("input[value=wasm]").checked = true; document.querySelector("input[value=wasm]").dispatchEvent(new Event("change")); });
if (process.env.DETECT) { await p.click("#detect");
await p.waitForFunction(() => /^Detected|wrong/.test(document.getElementById("status").textContent), { timeout: 900000 });
console.log("2 detection (untrained SAM):", await status()); }
// Load the desktop export's outlines of example 3 and export the CSV.
await p.evaluate(async () => { const r = await fetch("ref/forams_example_3_labels.u16"); SEF.loadLabels(new Uint16Array(await r.arrayBuffer())); });
await p.type("#scale-um", "100"); await p.type("#species", "Test"); await p.type("#depth", "2"); await p.type("#age", "2");
const csv = await p.evaluate(() => SEF.exportCSV());
fs.writeFileSync("ref/page_ex3.csv", csv);
console.log("3 export:", await status());
console.log("  table rows:", await p.evaluate(() => document.querySelectorAll("#table tbody tr").length), "| scale:", await p.evaluate(() => document.getElementById("scale-info").textContent));
// Review tools
const c = await p.evaluate(() => SEF.state.centres[4]);
await p.evaluate(([x, y]) => SEF.onClick("inspect", x, y), c); console.log("4 inspect:", await status());
await p.evaluate(([x, y]) => SEF.onClick("remove", x, y), c); console.log("5 remove click:", await status());
await p.type("#numbers", "3, 5-7"); await p.click("#remove-numbers"); console.log("6 remove numbers:", await status());
await p.click("#undo"); await p.click("#undo"); console.log("7 undo twice:", await status());
await p.evaluate(() => SEF.onClick("zoom", 900, 400)); console.log("8 zoom view:", JSON.stringify(await p.evaluate(() => SEF.state.view)));
await p.click("#remove-edge"); console.log("9 edge:", await status());
await p.click("#whole");
if (process.env.DETECT) { // drag a box (the untrained SAM gives some mask: this checks the tool runs)
  await p.click("input[value=box]");
  const r = await (await p.$("#view")).boundingBox();
  await p.mouse.move(r.x + r.width * 0.30, r.y + r.height * 0.30); await p.mouse.down();
  await p.mouse.move(r.x + r.width * 0.36, r.y + r.height * 0.38, { steps: 5 }); await p.mouse.up();
  await p.waitForFunction(() => /Added|found no|wrong/.test(document.getElementById("status").textContent), { timeout: 300000 });
  console.log("10 box:", await status(), "| specimens", await p.evaluate(() => SEF.state.specimens.length));
}
await p.screenshot({ path: "app_shot.png", fullPage: true });
console.log("errors:", errors);
await b.close();
