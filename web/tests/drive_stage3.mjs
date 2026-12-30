import puppeteer from "puppeteer-core"; import fs from "fs";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"], protocolTimeout: 1200000, userDataDir: "/tmp/sef-profile" });
const URL_ = "http://localhost:8765/index_local.html?models=http://localhost:8766/";
const reqs = () => fs.readFileSync("/tmp/hfsim.log", "utf8").split("\n").filter((l) => l.includes("GET")).length;
async function session(label) {
  const p = await b.newPage(); await p.setViewport({ width: 1400, height: 1000 });
  const errors = []; p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text()); });
  await p.goto(URL_);
  await p.waitForFunction(() => !/Checking/.test(document.getElementById("models-note").textContent));
  console.log(`[${label}] models note:`, await p.evaluate(() => document.getElementById("models-note").textContent));
  await (await p.$("#f-image")).uploadFile("forams_example_3.jpg");
  await p.waitForFunction(() => !document.getElementById("workspace").classList.contains("hidden"));
  await p.evaluate(() => { const r = document.querySelector("input[value=wasm]"); r.checked = true; r.dispatchEvent(new Event("change")); });
  // the longest gap between page timer ticks while detection runs: a frozen page would show seconds
  await p.evaluate(() => { window.gap = 0; let last = performance.now(); window.timer = setInterval(() => { const t = performance.now(); window.gap = Math.max(window.gap, t - last); last = t; }, 50); });
  const before = reqs(), t = Date.now(), seen = new Set();
  await p.click("#detect");
  while (true) { const s = await p.evaluate(() => document.getElementById("status").textContent); if (/^Detected|wrong|Could not/.test(s)) { console.log(`[${label}] status:`, s); break; }
    const k = s.replace(/[0-9]+/g, "#"); if (!seen.has(k)) { seen.add(k); console.log(`   … ${s}`); } await new Promise((r) => setTimeout(r, 400)); }
  console.log(`[${label}] ${((Date.now() - t) / 1000).toFixed(0)} s; model requests to the server: ${reqs() - before}; longest page freeze ${(await p.evaluate(() => window.gap)).toFixed(0)} ms`);
  console.log(`   runtime`, JSON.stringify(await p.evaluate(() => SEF.state.runtime)), "| model info", JSON.stringify(await p.evaluate(() => Object.fromEntries(Object.entries(SEF.state.modelInfo).map(([k, v]) => [k, [v.bytes, v.sha256.slice(0, 12), v.source.replace(/^.*\//, "")]])))));
  // box and point tools through the worker
  await p.evaluate(async () => { const r = await fetch("ref/forams_example_3_labels.u16"); SEF.loadLabels(new Uint16Array(await r.arrayBuffer())); SEF.state.feats = true; });
  await p.evaluate(() => SEF.onClick("add", 1270, 150)).catch(() => {}); console.log("   add (point):", await p.evaluate(() => document.getElementById("status").textContent));
  await p.evaluate(async () => { try { await SEF.addWithBox?.([1200, 100], [1340, 220]); } catch {} });
  console.log("   errors:", errors); await p.close();
}
await session("first visit"); await session("second visit");
await b.close();
