import puppeteer from "puppeteer-core";
import fs from "fs";
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"], protocolTimeout: 900000 });
const p = await b.newPage(); await p.setViewport({ width: 1400, height: 1000 });
const errors = []; p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text()); });
const cdp = await p.createCDPSession(); fs.mkdirSync("dl", { recursive: true }); for (const f of fs.readdirSync("dl")) fs.unlinkSync("dl/" + f);
await cdp.send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: process.cwd() + "/dl" });
await p.goto("http://localhost:8765/index_local.html");
const status = () => p.evaluate(() => document.getElementById("status").textContent);
const step = async (label) => console.log(label.padEnd(22), "|", await status());
await (await p.$("#f-models")).uploadFile("unet.onnx", "sam_encoder.onnx", "sam_decoder.onnx");
await (await p.$("#f-image")).uploadFile("forams_example_3.jpg");
await p.waitForFunction(() => !document.getElementById("workspace").classList.contains("hidden"));
// Chrome's JPEG decode against PIL's
const same = await p.evaluate(async () => { const r = new Uint8Array(await (await fetch("ref/forams_example_3_rgb.u8")).arrayBuffer()), a = SEF.state.image.rgb; let d = 0; for (let i = 0; i < a.length; i++) if (a[i] !== r[i]) d++; return d; });
console.log("decoded pixels differing from PIL:", same);
await p.evaluate(async () => { const r = await fetch("ref/forams_example_3_labels.u16"); SEF.loadLabels(new Uint16Array(await r.arrayBuffer())); });
await p.type("#scale-um", "100"); await p.type("#species", "Test"); await p.type("#depth", "2"); await p.type("#age", "2");
// 1. untouched export: ZIP vs desktop
await p.evaluate(async () => { await SEF.exportZip(); return 0; }); await step("1 ZIP, unedited");
await new Promise((r) => setTimeout(r, 1500)); fs.renameSync("dl/SEF_forams_example_3.zip", "dl/unedited.zip");
const C = () => p.evaluate(() => SEF.state.centres.map(([x, y]) => [Math.round(x), Math.round(y)]));
const tool = (v) => p.evaluate((v) => { const r = document.querySelector(`input[name=tool][value=${v}]`); r.checked = true; r.dispatchEvent(new Event("change")); }, v);
// 2. merge 1 and 2, then undo
let c = await C(); await tool("merge");
await p.evaluate(([x, y]) => SEF.onClick("merge", x, y), c[0]); await step("2a merge pick");
await p.evaluate(([x, y]) => SEF.onClick("merge", x, y), c[1]).catch(() => {}); await step("2b merge second");
console.log("   specimens", await p.evaluate(() => SEF.state.specimens.length), "edits", JSON.stringify(await p.evaluate(() => SEF.state.edits)));
await p.click("#undo"); await step("2c undo");
// 3. split a merged pair of touching specimens: merge two neighbours first? Use a synthetic split: merge 5+6 of a near pair, then split
await tool("split"); c = await C();
await p.evaluate(([x, y]) => SEF.onClick("split", x, y), c[10]).catch(() => {}); await step("3a split one shell");
// make a touching pair by fixing: paint a bridge between two nearby specimens (find the closest pair)
const pair = await p.evaluate(() => { const s = SEF.state.specimens, cs = SEF.state.centres; let best = null;
  for (let i = 0; i < s.length; i++) for (let j = i + 1; j < s.length; j++) { const a = s[i].mask, b2 = s[j].mask, gx = Math.max(0, Math.max(a.x, b2.x) - Math.min(a.x + a.w, b2.x + b2.w)), gy = Math.max(0, Math.max(a.y, b2.y) - Math.min(a.y + a.h, b2.y + b2.h)), g = Math.hypot(gx, gy); if (!best || g < best[2]) best = [i, j, g]; } return { i: best[0], j: best[1], gap: best[2], ci: cs[best[0]], cj: cs[best[1]] }; });
console.log("   closest pair", pair.i + 1, pair.j + 1, "bounding-box gap", pair.gap.toFixed(1), "px");
// 4. fix: open specimen 3, cut it in two with a red stroke through its middle
await tool("fix"); c = await C();
await p.evaluate(([x, y]) => SEF.onClick("fix", x, y), c[2]); await step("4a fix open");
await p.evaluate(() => { document.querySelector("input[name=paint][value=cut]").checked = true; document.getElementById("brush").value = "4"; });
const m3 = await p.evaluate(() => { const m = SEF.state.specimens[2].mask; return [m.x, m.y, m.w, m.h]; });
await p.evaluate(([x, y, w, h]) => { const cx = x + w / 2; SEF.paintAt([cx, y - 5], null); for (let t = 0; t <= 20; t++) SEF.paintAt([cx, y - 5 + (t * (h + 10)) / 20], SEF.state.fixing.last); }, m3);
await p.click("#fix-apply"); await step("4b fix cut");
console.log("   specimens", await p.evaluate(() => SEF.state.specimens.length), "edits", JSON.stringify(await p.evaluate(() => SEF.state.edits)));
// 5. merge the two halves back (gap 4 px) then split it again along its neck
const n = await p.evaluate(() => SEF.state.specimens.length); c = await C(); await tool("merge");
await p.evaluate(([x, y]) => SEF.onClick("merge", x, y), c[2]); await p.evaluate(([x, y]) => SEF.onClick("merge", x, y), c[n - 1]); await step("5a merge halves");
// 6. fix: add with the green brush (a bump), through the real mouse on the canvas
await tool("fix"); c = await C();
await p.evaluate(([x, y]) => SEF.onClick("fix", x, y), c[5]);
await p.evaluate(() => { document.querySelector("input[name=paint][value=add]").checked = true; document.getElementById("brush").value = "10"; });
const box = await (await p.$("#view")).boundingBox(), v = await p.evaluate(() => SEF.state.view), m6 = await p.evaluate(() => { const m = SEF.state.specimens[5].mask; return [m.x, m.y, m.w, m.h]; });
const toScreen = (x, y) => [box.x + ((x + 0.5 - v.x0) / (v.x1 - v.x0)) * box.width, box.y + ((y + 0.5 - v.y0) / (v.y1 - v.y0)) * box.height];
const area6 = await p.evaluate(() => SEF.state.specimens[5].mask.area);
await p.mouse.move(...toScreen(m6[0] + m6[2] - 3, m6[1] + m6[3] / 2)); await p.mouse.down(); await p.mouse.move(...toScreen(m6[0] + m6[2] + 12, m6[1] + m6[3] / 2), { steps: 8 }); await p.mouse.up();
await p.screenshot({ path: "shot_fix.png" });
await p.click("#fix-apply"); await step("6 fix add (mouse)");
console.log("   area", area6, "->", await p.evaluate(() => SEF.state.specimens[5].mask.area));
// 7. tags
await tool("tag"); c = await C();
await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[0]);
await p.evaluate(() => { const r = document.querySelector("input[name=tag-class][value=planktic]"); r.checked = true; r.dispatchEvent(new Event("change")); });
await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[1]); await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[3]);
await p.type("#new-class", "Cibicidoides"); await p.click("#add-class");
await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[4]); await step("7a tags");
await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[4]); await step("7b untag");
await p.evaluate(([x, y]) => SEF.onClick("tag", x, y), c[4]);
// 8. split a tagged merged pair keeps the class: tag 3, then split
await tool("split"); c = await C(); await p.evaluate(([x, y]) => SEF.onClick("split", x, y), c[2]).catch(() => {}); await step("8 split the rejoined");
// 9. size filter
await p.type("#min-size", "60"); await p.click("#remove-small"); await step("9 remove small");
await p.screenshot({ path: "shot_tags.png" });
// 10. tagged ZIP
await p.evaluate(async () => { await SEF.exportZip(); return 0; }); await step("10 ZIP, edited");
await new Promise((r) => setTimeout(r, 1500)); fs.renameSync("dl/SEF_forams_example_3.zip", "dl/edited.zip");
console.log("table head:", await p.evaluate(() => [...document.querySelectorAll("#table th")].slice(0, 4).map((t) => t.textContent).join(" | ")));
console.log("errors:", errors);
await b.close();
