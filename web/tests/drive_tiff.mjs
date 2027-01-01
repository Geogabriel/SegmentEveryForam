import puppeteer from "puppeteer-core"; import fs from "fs";
const ref = JSON.parse(fs.readFileSync("tiffs/ref.json"));
const b = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: true, args: ["--no-sandbox"] });
const p = await b.newPage(); const errors = []; p.on("pageerror", (e) => errors.push(e.message));
await p.goto("http://localhost:8765/index_local.html");
const input = await p.$("#f-image");
for (const [f, r] of Object.entries(ref)) {
  await p.evaluate(() => { SEF.state.image = null; document.getElementById("status").textContent = ""; document.getElementById("f-image").value = ""; });
  const t = Date.now(); await input.uploadFile("tiffs/" + f);
  await p.waitForFunction(() => SEF.state.image || /Could not|cannot/.test(document.getElementById("status").textContent), { timeout: 60000 });
  const got = await p.evaluate(async () => { const im = SEF.state.image; if (!im) return { error: document.getElementById("status").textContent };
    const h = await crypto.subtle.digest("SHA-1", im.rgb); return { w: im.width, h: im.height, sha: [...new Uint8Array(h)].map((x) => x.toString(16).padStart(2, "0")).join(""), bar: SEF.state.bars.length }; });
  const verdict = got.error ? "ERROR " + got.error : got.sha === r.sha ? "identical to the desktop" : got.sha === r.file_sha ? "identical to the file's pixels (desktop differs)" : "DIFFERENT";
  console.log(f.padEnd(20), `${got.w}x${got.h}`, verdict, `| scale bar found: ${got.bar}`, `| ${Date.now() - t} ms`);
}
console.log("errors:", errors); await b.close();
