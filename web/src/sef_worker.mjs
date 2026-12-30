// The models run here, in a background worker, so the page stays responsive while they work (stage 3).
// The page sends the model files once, then asks for a detection, a box prompt or a point prompt; the
// image encoding from the last detection stays here for the box and point tools. Uses sef_core.
import { unetInterior, promptBoxes, samMasks, boxMask, pointMask } from "./sef_core.mjs";

let ort = null, ep = null, sessions = {}, feats = null;
const models = {}; // role -> bytes, kept so that a change of device needs no new download

const handlers = {
  async init({ ortUrl, wasmPaths, threads }) {
    ort = await import(ortUrl);
    ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1; // threads need a cross-origin-isolated page
    return { threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated, webgpu: !!self.navigator.gpu };
  },
  async models({ files }) { // {unet, enc, dec}: ArrayBuffers
    for (const [role, bytes] of Object.entries(files)) { models[role] = new Uint8Array(bytes); delete sessions[role]; }
    feats = null;
    return { roles: Object.keys(models) };
  },
  async load({ device }, progress) {
    if (device !== ep) { sessions = {}; feats = null; ep = device; }
    for (const role of ["unet", "enc", "dec"]) {
      if (sessions[role]) continue;
      if (!models[role]) throw new Error("The model files have not been loaded yet.");
      progress(`Preparing the models: ${{ unet: "U-Net", enc: "SAM encoder", dec: "SAM decoder" }[role]}…`);
      sessions[role] = await ort.InferenceSession.create(models[role], { executionProviders: [ep] });
    }
    return { device: ep };
  },
  async detect({ rgb, height, width }, progress) {
    const t1 = performance.now();
    const { prob, edge, tiles } = await unetInterior(ort, sessions.unet, rgb, height, width, { batch: 8, progress: (a, b) => progress(`Finding specimens (U-Net): tile ${a} of ${b}`) });
    const boxes = promptBoxes(prob, height, width);
    progress(`Outlining ${boxes.length} candidate${boxes.length === 1 ? "" : "s"} (SAM): encoding the image…`);
    const sam = await samMasks(ort, sessions.enc, sessions.dec, rgb, height, width, boxes, { progress: (a, b) => { if (a % 3 === 0 || a === b) progress(`Outlining specimens (SAM): ${a} of ${b}`); } });
    feats = sam.feats;
    return { prob, edge, tiles, boxes, specimens: sam.specimens, oversized: sam.oversized, ms: sam.ms, seconds: (performance.now() - t1) / 1000 };
  },
  async box({ box, height, width }) {
    if (!feats) throw new Error("Detect specimens first: adding uses the image encoding made then.");
    return boxMask(ort, sessions.dec, feats, height, width, box);
  },
  async point({ x, y, height, width }) {
    if (!feats) throw new Error("Detect specimens first: adding uses the image encoding made then.");
    return pointMask(ort, sessions.dec, feats, height, width, x, y);
  },
  async forget() { feats = null; return {}; }, // a new image: the old encoding no longer applies
};

// Large typed arrays in a result are moved to the page, not copied.
function transfers(value, out = new Set()) {
  if (ArrayBuffer.isView(value)) out.add(value.buffer);
  else if (Array.isArray(value)) value.forEach((v) => transfers(v, out));
  else if (value && typeof value === "object") Object.values(value).forEach((v) => transfers(v, out));
  return [...out];
}
self.onmessage = async (e) => {
  const { id, type, args } = e.data;
  try {
    const result = await handlers[type](args || {}, (text) => self.postMessage({ id, progress: text }));
    self.postMessage({ id, result }, transfers(result));
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
