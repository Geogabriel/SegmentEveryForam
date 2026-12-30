import * as ort from "onnxruntime-web";
import fs from "fs";
import { unetInterior, promptBoxes, samInput, maskCrop } from "../src/sef_core.mjs";
ort.env.wasm.numThreads = 2;
const ref = JSON.parse(fs.readFileSync("ref.json")), [H, W] = ref.shape;
const rgb = new Uint8Array(fs.readFileSync("ref_rgb.u8"));
const f32 = (f) => { const b = fs.readFileSync(f); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const opts = { executionProviders: ["wasm"] };
let t = performance.now();
const unet = await ort.InferenceSession.create("/home/claude/onnx_test/unet.onnx", opts);
const { prob, tiles } = await unetInterior(ort, unet, rgb, H, W);
const tUnet = (performance.now() - t) / 1000;
const rp = f32("ref_prob.f32"); let md = 0, flips = 0;
for (let i = 0; i < rp.length; i++) { md = Math.max(md, Math.abs(rp[i] - prob[i])); if ((rp[i] >= 0.5) !== (prob[i] >= 0.5)) flips++; }
const boxes = promptBoxes(prob, H, W);
const sameBoxes = boxes.length === ref.boxes.length && boxes.every((b, k) => b.every((v, j) => v === ref.boxes[k][j]));
console.log(`U-Net: ${tiles} tiles in ${tUnet.toFixed(1)} s; max prob diff ${md.toExponential(1)}; pixels across 0.5: ${flips}; boxes ${boxes.length}, identical to Python: ${sameBoxes}`);
t = performance.now(); const si = samInput(rgb, H, W); const tPre = performance.now() - t;
const rs = f32("ref_saminput.f32"); let sd = 0; for (let i = 0; i < rs.length; i++) sd = Math.max(sd, Math.abs(rs[i] - si[i]));
console.log(`SAM input resize: max diff ${sd.toExponential(1)} (normalized units), ${tPre.toFixed(0)} ms`);
const enc = await ort.InferenceSession.create("/home/claude/onnx_test/bt/sam_encoder_slim.onnx", opts);
const dec = await ort.InferenceSession.create("/home/claude/onnx_test/bt/sam_decoder_slim.onnx", opts);
t = performance.now();
const feats = await enc.run({ image: new ort.Tensor("float32", si, [1, 3, 1024, 1024]) });
const tEnc = (performance.now() - t) / 1000;
const taps = { ty: up(256, H), tx: up(256, W) };
function up(n, o) { const s = n / o, i0 = new Int32Array(o), i1 = new Int32Array(o), l1 = new Float32Array(o); for (let k = 0; k < o; k++) { let r = s * (k + .5) - .5; if (r < 0) r = 0; const a = Math.floor(r); i0[k] = a; i1[k] = a < n - 1 ? a + 1 : a; l1[k] = r - a; } return { i0, i1, l1 }; }
let sameBest = 0, maxAreaDiff = 0; t = performance.now();
for (let k = 0; k < boxes.length; k++) {
  const [x0, y0, x1, y1] = boxes[k];
  const out = await dec.run({ ...feats, point_coords: new ort.Tensor("float32", new Float32Array([x0 * 1024 / W, y0 * 1024 / H, x1 * 1024 / W, y1 * 1024 / H]), [1, 2, 2]), point_labels: new ort.Tensor("int32", new Int32Array([2, 3]), [1, 2]) });
  const s = out.scores.data; let b = 0; for (let i = 1; i < 3; i++) if (s[i] > s[b]) b = i;
  const m = maskCrop(out.masks.data, b * 65536, H, W, taps);
  if (b === ref.sam[k].best) sameBest++;
  maxAreaDiff = Math.max(maxAreaDiff, Math.abs((m ? m.area : 0) - ref.sam[k].area));
}
console.log(`SAM (untrained weights): encode ${tEnc.toFixed(1)} s, ${((performance.now() - t) / boxes.length).toFixed(0)} ms per box; same mask chosen ${sameBest}/${boxes.length}; max mask-area difference ${maxAreaDiff} px`);
