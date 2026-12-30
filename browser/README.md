# SEF in the browser: feasibility test

Experiments for running SEF without a GPU or an install, in the visitor's
browser with ONNX Runtime Web. Nothing here is used by the app yet.

| Step | Script | Result |
|---|---|---|
| 1. U-Net to ONNX | `convert_unet_onnx.py` (TensorFlow backend) | `unet.onnx`, 8.7 MB. On example 3's 187 tiles, no pixel changes class; largest probability difference 3.7e-6 |
| 2. SAM 2.1 Tiny to ONNX | `browser_test_sam.py` (in the SEF environment, with the desktop app's Tiny weights) | `sam_encoder.onnx` 109 MB + `sam_decoder.onnx` 16.6 MB. On example 3, the same mask for all 36 boxes, 0 pixels different. CPU (14 threads): encode 1.32 s, 0.095 s per box (PyTorch: 1.28 s, 0.354 s) |
| 3. Test page in the browser | `sef_browser_test.html` (built from `page_template.html` and `sef_core.mjs` by `build_page.py`); open it in Chrome or Edge | In Node and headless Chrome, `sef_core.mjs` gives the same 36 boxes as Python on example 3 (U-Net probabilities within 3e-6), SAM's resized input within 1e-6 of PyTorch's, and the same mask for every box. On the author's laptop (Chrome 159, ONNX Runtime Web 1.31.1, real weights): 36 specimens; the 30 kept in the desktop app's export of the same detection match one to one, 29 identical to the pixel and one 1 px different (median IoU 1.0000). Detection 7.8 s on WebGPU (U-Net 4.6 s, SAM encode 1.6 s, 36 boxes 1.7 s) and 60.4 s on WebAssembly with one thread; the desktop app on the CPU took 15.3 s |

The ONNX files are not in git (the SAM encoder is over GitHub's 100 MB limit);
the scripts make them. `browser_test_sam.py` simplifies the SAM graphs with onnxslim: ONNX Runtime Web refuses the unsimplified encoder.

## Notes for a full build

- WebAssembly runs on the page's main thread here, so Chrome reports the page as unresponsive during a run. Set `ort.env.wasm.proxy = true` (or run in a Web Worker) to keep the page responsive.
- WebAssembly uses one thread on a page opened from a file. A hosted page sent with the cross-origin isolation headers (COOP and COEP) can use several.
- The first visit downloads about 165 MB of models; the browser can keep them (Cache Storage) for later visits.
