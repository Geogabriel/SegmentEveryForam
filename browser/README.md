# SEF in the browser: feasibility test

Experiments for running SEF without a GPU or an install, in the visitor's
browser with ONNX Runtime Web. Nothing here is used by the app yet.

| Step | Script | Result |
|---|---|---|
| 1. U-Net to ONNX | `convert_unet_onnx.py` (TensorFlow backend) | `unet.onnx`, 8.7 MB. On example 3's 187 tiles, no pixel changes class; largest probability difference 3.7e-6 |
| 2. SAM 2.1 Tiny to ONNX | `browser_test_sam.py` (in the SEF environment, with the desktop app's Tiny weights) | `sam_encoder.onnx` 109 MB + `sam_decoder.onnx` 16.6 MB. On example 3, the same mask for all 36 boxes, 0 pixels different. CPU (14 threads): encode 1.32 s, 0.095 s per box (PyTorch: 1.28 s, 0.354 s) |
| 3. Test page in the browser | to do | |

The ONNX files are not in git (the SAM encoder is over GitHub's 100 MB limit);
the scripts make them.
