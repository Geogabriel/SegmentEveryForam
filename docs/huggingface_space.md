# Hosting the web app on a Hugging Face ZeroGPU Space

The browser prototype (`web_app.py`) is ready to run on a free
[ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) Space. ZeroGPU
lends the Space a GPU only while a visitor segments an image or adds a
specimen; each visitor has a daily allowance of GPU time.

## What the app does differently on a Space

Hugging Face sets `SPACE_ID` in a Space. When it is set, the app:

- downloads both checkpoints at startup but builds the models only inside the
  GPU functions, on the real GPU. In the main process ZeroGPU only emulates
  CUDA: building SAM 2 there fails (part of it picks its device itself), and
  Keras would create the U-Net's weights directly on CUDA, which breaks CUDA
  for every later GPU call. So Keras stays on the CPU in the main process
  (`KERAS_TORCH_DEVICE=cpu`), and the U-Net is built with
  `keras.device("cuda")` inside the GPU functions;
- runs the GPU steps, `detect_specimens` (U-Net and SAM box prompts),
  `sam_outline` (adding a specimen with one click) and `sam_box_outline` (adding
  one with a box), as `@spaces.GPU` functions. Detection reserves 20 s plus
  2 s per megapixel above 2.5 MP (at most 90 s); each prompt reserves 10 s.
  These come from measured times on the Space: 4–7 s for detection on
  0.7–2.8 MP images, under 6 s for a prompt. The `[timing]` lines in the
  Container log and `gpu_timing` in the processing log show the real times;
- lets Hugging Face choose the address and port.

Elsewhere (Colab, a local computer) nothing changes: without the `spaces`
package the GPU marker leaves the functions as they are.

Examples 1 and 2 open from stored masks, so they use no GPU time; example 3 runs the full segmentation (about 6 s of GPU time) to show the real workflow.

## Requirements

- A Hugging Face account that can host ZeroGPU Spaces: either PRO, or a free
  account with a verified email that is more than 30 days old.
- `huggingface_hub` for the `hf` command: `pip install -U huggingface_hub`.

## Steps

1. **Create the Space** at <https://huggingface.co/new-space>: name
   `SegmentEveryForam`, SDK **Gradio**, hardware **ZeroGPU**, visibility
   **Public**.
2. **Build its files** from the repository root:

   ```bash
   python tools/build_space.py
   ```

   This writes `space_build/` with `app.py` (a copy of `web_app.py`), the
   package, the examples, `requirements.txt` and the Space card `README.md`.
3. **Sign in** with a Hugging Face access token that can write (create one at
   <https://huggingface.co/settings/tokens>):

   ```bash
   hf auth login
   ```
4. **Upload** (replace `<user>` with your Hugging Face user name):

   ```bash
   hf upload <user>/SegmentEveryForam space_build . --repo-type space
   ```
5. **Watch the build** in the Space's *Logs* tab. Installing SAM 2 from
   GitHub takes a few minutes. At startup the models download from GitHub and
   Hugging Face.
6. **Check the Space**: open both examples (instant, no GPU), then upload an
   image and run segmentation, add a missed specimen, set the scale and
   export. Open `processing_log.json` in the ZIP; under `software` it should
   name the Space's GPU.
7. **Add a "Try it live" badge** to the GitHub README that links to the Space.

To update the Space later, repeat steps 2 and 4.

## If something goes wrong

- *Segmentation fails with `No CUDA GPUs are available`*: something touched
  the real CUDA driver in the main process at startup; the lines above that
  message in the log name it. Keep model building inside the GPU functions.
- *Segmentation stops with a time-out*: compare `gpu_step_s` in the `[timing]`
  lines with the reservation, and raise `detection_seconds` (or
  `PROMPT_SECONDS`) in `web_app.py`.
- *A visitor sees a GPU quota message*: ZeroGPU gives each visitor a daily
  allowance (2 minutes without a Hugging Face login, 5 with a free account,
  40 with PRO). A step starts only if the visitor has the reserved time left,
  but only the time actually used is charged. Visitors signed in to
  huggingface.co use their own account's allowance.
- *The build fails while installing SAM 2*: check the log for the error and the
  PyTorch version that was installed; ZeroGPU supports PyTorch 2.8 and later.
