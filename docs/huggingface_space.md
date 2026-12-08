# Hosting the web app on a Hugging Face ZeroGPU Space

The browser prototype (`web_app.py`) is ready to run on a free
[ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) Space. ZeroGPU
lends the Space a GPU only while a visitor segments an image or adds a
specimen; each visitor has a daily allowance of GPU time.

## What the app does differently on a Space

Hugging Face sets `SPACE_ID` in a Space. When it is set, the app:

- tells Keras to use CUDA (`KERAS_TORCH_DEVICE=cuda`) and loads the U-Net and
  SAM 2.1 at startup, as ZeroGPU recommends. If that fails, they load on first
  use instead, and the log says so;
- runs the two GPU steps, `detect_specimens` (U-Net and SAM box prompts) and
  `sam_outline` (adding a missed specimen), as `@spaces.GPU` functions with
  60 s and 20 s limits;
- lets Hugging Face choose the address and port.

Elsewhere (Colab, a local computer) nothing changes: without the `spaces`
package the GPU marker leaves the functions as they are.

The examples open from stored masks, so they use no GPU time.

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

- *"Loading the models at startup failed"* in the log, but segmentation works:
  ZeroGPU's CUDA emulation did not accept a model at startup, so the models
  load inside the GPU function. It works, but the first segmentation of each
  worker is slower. Report the message so startup loading can be fixed.
- *Segmentation stops with a time-out*: very large or crowded images may need
  more than 60 s; raise `duration` on `detect_specimens` in `web_app.py`.
- *The build fails while installing SAM 2*: check the log for the error and the
  PyTorch version that was installed; ZeroGPU supports PyTorch 2.8 and later.
