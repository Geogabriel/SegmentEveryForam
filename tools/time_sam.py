"""Time each step of SEF's detection on a GPU, and try batched SAM box prompts.

Run from the repository folder on a machine with a CUDA GPU (Colab is fine):

    python tools/time_sam.py path/to/image.tif

It runs the same steps as the web app's detection (U-Net, SAM image encoder,
one SAM box prompt per candidate, duplicate removal, outlines), timing each
one, and then the box prompts again in batches to see how much time batching
saves and whether it gives the same masks. Paste the printed summary back.

Nothing is changed in SEF; this only measures.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Same backend as the web app: Keras on PyTorch. Set before Keras is imported.
os.environ.setdefault("KERAS_BACKEND", "torch")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="Image to time (PNG, JPEG or TIFF)")
    parser.add_argument("--chunk-gb", type=float, default=2.0,
                        help="GPU memory to use per batch of box prompts, in GB (default 2)")
    args = parser.parse_args()

    import keras
    import torch
    from PIL import Image
    from skimage import measure
    from skimage.measure import regionprops
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    import segmenteveryforam as sef
    import web_app

    Image.MAX_IMAGE_PIXELS = None
    image = np.asarray(Image.open(args.image).convert("RGB"))
    height, width = image.shape[:2]

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    times = {}
    start = sync()
    unet, sam = web_app.models()
    times["load_models"] = sync() - start

    def run(record):
        """One detection, as sef.predict_with_box_prompts does it, timed step by step."""
        t = {}
        start = sync()
        with keras.device("cuda"):
            prediction = sef.predict_image(image, unet, I=256)
        t["unet"] = sync() - start

        start = time.perf_counter()
        components = measure.label(prediction[:, :, 1] >= 0.5, connectivity=1)
        regions = [r for r in regionprops(components) if r.area >= 50]
        t["find_candidates"] = time.perf_counter() - start

        start = sync()
        predictor = SAM2ImagePredictor(sam)
        predictor.set_image(image)
        t["sam_encoder"] = sync() - start

        boxes = []
        for region in regions:
            y0, x0, y1, x1 = region.bbox
            boxes.append([max(0, x0 - 4), max(0, y0 - 4), min(width - 1, x1 - 1 + 4), min(height - 1, y1 - 1 + 4)])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

        start = sync()
        proposals = []
        for box in boxes:
            masks, scores, _ = predictor.predict(box=box, multimask_output=True)
            index = int(np.argmax(scores))
            mask = masks[index].astype(bool, copy=False)
            proposals.append((float(scores[index]), mask, int(mask.sum()), box))
        t["sam_prompts_one_by_one"] = sync() - start

        start = time.perf_counter()
        proposals = [p for p in proposals if p[2] and p[2] >= 400]
        kept = []
        for proposal in sorted(proposals, key=lambda entry: entry[0], reverse=True):
            _, mask, area, _ = proposal
            for _, other, other_area, _ in kept:
                intersection = np.count_nonzero(mask & other)
                if intersection / (area + other_area - intersection) >= 0.7:
                    break
            else:
                kept.append(proposal)
        t["remove_duplicates"] = time.perf_counter() - start

        start = time.perf_counter()
        from rasterio.features import shapes
        from rasterio.transform import Affine
        for _, mask, _, _ in kept:
            ys, xs = np.nonzero(mask)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            crop = mask[y0:y1, x0:x1]
            list(shapes(crop.astype(np.uint8), mask=crop, transform=Affine.translation(x0 - 0.5, y0 - 0.5)))
        t["outlines"] = time.perf_counter() - start

        if record:
            times.update(t)
            times["candidates"] = len(boxes)
            times["specimens"] = len(kept)
        return predictor, boxes

    # The first run includes one-off CUDA start-up costs, so time the second.
    run(record=False)
    predictor, boxes = run(record=True)

    # Reference masks, one prompt at a time (the current method).
    reference = []
    for box in boxes:
        masks, scores, _ = predictor.predict(box=box, multimask_output=True)
        reference.append(masks[int(np.argmax(scores))].astype(bool))

    # Batched: many boxes per call; pick the best mask on the GPU and copy only
    # the region around its box back to the CPU.
    bytes_per_box = 3 * height * width * 5  # float logits plus the boolean masks
    chunk = max(1, int(args.chunk_gb * 1e9 / bytes_per_box))
    batched = []
    start = sync()
    torch.set_grad_enabled(False)  # predictor.predict does this itself; the internal calls below do not
    for first in range(0, len(boxes), chunk):
        part = boxes[first:first + chunk]
        _, _, _, prepared = predictor._prep_prompts(None, None, part, None, True)
        masks, scores, _ = predictor._predict(None, None, prepared, None, multimask_output=True)
        best = scores.argmax(dim=1)
        for k, box in enumerate(part):
            x0, y0, x1, y1 = box
            pad = 0.25 * max(x1 - x0, y1 - y0)
            cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            cx1, cy1 = int(min(width, x1 + pad + 1)), int(min(height, y1 + pad + 1))
            crop = masks[k, best[k], cy0:cy1, cx0:cx1].cpu().numpy()
            batched.append((crop, (cx0, cy0, cx1, cy1)))
        del masks, scores
    times["sam_prompts_batched"] = sync() - start
    times["batch_size"] = chunk

    identical, worst = 0, 0
    for full, (crop, (cx0, cy0, cx1, cy1)) in zip(reference, batched):
        rebuilt = np.zeros_like(full)
        rebuilt[cy0:cy1, cx0:cx1] = crop
        differing = int(np.count_nonzero(rebuilt != full))
        identical += differing == 0
        worst = max(worst, differing / max(1, full.sum()))
    times["batched_masks_identical"] = f"{identical} of {len(reference)}"
    times["batched_worst_difference_percent"] = round(100 * worst, 3)

    times["gpu"] = torch.cuda.get_device_name(0)
    times["megapixels"] = round(height * width / 1e6, 1)
    steps = ["load_models", "unet", "find_candidates", "sam_encoder", "sam_prompts_one_by_one",
             "remove_duplicates", "outlines"]
    total = sum(times[step] for step in steps[1:])
    print(f"\n{Path(args.image).name}: {width} x {height} px ({times['megapixels']} MP) on {times['gpu']}")
    print(f"{times['candidates']} candidates, {times['specimens']} specimens kept\n")
    for step in steps:
        share = "" if step == "load_models" else f"  {100 * times[step] / total:4.0f}%"
        print(f"  {step:24s} {times[step]:7.2f} s{share}")
    print(f"  {'total after loading':24s} {total:7.2f} s\n")
    print(f"  sam_prompts_batched      {times['sam_prompts_batched']:7.2f} s  (batches of {chunk}; "
          f"masks identical for {times['batched_masks_identical']}, "
          f"worst difference {times['batched_worst_difference_percent']}% of a mask)")
    print("\nPaste this line back:")
    print(json.dumps({key: round(value, 3) if isinstance(value, float) else value for key, value in times.items()}))


if __name__ == "__main__":
    main()
