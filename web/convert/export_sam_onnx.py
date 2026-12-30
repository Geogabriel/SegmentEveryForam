"""Export SAM 2.1 Tiny to ONNX and check it against SAM 2's own predictor.

Step 2 of the browser test. Run it in the SEF environment (the desktop app's
installer sets one up), from the repository folder:

    python -m pip install onnx onnxruntime onnxslim
    python web/convert/export_sam_onnx.py

It writes sam_encoder.onnx (run once per image) and sam_decoder.onnx (run once
per box) to ./browser_test/, then runs SEF's U-Net on example 3 to get the same
boxes that detection uses, and compares, box by box, the mask SEF keeps (the
best of SAM's three) from PyTorch and from ONNX Runtime.

Options:
  --checkpoint PATH  SAM 2.1 Tiny weights (default: the desktop app's copy,
                     ~/.cache/segmenteveryforam/sam2.1_hiera_tiny.pt), or
                     "random" to test the export with untrained weights
  --image PATH       image to test (default: examples/forams_example_3.jpg)
  --out DIR          where to write the ONNX files and results (default: browser_test)
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

CACHE = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


class Encoder(torch.nn.Module):
    """1x3x1024x1024 normalized image -> the three feature maps SAM2ImagePredictor.set_image keeps."""

    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        self.sizes = [(256, 256), (128, 128), (64, 64)]

    def forward(self, image):
        backbone_out = self.sam.forward_image(image)
        _, vision_feats, _, _ = self.sam._prepare_backbone_features(backbone_out)
        if self.sam.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.sam.no_mem_embed
        feats = [feat.permute(1, 2, 0).reshape(1, -1, *size)
                 for feat, size in zip(vision_feats[::-1], self.sizes[::-1])][::-1]
        return feats[2], feats[0], feats[1]  # image_embed, high_res_0, high_res_1


class Decoder(torch.nn.Module):
    """Features + prompt points (in the 1024 px frame) -> 3 low-res mask logits and their scores.

    A box is two points with labels 2 and 3, as SAM2ImagePredictor._predict
    builds it; multimask_output=True, as SEF's detection asks.
    """

    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, image_embed, high_res_0, high_res_1, point_coords, point_labels):
        sparse, dense = self.sam.sam_prompt_encoder(
            points=(point_coords, point_labels), boxes=None, masks=None)
        masks, scores, _, _ = self.sam.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=self.sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
            repeat_image=True,  # identity for one box; lets one call take several boxes
            high_res_features=[high_res_0, high_res_1],
        )
        return masks, scores


def export(module, args, path, input_names, output_names, dynamic_axes):
    import onnx

    try:
        torch.onnx.export(module, args, str(path), input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=17, dynamo=False)
    except TypeError:  # older PyTorch without the dynamo argument
        torch.onnx.export(module, args, str(path), input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=17)
    import onnxslim

    model = onnx.load(str(path), load_external_data=True)
    # Fold the fixed-size shape arithmetic and branches the tracer leaves behind: ONNX Runtime
    # Web refuses the encoder's unfolded branch, whose two sides disagree on a shape.
    model = onnxslim.slim(model)
    onnx.save(model, str(path), save_as_external_data=False)  # one file: the browser cannot load external data
    for extra in path.parent.glob(path.name + ".data"):
        extra.unlink()
    return path


def sef_boxes(image, box_padding=4, min_grain_area=50):
    """The prompt boxes predict_with_box_prompts makes for this image."""
    from skimage import measure
    from skimage.measure import regionprops

    import segmenteveryforam as sef

    unet = sef.load_unet(str(CACHE / "best_val_loss.keras"))
    prediction = sef.predict_image(image, unet, I=256)
    components = measure.label(prediction[:, :, 1] >= 0.5, connectivity=1)
    height, width = components.shape
    boxes = []
    for region in regionprops(components):
        if region.area < min_grain_area:
            continue
        y0, x0, y1, x1 = region.bbox
        boxes.append([max(0, x0 - box_padding), max(0, y0 - box_padding),
                      min(width - 1, x1 - 1 + box_padding), min(height - 1, y1 - 1 + box_padding)])
    return np.array(boxes, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(CACHE / "sam2.1_hiera_tiny.pt"))
    parser.add_argument("--image", default="examples/forams_example_3.jpg")
    parser.add_argument("--out", default="browser_test")
    args = parser.parse_args()

    import onnxruntime as ort
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    random_weights = args.checkpoint == "random"
    torch.manual_seed(0)
    sam = build_sam2(CONFIG, None if random_weights else args.checkpoint, device="cpu").eval()
    predictor = SAM2ImagePredictor(sam)

    image = np.asarray(Image.open(args.image).convert("RGB"))
    height, width = image.shape[:2]
    start = time.perf_counter()
    predictor.set_image(image)
    t_torch_encode = time.perf_counter() - start
    pixels = predictor._transforms(image)[None]  # resized to 1024 x 1024 and normalized, as set_image does

    with torch.no_grad():
        encoder, decoder = Encoder(sam).eval(), Decoder(sam).eval()
        feats = encoder(pixels)
        coords0 = torch.tensor([[[10.0, 20.0], [300.0, 400.0]]])
        labels0 = torch.tensor([[2, 3]], dtype=torch.int32)
        enc_path = export(encoder, (pixels,), out / "sam_encoder.onnx", ["image"],
                          ["image_embed", "high_res_0", "high_res_1"], None)
        dec_path = export(decoder, (*feats, coords0, labels0), out / "sam_decoder.onnx",
                          ["image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"],
                          ["masks", "scores"],
                          {"point_coords": {0: "boxes", 1: "points"}, "point_labels": {0: "boxes", 1: "points"},
                           "masks": {0: "boxes"}, "scores": {0: "boxes"}})
    sizes = {p.name: round(p.stat().st_size / 1e6, 1) for p in (enc_path, dec_path)}
    print("exported", sizes, "MB")

    options = ort.SessionOptions()
    enc = ort.InferenceSession(str(enc_path), options, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(dec_path), options, providers=["CPUExecutionProvider"])
    start = time.perf_counter()
    onnx_feats = enc.run(None, {"image": pixels.numpy()})
    t_onnx_encode = time.perf_counter() - start
    names = ["image_embed", "high_res_0", "high_res_1"]
    torch_feats = [predictor._features["image_embed"], *predictor._features["high_res_feats"]]
    feat_diff = {n: float(np.abs(a.numpy() - b).max()) for n, a, b in zip(names, torch_feats, onnx_feats)}
    print("encoder features, max abs diff:", {k: f"{v:.1e}" for k, v in feat_diff.items()})

    if random_weights:
        rng = np.random.default_rng(0)
        x0, y0 = rng.uniform(0, width * 0.8, 20), rng.uniform(0, height * 0.8, 20)
        boxes = np.stack([x0, y0, x0 + rng.uniform(40, 200, 20), y0 + rng.uniform(40, 200, 20)], 1).astype(np.float32)
    else:
        boxes = sef_boxes(image)
    print("boxes:", len(boxes), "(SEF's U-Net)" if not random_weights else "(random, untrained-weights test)")

    rows, t_torch, t_onnx = [], 0.0, 0.0
    scale = np.array([1024 / width, 1024 / height, 1024 / width, 1024 / height], np.float32)
    feeds = dict(zip(names, onnx_feats))
    for box in boxes:
        start = time.perf_counter()
        masks_t, scores_t, _ = predictor.predict(box=box, multimask_output=True)
        t_torch += time.perf_counter() - start
        start = time.perf_counter()
        logits, scores_o = dec.run(None, {**feeds, "point_coords": (box * scale).reshape(1, 2, 2),
                                          "point_labels": np.array([[2, 3]], np.int32)})
        masks_o = F.interpolate(torch.from_numpy(logits), (height, width), mode="bilinear",
                                align_corners=False)[0].numpy() > 0.0
        t_onnx += time.perf_counter() - start
        i_t, i_o = int(np.argmax(scores_t)), int(np.argmax(scores_o[0]))
        a, b = masks_t[i_t].astype(bool), masks_o[i_o]
        union = np.logical_or(a, b).sum()
        rows.append(dict(same_choice=i_t == i_o, score_diff=float(np.abs(scores_t - scores_o[0]).max()),
                         iou=float(np.logical_and(a, b).sum() / union) if union else 1.0,
                         pixels_differ=int((a != b).sum()), mask_pixels=int(a.sum())))

    same = sum(r["same_choice"] for r in rows)
    ious = np.array([r["iou"] for r in rows])
    summary = dict(
        weights="random (untrained)" if random_weights else args.checkpoint,
        image=args.image, image_size=[height, width], onnx_mb=sizes, encoder_max_abs_diff=feat_diff,
        boxes=len(rows), same_mask_chosen=same, min_iou=float(ious.min()), median_iou=float(np.median(ious)),
        max_pixels_differ=max(r["pixels_differ"] for r in rows),
        median_mask_pixels=int(np.median([r["mask_pixels"] for r in rows])),
        empty_masks=sum(r["mask_pixels"] == 0 for r in rows),
        max_score_diff=max(r["score_diff"] for r in rows),
        seconds=dict(torch_encode=round(t_torch_encode, 2), onnx_encode=round(t_onnx_encode, 2),
                     torch_per_box=round(t_torch / len(rows), 3), onnx_per_box=round(t_onnx / len(rows), 3)),
        torch=torch.__version__, onnxruntime=ort.__version__, threads=torch.get_num_threads())
    (out / "sam_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
