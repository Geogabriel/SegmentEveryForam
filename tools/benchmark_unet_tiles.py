"""Time the U-Net tile prediction at several batch sizes.

``predict_image`` cuts an image into 256-pixel tiles and predicts them in
batches. This script times it for each batch size, checks that every batch
size gives the same prediction as one tile at a time, and prints a table.

Usage, from the repository root (any device; a CUDA GPU is used if present)::

    python tools/benchmark_unet_tiles.py                 # example 1
    python tools/benchmark_unet_tiles.py my_image.jpg --batch-sizes 1 8 16 32 64
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "examples" / "forams_example_1.jpg")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 16, 32, 64])
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per batch size (median is reported)")
    args = parser.parse_args(argv)

    os.environ.setdefault("KERAS_BACKEND", "torch")  # as the notebooks and web app
    import statistics

    import keras
    import numpy as np

    import segmenteveryforam as sef

    device = "CPU"
    if keras.backend.backend() == "torch":
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)

    def synchronize():
        if device != "CPU":
            import torch
            torch.cuda.synchronize()

    image = sef.load_image(str(args.image))
    unet = sef.load_unet(ROOT / "models" / "best_val_loss.keras")
    sef.predict_image(image[:512, :512], unet, I=256, batch_size=max(args.batch_sizes))  # warm-up
    print(f"Keras backend: {keras.backend.backend()}; device: {device}; image: {args.image.name} {image.shape[1]}x{image.shape[0]}")

    reference, rows = None, []
    for batch_size in sorted(set(args.batch_sizes)):
        times = []
        for _ in range(args.repeats):
            synchronize()
            started = time.perf_counter()
            prediction = sef.predict_image(image, unet, I=256, batch_size=batch_size)
            synchronize()
            times.append(time.perf_counter() - started)
        if reference is None:
            reference = prediction
        difference = float(np.abs(prediction - reference).max())
        agreement = float((prediction.argmax(-1) == reference.argmax(-1)).mean() * 100)
        rows.append((batch_size, statistics.median(times), difference, agreement))

    base = rows[0][1]
    print(f"\n{'batch':>6} {'seconds':>8} {'speed-up':>9} {'max diff':>10} {'same class %':>13}")
    for batch_size, seconds, difference, agreement in rows:
        print(f"{batch_size:>6} {seconds:>8.2f} {base / seconds:>8.1f}x {difference:>10.1e} {agreement:>13.4f}")


if __name__ == "__main__":
    main()
