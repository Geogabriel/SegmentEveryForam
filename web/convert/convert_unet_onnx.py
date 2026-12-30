"""Convert SEF's U-Net to ONNX and check it against Keras on every tile of an image.

Usage: python web/convert/convert_unet_onnx.py best_val_loss.keras forams_example_3.jpg unet.onnx

Runs on the TensorFlow backend, the one the U-Net was trained on, so the ONNX
model keeps TensorFlow's padding for the transposed convolutions (see
segmenteveryforam/keras_compat.py). The check uses the same 256 px tiles,
half-tile offsets and /255 scaling as segmenteveryforam.predict_image.
"""
import os
import sys
import time

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image  # noqa: E402

I = 256


def tiles_of(image):
    """Every tile predict_image sends to the model, in the same order."""
    pad_rows, pad_cols = I - image.shape[0] % I, I - image.shape[1] % I
    image = np.vstack((image, np.zeros((pad_rows, image.shape[1], 3))))
    image = np.hstack((image, np.zeros((image.shape[0], pad_cols, 3))))
    r, c, I2 = image.shape[0] // I, image.shape[1] // I, I // 2
    image = np.hstack((np.zeros((r * I, I2, 3)), image, np.zeros((r * I, I2, 3))))
    out = []
    for offset, count in ((0, c + 1), (I2, c)):
        inner = [slice(j * I2, (j + 2) * I2) for j in range(1, 2 * r - 2)]
        for i in range(count):
            cols = slice(i * I + offset, (i + 1) * I + offset)
            out += [image[rows, cols] for rows in inner]
        for rows in (slice(0, 2 * I2), slice((2 * r - 2) * I2, 2 * r * I2)):
            out += [image[rows, slice(i * I + offset, (i + 1) * I + offset)] for i in range(count)]
    return np.stack(out).astype(np.float32) / 255.0


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main(keras_path, image_path, onnx_path):
    model = keras.saving.load_model(keras_path, compile=False)
    print("input", model.input_shape, "output", model.output_shape)
    model(np.zeros((1, I, I, 3), np.float32))  # Keras exports only a model that has been called
    model.export(onnx_path, format="onnx", verbose=False)
    print("saved", onnx_path, f"{os.path.getsize(onnx_path) / 1e6:.1f} MB")

    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float64)
    batch = tiles_of(image)
    print("image", image.shape[:2], "tiles", len(batch))

    start = time.perf_counter()
    ref = np.concatenate([model.predict(batch[k:k + 16], verbose=0) for k in range(0, len(batch), 16)])
    t_keras = time.perf_counter() - start

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    start = time.perf_counter()
    got = np.concatenate([session.run(None, {name: batch[k:k + 16]})[0] for k in range(0, len(batch), 16)])
    t_onnx = time.perf_counter() - start

    p_ref, p_got = softmax(ref), softmax(got)
    print(f"logits: max abs diff {np.abs(ref - got).max():.2e}")
    print(f"probabilities: max abs diff {np.abs(p_ref - p_got).max():.2e}")
    print(f"pixels with a different class: {(p_ref.argmax(-1) != p_got.argmax(-1)).sum()} "
          f"of {p_ref[..., 0].size}")
    print(f"time on this machine, {len(batch)} tiles: Keras/TensorFlow {t_keras:.1f} s, "
          f"ONNX Runtime {t_onnx:.1f} s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
