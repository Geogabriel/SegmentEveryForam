"""Writes the TIFF test set for drive_tiff.mjs (tiffs/ and tiffs/ref.json): 16 kinds of TIFF made from example 3,
with the SHA-1 of the pixels the desktop app reads (segmenteveryforam.load_image) and of the file's own pixels
(tifffile; 16-bit reduced to its high byte). Needs Pillow, tifffile and imagecodecs; run with KERAS_BACKEND=torch."""
import glob, hashlib, json, os
import numpy as np, tifffile
import segmenteveryforam as sef
from PIL import Image

os.makedirs("tiffs", exist_ok=True)
src = Image.open(os.path.join(os.path.dirname(__file__), "..", "..", "examples", "forams_example_3.jpg")).convert("RGB")
a = np.array(src)
src.save("tiffs/rgb_none.tif"); src.save("tiffs/rgb_lzw.tif", compression="tiff_lzw")
src.save("tiffs/rgb_deflate.tif", compression="tiff_adobe_deflate"); src.save("tiffs/rgb_packbits.tif", compression="packbits")
src.save("tiffs/rgb_jpeg.tif", compression="jpeg", quality=90)  # the page refuses these with a message
src.convert("L").save("tiffs/grey8.tif"); src.convert("RGBA").save("tiffs/rgba.tif", compression="tiff_lzw")
src.quantize(256).save("tiffs/palette.tif"); src.save("tiffs/multipage.tif", save_all=True, append_images=[src.convert("L")])
tifffile.imwrite("tiffs/bigendian.tif", a, byteorder=">"); tifffile.imwrite("tiffs/tiled.tif", a, tile=(256, 256), compression="zlib")
tifffile.imwrite("tiffs/lzw_predictor.tif", a, compression="lzw", predictor=True); tifffile.imwrite("tiffs/lzw_tifffile.tif", a, compression="lzw")
tifffile.imwrite("tiffs/lzw_pred_grey.tif", a[..., 0], compression="lzw", predictor=True)
tifffile.imwrite("tiffs/lzw_pred_16.tif", a[..., 1].astype(np.uint16) * 257, compression="lzw", predictor=True)
tifffile.imwrite("tiffs/grey16.tif", a[..., 1].astype(np.uint16) * 257)
tifffile.imwrite("tiffs/grey12_in_16.tif", a[..., 1].astype(np.uint16) * 16)  # a 12-bit camera stored in 16 bits
tifffile.imwrite("tiffs/grey16_bigendian.tif", a[..., 1].astype(np.uint16) * 200, byteorder=">")
tifffile.imwrite("tiffs/rgb16.tif", a.astype(np.uint16) * 257)
ref = {}
for f in sorted(glob.glob("tiffs/*.tif")):
    name = os.path.basename(f)
    px = sef.load_image(f)
    t = np.array(Image.open(f).convert("RGB")) if name == "palette.tif" else tifffile.imread(f, key=0)
    if t.ndim == 2: t = np.repeat(t[..., None], 3, 2)
    if t.dtype == np.uint16: t = (t >> 8).astype(np.uint8)  # the file's high byte, for reference
    if t.shape[-1] == 4: t = t[..., :3]
    ref[name] = {"sha": hashlib.sha1(px.tobytes()).hexdigest(), "file_sha": hashlib.sha1(np.ascontiguousarray(t).tobytes()).hexdigest()}
json.dump(ref, open("tiffs/ref.json", "w"), indent=1)
print(len(ref), "TIFF files")
