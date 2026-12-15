"""Install everything SegmentEveryForam's app needs into the current environment.

The one-click installers (``installer/install_SEF.bat`` on Windows,
``installer/install_SEF.sh`` on macOS and Linux) make a private Python
environment, download SEF, and then run this script in that environment.
Run again, it updates an existing installation.

It installs:

- PyTorch: the CUDA build when an NVIDIA GPU is found (``nvidia-smi``), else
  the smaller CPU build (on Apple Silicon Macs, the standard build);
- the packages the app uses, without TensorFlow, which only the training
  functions need (about 500 MB saved);
- Meta's SAM 2 from GitHub, and SEF itself;
- the model checkpoints, so the first start works offline;
- a desktop shortcut (``tools/make_desktop_shortcut.py``).
"""
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APP_PACKAGES = [
    "numpy", "scipy", "pandas", "matplotlib", "pillow", "scikit-image", "scikit-learn",
    "opencv-python", "networkx", "rasterio", "roifile", "shapely", "rtree", "tqdm", "keras",
    "gradio>=6,<7", "pywebview",
]
SAM2 = "SAM-2 @ git+https://github.com/facebookresearch/sam2.git"
TORCH_CPU = "https://download.pytorch.org/whl/cpu"
TORCH_CUDA = "https://download.pytorch.org/whl/cu126"


def step(message):
    print(f"\n=== {message}", flush=True)


def pip(*args, env=None):
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args],
                   check=True, env=env)


def has_nvidia_gpu():
    """True when an NVIDIA driver answers (nvidia-smi lists a GPU)."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def torch_index(system=None, machine=None, nvidia=None, environ=os.environ):
    """Where to get PyTorch: the CUDA index for NVIDIA GPUs, the CPU index otherwise,
    or None (the standard PyPI build) on macOS, which has no CUDA build.

    SEF_TORCH_INDEX overrides it: an index address, or "pypi" for the standard
    build (for networks that block download.pytorch.org).
    """
    chosen = environ.get("SEF_TORCH_INDEX", "").strip()
    if chosen:
        return None if chosen.lower() == "pypi" else chosen
    system = system or platform.system()
    if system == "Darwin":
        return None
    nvidia = has_nvidia_gpu() if nvidia is None else nvidia
    return TORCH_CUDA if nvidia else TORCH_CPU


def main():
    if sys.version_info < (3, 10):
        sys.exit("SegmentEveryForam needs Python 3.10 or newer.")

    index = torch_index()
    step("Installing PyTorch (" + ("NVIDIA GPU build" if index == TORCH_CUDA else "CPU build"
                                   if index == TORCH_CPU else "standard build") + ")")
    pip("torch", "torchvision", *(["--index-url", index] if index else []))

    step("Installing the packages the app uses")
    pip(*APP_PACKAGES)

    step("Installing SAM 2 (Meta's Segment Anything 2)")
    # Its optional CUDA extension is not needed; building it would need a compiler.
    pip("--no-build-isolation", SAM2, env={**os.environ, "SAM2_BUILD_CUDA": "0"})

    step("Installing SegmentEveryForam")
    # --no-deps: the package lists TensorFlow for its training functions, which the app does not use.
    pip("--no-deps", "-e", str(ROOT))

    step("Downloading the models (about 200 MB on a CPU, 1 GB with an NVIDIA GPU)")
    os.environ.setdefault("KERAS_BACKEND", "torch")
    sys.path.insert(0, str(ROOT))
    try:
        import web_app

        web_app.checkpoints()
        print(f"Models ready: U-Net and SAM 2.1 {web_app.sam_size()}, for the {web_app.device().upper()}.")
    except Exception as error:  # noqa: BLE001 - the app downloads them on first use instead
        print(f"Could not download the models now ({error}). The app will download them on first use.")

    step("Making the desktop shortcut")
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_desktop_shortcut.py")], check=True)

    print("\nSegmentEveryForam is installed. Double-click SegmentEveryForam on your desktop to start it.")


if __name__ == "__main__":
    main()
