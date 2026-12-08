"""Processing logs that record how a set of results was produced.

A log is a plain dictionary saved as JSON next to the exported measurements.
It records the software and model versions, the source image, what the
models found, what was changed by hand, and how the image was calibrated, so
that a result can be traced and repeated.
"""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

LOG_FORMAT = 1


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def software_versions():
    """Return the versions of SegmentEveryForam and the libraries it relies on."""
    from . import __version__

    versions = {
        "segmenteveryforam": __version__,
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "shapely": _version("shapely"),
        "scikit-image": _version("scikit-image"),
        "sam2": _version("SAM-2") or _version("sam2"),
    }
    if "keras" in sys.modules:
        keras = sys.modules["keras"]
        versions["keras"] = getattr(keras, "__version__", _version("keras"))
        try:
            versions["keras_backend"] = keras.backend.backend()
        except Exception:  # pragma: no cover - depends on the Keras install
            pass
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        versions["torch"] = torch.__version__
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
    return versions


def file_sha256(path, chunk_size=1 << 20):
    """Return the SHA-256 checksum of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_file(path):
    """Return a file's name, size and SHA-256 checksum."""
    path = Path(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def make_processing_log(**sections):
    """Build a processing log from named sections.

    Each keyword becomes a top-level entry, for example ``image``,
    ``models``, ``segmentation``, ``review``, ``calibration``, ``sample`` or
    ``export``. Sections set to None are left out. The creation time and
    software versions are added automatically.
    """
    log = {
        "log_format": LOG_FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": software_versions(),
    }
    log.update({name: value for name, value in sections.items() if value is not None})
    return log


def save_processing_log(log, path):
    """Write a processing log as indented UTF-8 JSON and return its path."""
    path = Path(path)
    path.write_text(json.dumps(log, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return path


def review_counts(initial, final):
    """Count masks kept from the models, added by hand and removed.

    Parameters
    ----------
    initial, final : list of shapely Polygon
        The masks after segmentation and the masks being exported.
    """
    initial_keys = {polygon.wkb for polygon in initial}
    final_keys = [polygon.wkb for polygon in final]
    kept = sum(key in initial_keys for key in final_keys)
    return {
        "masks_after_segmentation": len(initial_keys),
        "kept_from_segmentation": kept,
        "added_by_hand": len(final_keys) - kept,
        "removed": len(initial_keys) - kept,
        "exported": len(final_keys),
    }
