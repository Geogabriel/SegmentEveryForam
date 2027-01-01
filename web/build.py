"""Build the browser app: index.html with the tested modules inlined (the page and, as text, its background
worker). The models come from the Hugging Face repository pinned in models.json (revision, sizes, SHA-256)."""
import json
import re
from pathlib import Path

here = Path(__file__).parent
src = here / "src"


def inline(names):
    parts = []
    for name in names:
        code = (src / name).read_text()
        code = re.sub(r'^import .*? from "\./sef_\w+\.mjs";\n', "", code, flags=re.M)
        parts.append(f"/* ---- {name} ---- */\n" + re.sub(r"^export ", "", code, flags=re.M))
    return "\n".join(parts)


config = json.loads((here / "models.json").read_text())
page = (src / "index_template.html").read_text()
# TIFF reading: pako's inflate (MIT and Zlib) and UTIF (MIT), as classic scripts that set the globals pako and UTIF.
vendor = "\n".join((here / "vendor" / name).read_text() for name in ["pako_inflate.min.js", "UTIF.js", "utif_patches.js"])
assert "</script" not in vendor
page = page.replace("__VENDOR__", vendor)
page = page.replace("__WORKER__", inline(["sef_core.mjs", "sef_worker.mjs"]))
page = page.replace("__MODULES__", inline(["sef_core.mjs", "sef_measure.mjs", "sef_scalebar.mjs", "sef_edit.mjs", "sef_export.mjs", "app.mjs"]))
page = page.replace("__ORT__", "1.31.1").replace("__MODEL_REVISION__", config["revision"]).replace("__MODEL_LIST__", json.dumps(config["models"]))
assert "</script" not in inline(["sef_core.mjs", "sef_worker.mjs"])
# index.html: one file, for opening from this computer. site/: the hosted version (GitHub Pages), which adds a
# small service worker that makes the page cross-origin isolated, so the processor path can use every core.
(here / "index.html").write_text(page)
site = here / "site"
site.mkdir(exist_ok=True)
coi = '<script src="coi-serviceworker.js"></script>\n'
(site / "index.html").write_text(page.replace("<head>\n", "<head>\n" + coi, 1))
(site / "coi-serviceworker.js").write_text((here / "vendor" / "coi-serviceworker.js").read_text())
(site / ".nojekyll").write_text("")
print(len(page), "bytes")
