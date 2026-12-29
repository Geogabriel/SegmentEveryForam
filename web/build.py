"""Build index.html: the tested modules and the app inlined into one page (works from a file or a web server)."""
import re
from pathlib import Path
here = Path(__file__).parent / "src"
parts = []
for name in ("sef_core.mjs", "sef_measure.mjs", "sef_scalebar.mjs", "sef_edit.mjs", "sef_export.mjs", "app.mjs"):
    code = (here / name).read_text()
    code = re.sub(r'^import .*? from "\./sef_\w+\.mjs";\n', "", code, flags=re.M)
    parts.append(f"/* ---- {name} ---- */\n" + re.sub(r"^export ", "", code, flags=re.M))
page = (here / "index_template.html").read_text().replace("__MODULES__", "\n".join(parts)).replace("__ORT__", "1.31.1")
(Path(__file__).parent / "index.html").write_text(page)
print(len(page), "bytes")
