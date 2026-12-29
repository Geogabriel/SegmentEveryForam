"""Build sef_browser_test.html from page_template.html and sef_core.mjs (one file, no server needed)."""
import re
from pathlib import Path

here = Path(__file__).parent
core = re.sub(r"^export ", "", (here / "sef_core.mjs").read_text(), flags=re.M)
page = (here / "page_template.html").read_text().replace("__CORE__", core).replace("__ORT__", "1.31.1")
(here / "sef_browser_test.html").write_text(page)
