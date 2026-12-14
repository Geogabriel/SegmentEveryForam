"""Open SegmentEveryForam in its own window on this computer (the desktop launcher).

Run it from the SegmentEveryForam environment::

    python desktop_app.py

or make a double-click shortcut once with ``python tools/make_desktop_shortcut.py``.

The app runs on this computer, on its GPU if PyTorch can use one and otherwise
on the CPU (see "Run on your own computer" in the README). Images never leave
the computer, and nothing is needed online after the first model download.
With pywebview installed (``pip install pywebview``) the app opens in its own
window; without it, it opens in the default web browser. Closing the window
stops the app.
"""
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

# No usage statistics: the app runs offline and keeps everything on this computer.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
ROOT = Path(__file__).resolve().parent
TITLE = "SegmentEveryForam"
CACHE = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
LOG = CACHE / "desktop_app.log"

STARTING_PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body {margin:0; height:100vh; display:flex; align-items:center; justify-content:center;
      background:#0b0f10; color:#e6eeee; font-family:system-ui, sans-serif}
.box {text-align:center} h1 {font-weight:600; margin:0 0 12px}
p {color:#9fb0b0; margin:6px 0} .dot {display:inline-block; width:10px; height:10px; margin:0 4px;
border-radius:50%; background:#14b8a6; animation:pulse 1.2s infinite ease-in-out}
.dot:nth-child(2){animation-delay:.2s} .dot:nth-child(3){animation-delay:.4s}
@keyframes pulse {0%,80%,100%{opacity:.2} 40%{opacity:1}}
</style></head><body><div class="box"><h1>SegmentEveryForam</h1>
<p>Starting on this computer&hellip;</p><p><span class="dot"></span><span class="dot"></span><span class="dot"></span></p>
<p style="font-size:13px">The first start can take a minute; later starts are quicker.</p></div></body></html>"""


def free_port(preferred=7860):
    """The preferred port if it is free on this computer, otherwise any free one."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return probe.getsockname()[1]
    raise RuntimeError("No free port on 127.0.0.1.")


def wait_until_up(url, timeout=300, interval=0.5):
    """Wait until the app answers at url; return False if it has not after timeout seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5):
                return True
        except (URLError, OSError):
            time.sleep(interval)
    return False


def start_app(port):
    """Start the web app on 127.0.0.1:port without blocking; return the running Gradio app."""
    sys.path.insert(0, str(ROOT))
    import web_app

    app = web_app.build_app()
    # The same theme, style and upload limit as web_app.launch().
    app.launch(theme=web_app.theme(), css=web_app.CSS, max_file_size="100mb", server_name="127.0.0.1",
               server_port=port, share=False, inbrowser=False, prevent_thread_lock=True, quiet=True)
    return app


def warm_up():
    """Load the models and run each once on a small blank image, in the background.

    The first segmentation after starting otherwise also waits for the models to
    load and for PyTorch to warm up (44 s instead of 17 s on example 3 on a laptop
    CPU). The models stay loaded, so this is done once per start.
    """
    try:
        import keras
        import numpy as np
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        import segmenteveryforam as sef
        import web_app

        started = time.perf_counter()
        unet, sam = web_app.models()
        blank = np.zeros((256, 256, 3), np.uint8)
        with keras.device(web_app.device()):
            sef.predict_image(blank, unet, I=256)
        SAM2ImagePredictor(sam).set_image(blank)
        logging.info("Models ready (%s, SAM 2.1 %s) after %.0f s", web_app.device(), web_app.sam_size(),
                     time.perf_counter() - started)
    except Exception:  # noqa: BLE001 - the app loads the models itself on first use
        logging.exception("Warming up the models failed; they will load on the first segmentation")


def open_in_browser(url):
    """Open the app in the default web browser and keep it running until Ctrl+C."""
    if not wait_until_up(url):
        logging.error("The app did not start; details are in %s", LOG)
        return
    webbrowser.open(url)
    print(f"SegmentEveryForam is running at {url}. Close this window or press Ctrl+C to stop it.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(LOG, encoding="utf-8")]
    if sys.stdout is not None:  # pythonw has no console
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers, force=True)
    if sys.stdout is None:  # keep the app's own messages too, for troubleshooting
        sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)
    # Started from the shortcut there is no console, so every error, and even a
    # crash inside a library, must end up in the log.
    import faulthandler
    faulthandler.enable(open(LOG, "a", encoding="utf-8"), all_threads=True)
    sys.excepthook = lambda kind, error, trace: logging.critical(
        "Stopped by an error", exc_info=(kind, error, trace))
    threading.excepthook = lambda args: logging.critical(
        "Stopped by an error in a background thread", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    logging.info("Python %s at %s", sys.version.split()[0], sys.executable)

    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    logging.info("Starting SegmentEveryForam at %s", url)
    started = {}

    def run():
        try:
            started["app"] = start_app(port)
            logging.info("The app is running")
        except Exception:  # noqa: BLE001 - shown in the window and the log
            logging.exception("The app did not start")
            started["error"] = True
            return
        warm_up()  # while the user picks an image

    threading.Thread(target=run, daemon=True).start()

    try:
        import webview
        logging.info("pywebview %s loaded", getattr(webview, "__version__", ""))
    except Exception:  # noqa: BLE001 - not installed, or its Windows parts (pythonnet, WebView2) failed
        logging.exception("pywebview could not be loaded")
        webview = None

    if webview is None:
        logging.info("pywebview is not installed, so the app opens in your web browser.")
        open_in_browser(url)
        return

    webview.settings["ALLOW_DOWNLOADS"] = True  # Export saves to the Downloads folder
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True  # GitHub and Cite links
    window = webview.create_window(TITLE, html=STARTING_PAGE, width=1440, height=920,
                                   min_size=(900, 600), zoomable=True, text_select=True)

    def load_when_ready():
        if wait_until_up(url) and not started.get("error"):
            logging.info("The app is up; showing it in the window")
            window.load_url(url)
        else:
            window.load_html(STARTING_PAGE.replace(
                "Starting on this computer&hellip;", "SegmentEveryForam could not start.").replace(
                "The first start can take a minute; later starts are quicker.", f"Details are in {LOG}"))

    # Windows (.NET) takes only .ico files for a window icon; a .png stops the program there.
    icon = ROOT / "docs" / "source" / "_static" / "images" / (
        "sef_icon.ico" if sys.platform == "win32" else "sef_icon.png")
    storage = CACHE / "window"  # keeps the light/dark choice between sessions
    logging.info("Opening the window")
    try:
        webview.start(load_when_ready, private_mode=False, storage_path=str(storage),
                      icon=str(icon) if icon.is_file() else None)
    except Exception:  # noqa: BLE001 - e.g. no window toolkit on Linux
        logging.exception("Could not open a window, so the app opens in your web browser instead.")
        open_in_browser(url)
        return
    logging.info("Window closed; stopping the app.")
    if started.get("app") is not None:
        started["app"].close()


if __name__ == "__main__":
    main()
