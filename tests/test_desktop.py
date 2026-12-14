"""The desktop launcher and the shortcut maker."""
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import desktop_app  # noqa: E402
import make_desktop_shortcut as shortcut  # noqa: E402


def test_free_port_is_free():
    port = desktop_app.free_port(preferred=0)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def test_a_taken_preferred_port_gives_another():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        busy = taken.getsockname()[1]
        assert desktop_app.free_port(preferred=busy) != busy


def test_wait_until_up_gives_up():
    port = desktop_app.free_port(preferred=0)
    assert not desktop_app.wait_until_up(f"http://127.0.0.1:{port}/", timeout=1, interval=0.2)


def test_the_app_starts_and_answers():
    port = desktop_app.free_port(preferred=0)
    app = desktop_app.start_app(port)
    try:
        assert desktop_app.wait_until_up(f"http://127.0.0.1:{port}/", timeout=60)
    finally:
        app.close()


def test_windows_batch_activates_conda_and_starts_without_a_console():
    text = shortcut.windows_batch(Path("C:/conda/envs/sef/python.exe"), Path("C:/conda"), Path("C:/conda/envs/sef"))
    assert "activate.bat" in text and "C:/conda/envs/sef" in text.replace("\\", "/")
    assert "pythonw.exe" in text and "desktop_app.py" in text and text.endswith("\r\n")


def test_windows_batch_without_conda_runs_the_environment_python():
    text = shortcut.windows_batch(Path("C:/venv/Scripts/python.exe"))
    assert "activate.bat" not in text and "C:/venv/Scripts/pythonw.exe" in text.replace("\\", "/")


def test_unix_script_activates_conda():
    text = shortcut.unix_script(Path("/opt/conda/envs/sef/bin/python"), Path("/opt/conda"), Path("/opt/conda/envs/sef"))
    assert text.startswith("#!/bin/bash") and "conda.sh" in text and 'conda activate "/opt/conda/envs/sef"' in text


def test_conda_paths(monkeypatch):
    env = {"CONDA_PREFIX": "/opt/conda/envs/sef", "CONDA_EXE": "/opt/conda/bin/conda"}
    base, prefix = shortcut.conda_paths(env)
    assert base == Path("/opt/conda").resolve() and prefix == Path("/opt/conda/envs/sef")
    assert shortcut.conda_paths({}) == (None, None)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop entry")
def test_linux_shortcut(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(shortcut, "ROOT", tmp_path / "repo")
    (tmp_path / "repo").mkdir()
    made = shortcut.make_linux(tmp_path / "Desktop", Path(sys.executable))
    entry = made.read_text()
    assert "Exec=" in entry and "sef_icon.png" in entry and "Terminal=false" in entry
    assert (tmp_path / ".local" / "share" / "applications" / "SegmentEveryForam.desktop").is_file()
    assert (tmp_path / "repo" / "SegmentEveryForam.sh").stat().st_mode & 0o100


def test_without_a_window_the_app_opens_in_the_browser(monkeypatch, tmp_path):
    import types
    opened = []
    monkeypatch.setattr(desktop_app, "CACHE", tmp_path)
    monkeypatch.setattr(desktop_app, "LOG", tmp_path / "desktop_app.log")
    monkeypatch.setattr(desktop_app, "start_app", lambda port: None)
    monkeypatch.setattr(desktop_app, "warm_up", lambda: None)  # no real models in the background
    monkeypatch.setattr(desktop_app, "wait_until_up", lambda url, **kwargs: True)
    monkeypatch.setattr(desktop_app.webbrowser, "open", opened.append)
    monkeypatch.setattr(desktop_app.time, "sleep", lambda seconds: (_ for _ in ()).throw(KeyboardInterrupt))

    def broken_start(*args, **kwargs):
        raise RuntimeError("no window toolkit")
    fake = types.SimpleNamespace(settings={}, create_window=lambda *a, **k: object(), start=broken_start)
    monkeypatch.setitem(sys.modules, "webview", fake)
    desktop_app.main()
    assert len(opened) == 1 and opened[0].startswith("http://127.0.0.1:")
    assert fake.settings["ALLOW_DOWNLOADS"] is True


def test_the_window_icon_is_an_ico_on_windows(monkeypatch, tmp_path):
    import types
    from PIL import Image
    seen = {}
    monkeypatch.setattr(desktop_app, "CACHE", tmp_path)
    monkeypatch.setattr(desktop_app, "LOG", tmp_path / "desktop_app.log")
    monkeypatch.setattr(desktop_app, "start_app", lambda port: None)
    monkeypatch.setattr(desktop_app, "warm_up", lambda: None)  # no real models in the background
    monkeypatch.setattr(desktop_app.sys, "platform", "win32")
    fake = types.SimpleNamespace(settings={}, create_window=lambda *a, **k: object(),
                                 start=lambda *a, **k: seen.update(k))
    monkeypatch.setitem(sys.modules, "webview", fake)
    desktop_app.main()
    assert seen["icon"].endswith("sef_icon.ico")
    with Image.open(seen["icon"]) as icon:  # a real, multi-size Windows icon
        assert icon.format == "ICO" and (256, 256) in icon.info["sizes"]


def test_warm_up_loads_the_models_once_and_runs_them(monkeypatch, tmp_path):
    import numpy as np
    import web_app
    calls = []

    class Predictor:
        def __init__(self, sam):
            calls.append("sam predictor")

        def set_image(self, image):
            calls.append(("encode", image.shape))

    monkeypatch.setattr(web_app, "models", lambda: (calls.append("models") or "unet", "sam"))
    monkeypatch.setattr(web_app, "device", lambda: "cpu")
    monkeypatch.setattr(web_app, "sam_size", lambda: "tiny")
    import segmenteveryforam as sef
    monkeypatch.setattr(sef, "predict_image", lambda image, model, I: calls.append(("unet", image.shape, model)))
    monkeypatch.setattr("sam2.sam2_image_predictor.SAM2ImagePredictor", Predictor)
    desktop_app.warm_up()
    assert calls == ["models", ("unet", (256, 256, 3), "unet"), "sam predictor", ("encode", (256, 256, 3))]


def test_a_failed_warm_up_does_not_stop_the_app(monkeypatch, caplog):
    import web_app
    monkeypatch.setattr(web_app, "models", lambda: (_ for _ in ()).throw(RuntimeError("no checkpoint")))
    with caplog.at_level("ERROR"):
        desktop_app.warm_up()  # no exception
    assert "Warming up the models failed" in caplog.text


def test_models_are_built_once_when_two_threads_ask(monkeypatch):
    import threading
    import time
    import web_app
    built = []

    def slow_unet():
        built.append("unet")
        time.sleep(0.2)
        return "unet"
    web_app.unet_model.cache_clear()
    web_app.sam_model.cache_clear()
    monkeypatch.setattr(web_app, "unet_model", web_app.lru_cache(maxsize=1)(slow_unet))
    monkeypatch.setattr(web_app, "sam_model", web_app.lru_cache(maxsize=1)(lambda: "sam"))
    threads = [threading.Thread(target=web_app.models) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == ["unet"]


def test_windows_batch_for_a_micromamba_environment_sets_the_dll_folders(tmp_path):
    (tmp_path / "Library" / "bin").mkdir(parents=True)
    text = shortcut.windows_batch(tmp_path / "python.exe")
    assert "activate.bat" not in text
    path_line = next(line for line in text.splitlines() if line.startswith('set "PATH='))
    assert str(tmp_path / "Library" / "bin") in path_line and path_line.endswith(';%PATH%"')
    assert str(tmp_path / "pythonw.exe") in text


def test_installer_picks_the_pytorch_build():
    sys.path.insert(0, str(ROOT / "tools"))
    import install_app
    assert install_app.torch_index(system="Windows", nvidia=False) == install_app.TORCH_CPU
    assert install_app.torch_index(system="Linux", nvidia=True) == install_app.TORCH_CUDA
    assert install_app.torch_index(system="Darwin", nvidia=False) is None
    assert install_app.torch_index(environ={"SEF_TORCH_INDEX": "pypi"}) is None
    assert install_app.torch_index(environ={"SEF_TORCH_INDEX": "https://mirror/whl"}) == "https://mirror/whl"
    assert not any("tensorflow" in package for package in install_app.APP_PACKAGES)
