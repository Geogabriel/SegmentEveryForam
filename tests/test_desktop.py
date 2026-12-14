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
    monkeypatch.setattr(desktop_app.sys, "platform", "win32")
    fake = types.SimpleNamespace(settings={}, create_window=lambda *a, **k: object(),
                                 start=lambda *a, **k: seen.update(k))
    monkeypatch.setitem(sys.modules, "webview", fake)
    desktop_app.main()
    assert seen["icon"].endswith("sef_icon.ico")
    with Image.open(seen["icon"]) as icon:  # a real, multi-size Windows icon
        assert icon.format == "ICO" and (256, 256) in icon.info["sizes"]
