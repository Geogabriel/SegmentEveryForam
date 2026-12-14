"""Put a SegmentEveryForam shortcut on the desktop: double-click it to open the app.

Run this once from the repository root, with the SegmentEveryForam
environment activated::

    python tools/make_desktop_shortcut.py

The shortcut starts ``desktop_app.py`` in this environment. It works with a
Conda environment (Anaconda or Miniconda) or any Python environment.

- Windows: a "SegmentEveryForam" shortcut with the app's icon, and the small
  ``SegmentEveryForam.bat`` it runs, kept in the repository folder.
- macOS: ``SegmentEveryForam.command`` on the desktop.
- Linux: ``SegmentEveryForam.desktop`` on the desktop (and in the applications menu).

Run it again after moving the repository or the environment.
"""
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "desktop_app.py"
ICONS = ROOT / "docs" / "source" / "_static" / "images"
NAME = "SegmentEveryForam"


def conda_paths(environ=os.environ):
    """(Conda base folder, environment folder) when running in a Conda environment, else (None, None)."""
    prefix = environ.get("CONDA_PREFIX")
    conda_exe = environ.get("CONDA_EXE")
    if not prefix or not conda_exe:
        return None, None
    return Path(conda_exe).resolve().parents[1], Path(prefix)


def desktop_folder(system=None):
    """The user's desktop folder."""
    system = system or platform.system()
    if system == "Windows":
        try:  # the real Desktop, also when OneDrive has moved it
            output = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                capture_output=True, text=True, check=True).stdout.strip()
            if output:
                return Path(output)
        except (OSError, subprocess.CalledProcessError):
            pass
    elif system == "Linux":
        try:
            output = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True,
                                    check=True).stdout.strip()
            if output:
                return Path(output)
        except (OSError, subprocess.CalledProcessError):
            pass
    return Path.home() / "Desktop"


def windows_batch(python, base=None, env=None):
    """Text of the .bat file: activate the environment if it is Conda, then start the app without a console."""
    pythonw = Path(python).with_name("pythonw.exe")
    lines = ["@echo off", f'cd /d "{ROOT}"']
    if base is not None:  # activation sets the DLL paths PyTorch, GDAL and others need
        lines.append(f'call "{base / "Scripts" / "activate.bat"}" "{env}"')
    elif (Path(python).parent / "Library" / "bin").exists():
        # A Conda-style environment without conda to activate it (the one-click
        # installer's micromamba): put its DLL folders on PATH as activation would.
        prefix = Path(python).parent
        folders = [prefix, prefix / "Library" / "mingw-w64" / "bin", prefix / "Library" / "usr" / "bin",
                   prefix / "Library" / "bin", prefix / "Scripts", prefix / "bin"]
        lines.append('set "PATH=' + ";".join(str(folder) for folder in folders) + ';%PATH%"')
    lines.append(f'start "" "{pythonw}" "{APP}"')
    return "\r\n".join(lines) + "\r\n"


def unix_script(python, base=None, env=None):
    """Text of the macOS .command or Linux start script."""
    lines = ["#!/bin/bash", f'cd "{ROOT}"']
    if base is not None:
        lines += [f'source "{base / "etc" / "profile.d" / "conda.sh"}"', f'conda activate "{env}"',
                  'exec python desktop_app.py']
    else:
        lines.append(f'exec "{python}" desktop_app.py')
    return "\n".join(lines) + "\n"


def linux_entry(script):
    return "\n".join([
        "[Desktop Entry]", "Type=Application", f"Name={NAME}",
        "Comment=Segment every foraminifer on a microscope image",
        f"Exec={script}", f"Icon={ICONS / 'sef_icon.png'}", "Terminal=false",
        "Categories=Science;Education;", ""])


def make_windows(desktop, python, base, env):
    batch = ROOT / f"{NAME}.bat"
    batch.write_text(windows_batch(python, base, env), encoding="utf-8")
    link = desktop / f"{NAME}.lnk"
    # A real shortcut (not the .bat itself) so it can carry the icon and start minimised.
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:SEF_LINK);"
        "$s.TargetPath = $env:SEF_BATCH; $s.WorkingDirectory = $env:SEF_ROOT;"
        "$s.IconLocation = $env:SEF_ICON; $s.WindowStyle = 7;"
        "$s.Description = 'SegmentEveryForam'; $s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True,
                   env={**os.environ, "SEF_LINK": str(link), "SEF_BATCH": str(batch), "SEF_ROOT": str(ROOT),
                        "SEF_ICON": str(ICONS / "sef_icon.ico")})
    return link


def make_macos(desktop, python, base, env):
    command = desktop / f"{NAME}.command"
    command.write_text(unix_script(python, base, env), encoding="utf-8")
    command.chmod(command.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return command


def make_linux(desktop, python, base=None, env=None):
    script = ROOT / f"{NAME}.sh"
    script.write_text(unix_script(python, base, env), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    entry = linux_entry(script)
    places = [desktop / f"{NAME}.desktop",
              Path.home() / ".local" / "share" / "applications" / f"{NAME}.desktop"]
    for place in places:
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_text(entry, encoding="utf-8")
        place.chmod(place.stat().st_mode | stat.S_IXUSR)
    return places[0]


def main():
    base, env = conda_paths()
    python = Path(sys.executable)
    desktop = desktop_folder()
    desktop.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    make = {"Windows": make_windows, "Darwin": make_macos}.get(system, make_linux)
    made = make(desktop, python, base, env)
    print(f"Made {made}")
    print(f"It starts SegmentEveryForam from {ROOT}, in the environment at {env or python.parent}.")
    try:
        import webview  # noqa: F401
    except ImportError:
        print("Tip: install pywebview (python -m pip install pywebview) to open the app in its own "
              "window; without it, the app opens in your web browser.")


if __name__ == "__main__":
    main()
