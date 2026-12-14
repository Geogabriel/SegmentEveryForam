#!/bin/bash
# SegmentEveryForam one-click installer for macOS and Linux.
# Run it with:  bash install_SEF.sh   (on macOS you can also double-click it after
# renaming it to install_SEF.command). It installs SegmentEveryForam for this user,
# in ~/SegmentEveryForam-app, without administrator rights, and puts a
# SegmentEveryForam shortcut on the desktop. Run it again to update.
# It downloads about 1-2 GB and takes 10-20 minutes the first time.
set -euo pipefail
SEF_HOME="${SEF_HOME:-$HOME/SegmentEveryForam-app}"
export MAMBA_ROOT_PREFIX="$SEF_HOME/mamba"
MAMBA="$SEF_HOME/micromamba"
ENV="$SEF_HOME/env"
REPO="$SEF_HOME/SegmentEveryForam"
REPO_URL="${SEF_REPO_URL:-https://github.com/Geogabriel/SegmentEveryForam.git}"
SEF_BRANCH="${SEF_BRANCH:-main}"

echo
echo "  SegmentEveryForam installer"
echo "  Installing into $SEF_HOME"
echo "  This takes 10-20 minutes the first time. Keep this window open."
echo
mkdir -p "$SEF_HOME"

if [ ! -x "$MAMBA" ]; then
  echo "=== Downloading micromamba, a small installer for Python"
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) platform=osx-arm64 ;;
    Darwin-*)     platform=osx-64 ;;
    Linux-aarch64|Linux-arm64) platform=linux-aarch64 ;;
    *)            platform=linux-64 ;;
  esac
  curl -fsSL -o "$MAMBA" "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$platform"
  chmod +x "$MAMBA"
fi

if [ ! -x "$ENV/bin/python" ]; then
  echo "=== Making a private Python environment"
  "$MAMBA" create -y -p "$ENV" -c conda-forge python=3.10 git pip
fi

if [ -d "$REPO/.git" ]; then
  echo "=== Updating SegmentEveryForam"
  # Fetch the chosen branch and move the installed copy to it, whatever it followed before.
  "$MAMBA" run -p "$ENV" git -C "$REPO" fetch --depth 1 origin "$SEF_BRANCH"
  "$MAMBA" run -p "$ENV" git -C "$REPO" reset --hard FETCH_HEAD
else
  echo "=== Downloading SegmentEveryForam"
  "$MAMBA" run -p "$ENV" git clone --depth 1 --branch "$SEF_BRANCH" "$REPO_URL" "$REPO"
fi

"$MAMBA" run -p "$ENV" python "$REPO/tools/install_app.py"

echo
echo "  Done. Double-click SegmentEveryForam on your desktop to start it."
echo
