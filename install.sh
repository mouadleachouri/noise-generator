#!/bin/sh
# Set up the Python environment, then add Noise Generator to the app menu and the desktop.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here" && uv sync --quiet

apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
cat > "$apps/noise-generator.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=Noise Generator
GenericName=Noise generator
Comment=Shape the spectrum of colored noise and keep the ones you like
Exec=$here/.venv/bin/python3 $here/app.py
Path=$here
Icon=$here/assets/icon.svg
Terminal=false
Categories=AudioVideo;Audio;
Keywords=noise;white;pink;brown;sleep;focus;spectrum;
StartupNotify=true
StartupWMClass=noise-generator
ENTRY

desktop="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [ -d "$desktop" ]; then
    ln -sf "$apps/noise-generator.desktop" "$desktop/noise-generator.desktop"
fi
update-desktop-database "$apps" 2>/dev/null || true
echo "Installed: $apps/noise-generator.desktop"
