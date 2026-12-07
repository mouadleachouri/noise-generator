# Noise Generator

Play noise whose spectrum you shape by hand, and keep the spectrums you like.

## Use

- **Drag a point** to move it; hold **Shift** to keep its frequency.
- **Drag on empty space** to draw the curve freehand (it snaps to third-octave bands).
- **Double-click** adds a point, **right-click** removes one.
- **Darker / Brighter** tilt the whole curve by 1 dB per octave around 1 kHz; **Smooth** tames a jagged drawing.
- **Space** plays or stops, **Ctrl+Z / Ctrl+Shift+Z** undo and redo, **Ctrl+S** saves, **Ctrl+Shift+S** saves under a new name.
- Saved spectrums: right-click one to rename it or overwrite it with the current curve.
- The sleep timer stops the noise with a 30 s fade-out.

The curve color follows the noise it is closest to (brown, pink, white, blue, violet), and
"Show what is playing" overlays the measured output spectrum on the curve.

## How it works

`engine.py` synthesizes the noise in the frequency domain: each 8192-sample frame is a fresh complex Gaussian
spectrum times the target magnitude, inverse-FFT'd and overlap-added under a sqrt-Hann window (50% overlap,
squared windows sum to one, so the level is constant and curve edits crossfade in about 85 ms). The output is
normalized to a fixed A-weighted loudness, capped at -13 dBFS RMS, so switching spectrums does not jump in
volume, with a 15 Hz high-pass against subsonic rumble.

Between control points the curve is a monotone cubic (PCHIP) in log-frequency (`spectrum.py`).

## Files

- `app.py` window, presets, playback controls; `editor.py` the curve editor; `engine.py` audio; `spectrum.py` curve maths and storage
- Saved spectrums: `~/.config/noise-generator/presets.json` (plain JSON: `[frequency Hz, level dB]` points)
- Last session (curve, volume, options): `~/.config/noise-generator/state.json`

## Install

`./install.sh` runs `uv sync`, writes `~/.local/share/applications/noise-generator.desktop` and links it on
the desktop. Run it again after moving the folder.
