"""Spectrum curves: control points, interpolation, built-in noise colors and saved presets.

A curve is a list of (frequency in Hz, level in dB) control points. Between points the level follows a
monotone cubic (PCHIP) in log-frequency, so it never overshoots the points; beyond the ends it stays flat.
Levels are relative: the engine rescales the whole curve to a fixed loudness.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

F_MIN, F_MAX = 20.0, 20000.0
DB_MIN, DB_MAX = -40.0, 40.0
MIN_GAP_OCT = 1 / 24  # how close two control points may get, in octaves

# Third-octave band centers (ISO 266): the grid that freehand drawing snaps to.
THIRD_OCTAVES = [
    20,
    25,
    31.5,
    40,
    50,
    63,
    80,
    100,
    125,
    160,
    200,
    250,
    315,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
    16000,
    20000,
]

Points = list[tuple[float, float]]


def _end_slope(h0: float, h1: float, m0: float, m1: float) -> float:
    """PCHIP slope at an end point (the three-point formula, kept shape-preserving)."""
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if np.sign(d) != np.sign(m0):
        return 0.0
    if np.sign(m0) != np.sign(m1) and abs(d) > abs(3 * m0):
        return 3 * m0
    return d


def interpolate(points: Points, freqs) -> np.ndarray:
    """Level in dB of the curve at each frequency."""
    x = np.log2([f for f, _ in points])
    y = np.array([db for _, db in points], dtype=float)
    xq = np.clip(np.log2(np.maximum(np.asarray(freqs, dtype=float), 1e-3)), x[0], x[-1])
    n = len(x)
    if n == 1:
        return np.full(xq.shape, y[0])
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.full(n, d[0])
    if n > 2:
        w1 = 2 * h[1:] + h[:-1]
        w2 = h[1:] + 2 * h[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, mean, 0.0)
        m[0] = _end_slope(h[0], h[1], d[0], d[1])
        m[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2)
    t = (xq - x[i]) / h[i]
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1) * y[i]
        + (t3 - 2 * t2 + t) * h[i] * m[i]
        + (3 * t2 - 2 * t3) * y[i + 1]
        + (t3 - t2) * h[i] * m[i + 1]
    )


def tilt(points: Points) -> tuple[float, float]:
    """Best-fit slope in dB per octave over 20 Hz - 20 kHz, and the RMS distance of the curve from it."""
    f = np.geomspace(F_MIN, F_MAX, 96)
    x = np.log2(f / 1000)
    y = interpolate(points, f)
    slope, offset = np.polyfit(x, y, 1)
    return float(slope), float(np.sqrt(np.mean((y - slope * x - offset) ** 2)))


def a_weighting_db(freqs) -> np.ndarray:
    """IEC 61672 A-weighting in dB (0 dB at 1 kHz)."""
    f2 = np.asarray(freqs, dtype=float) ** 2
    ra = (12194.0**2 * f2**2) / (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    )
    return 20 * np.log10(np.maximum(ra, 1e-12)) + 2.0


def _clamp_db(db: float) -> float:
    return min(max(db, DB_MIN), DB_MAX)


def sanitize(raw) -> Points:
    """Valid, sorted control points from anything (a saved file may have been edited by hand)."""
    pts = []
    for p in raw or []:
        try:
            f, db = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(f) and math.isfinite(db):
            pts.append((min(max(f, F_MIN), F_MAX), _clamp_db(db)))
    pts.sort()
    out: Points = []
    for f, db in pts:
        if not out or math.log2(f / out[-1][0]) >= MIN_GAP_OCT:
            out.append((f, db))
    return out if len(out) >= 2 else [(F_MIN, 0.0), (F_MAX, 0.0)]


def same(a: Points | None, b: Points | None) -> bool:
    """Equal up to the rounding used when saving."""
    if a is None or b is None or len(a) != len(b):
        return False
    return all(abs(fa - fb) < 0.06 and abs(da - db) < 0.006 for (fa, da), (fb, db) in zip(a, b))


def tilted(points: Points, db_per_oct: float) -> Points:
    """The curve rotated around 1 kHz: negative is darker, positive is brighter."""
    return [(f, _clamp_db(db + db_per_oct * math.log2(f / 1000))) for f, db in points]


def smoothed(points: Points) -> Points:
    """Each inner point pulled toward its neighbours, to tame a jagged freehand curve."""
    if len(points) < 3:
        return list(points)
    inner = [
        (points[i][0], 0.25 * points[i - 1][1] + 0.5 * points[i][1] + 0.25 * points[i + 1][1])
        for i in range(1, len(points) - 1)
    ]
    return [points[0], *inner, points[-1]]


def pack(points: Points) -> list[list[float]]:
    return [[round(f, 1), round(db, 2)] for f, db in points]


# Built-in spectrums. The noise colors are straight lines; levels are relative to 1 kHz.
_ANCHORS = [20, 50, 125, 315, 800, 2000, 5000, 12500, 20000]


def _slope(db_per_oct: float) -> Points:
    return [(float(f), round(db_per_oct * math.log2(f / 1000), 2)) for f in _ANCHORS]


BUILTIN: dict[str, Points] = {
    "White": _slope(0),
    "Pink": _slope(-3),
    "Brown": _slope(-6),
    "Blue": _slope(3),
    "Violet": _slope(6),
    # Inverse of the 40-phon equal-loudness contour (ISO 226), clamped at +36 dB: roughly equally loud
    # at every frequency.
    "Grey": [
        (20.0, 36.0),
        (63.0, 33.1),
        (125.0, 20.6),
        (250.0, 10.4),
        (500.0, 3.0),
        (1000.0, 0.0),
        (1600.0, 2.5),
        (3150.0, -4.4),
        (5000.0, 0.0),
        (8000.0, 11.8),
        (10000.0, 14.3),
        (12500.0, 11.5),
        (20000.0, 14.0),
    ],
    "Deep brown": [
        (20.0, 30.0),
        (50.0, 28.0),
        (125.0, 22.0),
        (315.0, 14.0),
        (800.0, 4.0),
        (2000.0, -10.0),
        (5000.0, -24.0),
        (12500.0, -36.0),
        (20000.0, -40.0),
    ],
    "Fan": [
        (20.0, 0.0),
        (50.0, 6.0),
        (125.0, 12.0),
        (315.0, 10.0),
        (800.0, 4.0),
        (2000.0, -2.0),
        (5000.0, -8.0),
        (12500.0, -18.0),
        (20000.0, -24.0),
    ],
    "Waterfall": [
        (20.0, 6.0),
        (50.0, 6.0),
        (125.0, 4.0),
        (315.0, 2.0),
        (800.0, 0.0),
        (2000.0, 2.0),
        (5000.0, 3.0),
        (12500.0, -6.0),
        (20000.0, -14.0),
    ],
}


# Storage, in ~/.config/noise-generator/
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "noise-generator"


def load_json(name: str, default):
    try:
        return json.loads((CONFIG_DIR / name).read_text())
    except (OSError, ValueError):
        return default


def save_json(name: str, data) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(CONFIG_DIR / name)


def load_presets() -> list[dict]:
    data = load_json("presets.json", {})
    out = []
    for p in data.get("presets", []) if isinstance(data, dict) else []:
        if isinstance(p, dict) and isinstance(p.get("name"), str) and p["name"].strip():
            out.append({"name": p["name"].strip(), "points": sanitize(p.get("points"))})
    return out


def save_presets(presets: list[dict]) -> None:
    save_json(
        "presets.json", {"presets": [{"name": p["name"], "points": pack(p["points"])} for p in presets]}
    )
