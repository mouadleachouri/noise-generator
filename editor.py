"""The spectrum editor: a log-frequency plot where the noise curve is shaped by hand.

Drag a point to move it (Shift keeps its frequency), drag across empty space to draw the curve freehand
(it snaps to third-octave bands), double-click to add a point, right-click a point to remove it.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

import spectrum as sp

ANALYZER_FREQS = np.geomspace(sp.F_MIN, sp.F_MAX, 160)
LOG_SPAN = math.log2(sp.F_MAX / sp.F_MIN)
GRID_F = [m * 10**e for e in range(1, 5) for m in range(1, 10) if sp.F_MIN <= m * 10**e <= sp.F_MAX]
LABELS = {
    20: "20 Hz",
    50: "50",
    100: "100",
    200: "200",
    500: "500",
    1000: "1k",
    2000: "2k",
    5000: "5k",
    10000: "10k",
    20000: "20k",
}
NARROW_LABELS = {20: "20 Hz", 100: "100", 1000: "1k", 10000: "10k", 20000: "20k"}
PLOT_BG = QColor("#0e0f13")
GRID = QColor("#1d2027")
GRID_STRONG = QColor("#30343e")
LABEL = QColor("#80858f")
INK = QColor("#e8e9ed")


def fmt_freq(f: float) -> str:
    return f"{f:.3g} Hz" if f < 999.5 else f"{f / 1000:.3g} kHz"


class SpectrumEditor(QWidget):
    changed = Signal()  # the points changed (also live, while dragging)
    historyChanged = Signal()  # undo or redo availability may have changed

    PAD_L, PAD_R, PAD_T, PAD_B = 48, 16, 12, 30
    HIT = 12

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(440, 280)
        self.points: sp.Points = [(sp.F_MIN, 0.0), (sp.F_MAX, 0.0)]
        self.color = QColor(INK)
        self.analyzer: np.ndarray | None = None
        self._undo: list[sp.Points] = []
        self._redo: list[sp.Points] = []
        self._drag: int | None = None
        self._stroke: dict[int, float] | None = None
        self._last: tuple[float, float] | None = None
        self._snapshot: sp.Points | None = None
        self._press = QPointF()
        self._hover: int | None = None
        self._mouse: QPointF | None = None

    # Public
    def set_points(self, points, undoable: bool = True) -> None:
        points = sp.sanitize(points)
        if points == self.points:
            return
        if undoable:
            self._remember(self.points)
        self.points = points
        self.update()
        self.changed.emit()

    def set_color(self, color: QColor) -> None:
        self.color = QColor(color)
        self.update()

    def set_analyzer(self, levels: np.ndarray | None) -> None:
        self.analyzer = levels
        self.update()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        if self._undo and self._snapshot is None:
            self._redo.append(self.points)
            self.points = self._undo.pop()
            self._after_history()

    def redo(self) -> None:
        if self._redo and self._snapshot is None:
            self._undo.append(self.points)
            self.points = self._redo.pop()
            self._after_history()

    def _after_history(self) -> None:
        self._hover = None
        self.update()
        self.changed.emit()
        self.historyChanged.emit()

    def _remember(self, points: sp.Points) -> None:
        self._undo.append(list(points))
        del self._undo[:-200]
        self._redo.clear()
        self.historyChanged.emit()

    # Geometry
    def _plot(self) -> QRectF:
        return QRectF(
            self.PAD_L,
            self.PAD_T,
            max(1.0, self.width() - self.PAD_L - self.PAD_R),
            max(1.0, self.height() - self.PAD_T - self.PAD_B),
        )

    def _x(self, f, r: QRectF):
        return r.left() + np.log2(np.asarray(f) / sp.F_MIN) / LOG_SPAN * r.width()

    def _y(self, db, r: QRectF):
        return r.top() + (sp.DB_MAX - np.asarray(db)) / (sp.DB_MAX - sp.DB_MIN) * r.height()

    def _f(self, x: float, r: QRectF) -> float:
        t = min(max((x - r.left()) / r.width(), 0.0), 1.0)
        return sp.F_MIN * 2 ** (t * LOG_SPAN)

    def _db(self, y: float, r: QRectF) -> float:
        t = min(max((y - r.top()) / r.height(), 0.0), 1.0)
        return sp.DB_MAX - t * (sp.DB_MAX - sp.DB_MIN)

    def _hit(self, pos: QPointF, r: QRectF) -> int | None:
        best, best_d = None, float(self.HIT)
        for i, (f, db) in enumerate(self.points):
            d = math.hypot(float(self._x(f, r)) - pos.x(), float(self._y(db, r)) - pos.y())
            if d <= best_d:
                best, best_d = i, d
        return best

    # Mouse
    def mousePressEvent(self, e) -> None:
        pos, r = e.position(), self._plot()
        i = self._hit(pos, r)
        if e.button() == Qt.MouseButton.RightButton:
            if i is not None and len(self.points) > 2:
                self._remember(self.points)
                self.points = self.points[:i] + self.points[i + 1 :]
                self._hover = None
                self.update()
                self.changed.emit()
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self._snapshot = list(self.points)
        self._press = pos
        if i is not None:
            self._drag = i
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self._stroke = {}
            self._last = (math.log2(self._f(pos.x(), r) / sp.F_MIN), self._db(pos.y(), r))

    def mouseMoveEvent(self, e) -> None:
        pos, r = e.position(), self._plot()
        self._mouse = pos
        if self._drag is not None:
            self._move_point(pos, r, bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        elif self._stroke is not None:
            if self._stroke or (pos - self._press).manhattanLength() >= 4:
                self._draw_to(pos, r)
        else:
            self._hover = self._hit(pos, r)
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._hover is not None else Qt.CursorShape.CrossCursor
            )
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self._snapshot is not None and self.points != self._snapshot:
            self._remember(self._snapshot)
        self._drag = self._stroke = self._last = self._snapshot = None
        self._hover = self._hit(e.position(), self._plot())
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if self._hover is not None else Qt.CursorShape.CrossCursor
        )
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        pos, r = e.position(), self._plot()
        if e.button() != Qt.MouseButton.LeftButton or self._hit(pos, r) is not None:
            return
        f, db = self._f(pos.x(), r), self._db(pos.y(), r)
        if any(abs(math.log2(f / g)) < sp.MIN_GAP_OCT for g, _ in self.points):
            return
        self._remember(self.points)
        self.points = sorted([*self.points, (f, db)])
        self._hover = self._hit(pos, r)
        self.update()
        self.changed.emit()

    def leaveEvent(self, _e) -> None:
        self._mouse = None
        self._hover = None
        self.update()

    def _move_point(self, pos: QPointF, r: QRectF, keep_freq: bool) -> None:
        i, pts = self._drag, list(self.points)
        f = pts[i][0] if keep_freq else self._f(pos.x(), r)
        gap = 2**sp.MIN_GAP_OCT
        lo = pts[i - 1][0] * gap if i > 0 else sp.F_MIN
        hi = pts[i + 1][0] / gap if i < len(pts) - 1 else sp.F_MAX
        pts[i] = (min(max(f, lo), hi), self._db(pos.y(), r))
        if pts != self.points:
            self.points = pts
            self.changed.emit()

    def _draw_to(self, pos: QPointF, r: QRectF) -> None:
        """Freehand: every third-octave band the stroke has crossed takes the stroke's level there."""
        octave, db = math.log2(self._f(pos.x(), r) / sp.F_MIN), self._db(pos.y(), r)
        o0, d0 = self._last or (octave, db)
        last_band = len(sp.THIRD_OCTAVES) - 1
        k0, k1 = sorted((round(o0 * 3), round(octave * 3)))
        for k in range(max(0, k0), min(last_band, k1) + 1):
            t = 1.0 if octave == o0 else min(max((k / 3 - o0) / (octave - o0), 0.0), 1.0)
            self._stroke[k] = d0 + t * (db - d0)
        self._last = (octave, db)
        lo = sp.F_MIN * 2 ** ((min(self._stroke) - 0.5) / 3)
        hi = sp.F_MIN * 2 ** ((max(self._stroke) + 0.5) / 3)
        kept = [p for p in self._snapshot if not lo <= p[0] <= hi]
        drawn = [(float(sp.THIRD_OCTAVES[k]), d) for k, d in self._stroke.items()]
        self.points = sp.sanitize(kept + drawn)
        self.changed.emit()

    # Painting
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot()
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        fm = QFontMetricsF(font)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PLOT_BG)
        p.drawRoundedRect(r, 6, 6)

        for f in GRID_F:
            x = float(self._x(f, r))
            p.setPen(QPen(GRID_STRONG if f in (100, 1000, 10000) else GRID, 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setPen(LABEL)
        for f, text in (LABELS if r.width() >= 520 else NARROW_LABELS).items():
            w = fm.horizontalAdvance(text)
            x = float(self._x(f, r))
            left = r.left() if f == sp.F_MIN else r.right() - w if f == sp.F_MAX else x - w / 2
            p.drawText(QPointF(left, r.bottom() + 8 + fm.ascent()), text)
        for db in range(int(sp.DB_MIN), int(sp.DB_MAX) + 1, 10):
            y = float(self._y(db, r))
            if sp.DB_MIN < db < sp.DB_MAX:
                p.setPen(QPen(GRID_STRONG if db == 0 else GRID, 1))
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            text = "0 dB" if db == 0 else f"{db:+d}"
            p.setPen(LABEL)
            p.drawText(QPointF(r.left() - 8 - fm.horizontalAdvance(text), y + fm.capHeight() / 2), text)

        p.save()
        p.setClipRect(r)
        if self.analyzer is not None:
            p.setPen(QPen(self._tint(130), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(self._polyline(self._x(ANALYZER_FREQS, r), self._y(self.analyzer, r)))
        fs = np.geomspace(sp.F_MIN, sp.F_MAX, int(min(max(r.width() / 2, 64), 800)))
        xs, ys = self._x(fs, r), self._y(sp.interpolate(self.points, fs), r)
        line = self._polyline(xs, ys)
        area = QPainterPath(line)
        area.lineTo(float(xs[-1]), r.bottom())
        area.lineTo(float(xs[0]), r.bottom())
        area.closeSubpath()
        fill = QLinearGradient(0, r.top(), 0, r.bottom())
        fill.setColorAt(0, self._tint(85))
        fill.setColorAt(1, self._tint(6))
        p.fillPath(area, fill)
        p.setPen(
            QPen(self.color, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        p.drawPath(line)
        p.restore()

        readout = None
        active = self._drag if self._drag is not None else self._hover
        if active is not None:
            f, db = self.points[active]
            readout = f"{fmt_freq(f)}   {db:+.1f} dB"
        elif self._mouse is not None and r.contains(self._mouse):
            f = self._f(self._mouse.x(), r)
            if self._stroke:
                readout = f"Drawing   {fmt_freq(f)}   {self._db(self._mouse.y(), r):+.1f} dB"
            else:
                db = float(sp.interpolate(self.points, [f])[0])
                x, y = self._mouse.x(), float(self._y(db, r))
                p.setPen(QPen(GRID_STRONG, 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self.color)
                p.drawEllipse(QPointF(x, y), 3.5, 3.5)
                readout = f"{fmt_freq(f)}   curve {db:+.1f} dB"

        for i, (f, db) in enumerate(self.points):
            c = QPointF(float(self._x(f, r)), float(self._y(db, r)))
            if i == active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self.color)
                p.drawEllipse(c, 7.5, 7.5)
            else:
                p.setPen(QPen(self.color, 2))
                p.setBrush(PLOT_BG)
                p.drawEllipse(c, 5, 5)

        if readout:
            w, h = fm.horizontalAdvance(readout) + 18, fm.height() + 10
            # The corner where the curve is lower, so the readout covers as little of it as possible.
            right_side = self.points[-1][1] <= self.points[0][1]
            box = QRectF(r.right() - w - 8 if right_side else r.left() + 8, r.top() + 8, w, h)
            bg = QColor(PLOT_BG)
            bg.setAlpha(230)
            p.setPen(QPen(GRID_STRONG, 1))
            p.setBrush(bg)
            p.drawRoundedRect(box, 6, 6)
            p.setPen(INK)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, readout)
        p.end()

    def _tint(self, alpha: int) -> QColor:
        c = QColor(self.color)
        c.setAlpha(alpha)
        return c

    @staticmethod
    def _polyline(xs, ys) -> QPainterPath:
        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        return path
