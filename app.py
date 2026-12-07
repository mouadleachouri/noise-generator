#!/usr/bin/env python3
"""Noise Generator: play noise whose spectrum you shape by hand, and keep the spectrums you like.

Space plays or stops, Ctrl+Z / Ctrl+Shift+Z undo and redo curve edits, Ctrl+S saves, Ctrl+Shift+S saves
under a new name. Saved spectrums live in ~/.config/noise-generator/presets.json.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QPointF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import spectrum as sp
from editor import ANALYZER_FREQS, SpectrumEditor
from engine import NoiseEngine, analyze

HERE = Path(__file__).resolve().parent
ICON = HERE / "assets" / "icon.svg"
CHEVRON = (HERE / "assets" / "chevron.svg").as_posix()
SLEEP_FADE = 30.0  # seconds of fade-out at the end of the sleep timer
TIMERS = [
    ("No timer", 0),
    ("15 min", 15),
    ("30 min", 30),
    ("45 min", 45),
    ("1 hour", 60),
    ("1 h 30", 90),
    ("2 hours", 120),
]

# The curve takes the color of the noise it is closest to: brown, pink, white, blue, violet.
COLOR_STOPS = [
    (-6.0, (201, 138, 91)),
    (-3.0, (255, 143, 180)),
    (0.0, (238, 240, 244)),
    (3.0, (95, 176, 255)),
    (6.0, (169, 130, 255)),
]
COLOR_NAMES = ["brown", "pink", "white", "blue", "violet"]
BG, PANEL, BORDER, INK, MUTED = "#121317", "#191b21", "#262930", "#e8e9ed", "#8b909c"

STYLE = f"""
QWidget {{ color: {INK}; font-size: 14px; }}
QMainWindow {{ background: {BG}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel#name {{ font-size: 22px; font-weight: 600; }}
QLabel#heading {{ font-size: 15px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; font-size: 13px; }}
QPushButton {{ background: #23262e; border: 1px solid #30343e; border-radius: 8px; padding: 7px 13px; }}
QPushButton:hover {{ background: #2b2f39; }}
QPushButton:pressed {{ background: #1c1e24; }}
QPushButton:disabled {{ color: #5c606b; background: #1d1f25; border-color: {BORDER}; }}
QPushButton:checked {{ background: #333845; border-color: #444a58; }}
QPushButton#play {{ border: none; border-radius: 28px; padding: 0; }}
QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 8px; margin: 1px 0; }}
QListWidget::item:hover {{ background: #22252d; }}
QListWidget::item:selected {{ background: #2d313b; color: #ffffff; }}
QListWidget::item:disabled {{ background: transparent; color: {MUTED}; }}
QSlider::groove:horizontal {{ height: 4px; background: #2c3039; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {INK}; width: 16px; height: 16px; margin: -6px 0;
    border-radius: 8px; }}
QComboBox {{ background: #23262e; border: 1px solid #30343e; border-radius: 8px;
    padding: 6px 30px 6px 11px; }}
QComboBox:hover {{ background: #2b2f39; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url({CHEVRON}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: #1d2026; border: 1px solid #30343e; padding: 4px;
    selection-background-color: #2d313b; outline: 0; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px 0; }}
QScrollBar::handle:vertical {{ background: #30343e; border-radius: 4px; min-height: 32px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QToolTip {{ background: #23262e; color: {INK}; border: 1px solid #30343e; padding: 4px 6px; }}
"""


def tilt_color(slope: float) -> QColor:
    s = min(max(round(slope, 1), COLOR_STOPS[0][0]), COLOR_STOPS[-1][0])
    for (s0, c0), (s1, c1) in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if s <= s1:
            t = (s - s0) / (s1 - s0)
            return QColor(*(round(a + (b - a) * t) for a, b in zip(c0, c1)))
    return QColor(*COLOR_STOPS[-1][1])


def describe(points: sp.Points) -> str:
    slope, wiggle = sp.tilt(points)
    if wiggle > 3.0:
        return f"Shaped spectrum, average slope {slope:+.1f} dB per octave"
    i = min(range(len(COLOR_STOPS)), key=lambda j: abs(COLOR_STOPS[j][0] - slope))
    off = slope - COLOR_STOPS[i][0]
    if abs(off) < 0.75:
        kind = f"{COLOR_NAMES[i]} noise"
    elif slope < COLOR_STOPS[0][0]:
        kind = "darker than brown"
    elif slope > COLOR_STOPS[-1][0]:
        kind = "brighter than violet"
    else:
        j = i + (1 if off > 0 else -1)
        kind = f"between {COLOR_NAMES[min(i, j)]} and {COLOR_NAMES[max(i, j)]}"
    return f"Slope {slope:+.1f} dB per octave, {kind}"


def curve_icon(points: sp.Points, w: int = 44, h: int = 22) -> QIcon:
    """A thumbnail of the curve in its noise color, for the preset list."""
    pm = QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    fs = np.geomspace(sp.F_MIN, sp.F_MAX, 40)
    ys = 2 + (sp.DB_MAX - sp.interpolate(points, fs)) / (sp.DB_MAX - sp.DB_MIN) * (h - 4)
    xs = np.linspace(1, w - 1, len(fs))
    line = QPainterPath(QPointF(xs[0], ys[0]))
    for x, y in zip(xs[1:], ys[1:]):
        line.lineTo(float(x), float(y))
    area = QPainterPath(line)
    area.lineTo(w - 1, h)
    area.lineTo(1, h)
    color = tilt_color(sp.tilt(points)[0])
    fill = QLinearGradient(0, 0, 0, h)
    top, bottom = QColor(color), QColor(color)
    top.setAlpha(110)
    bottom.setAlpha(0)
    fill.setColorAt(0, top)
    fill.setColorAt(1, bottom)
    p.fillPath(area, fill)
    p.setPen(QPen(color, 1.6))
    p.drawPath(line)
    p.end()
    return QIcon(pm)


def glyph(kind: str, size: int = 22) -> QIcon:
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(BG))
    if kind == "play":
        p.drawPolygon(QPolygonF([QPointF(6.5, 3.5), QPointF(19.5, 11), QPointF(6.5, 18.5)]))
    else:
        p.drawRoundedRect(5, 5, 12, 12, 2, 2)
    p.end()
    return QIcon(pm)


def volume_gain(v: int) -> float:
    """Slider position (0-100) to amplitude: 0 is silent, then a 50 dB range up to full level."""
    return 0.0 if v <= 0 else 10 ** ((v / 2 - 50) / 20)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Noise Generator")
        self.engine = NoiseEngine()
        self.presets = sp.load_presets()
        self.current: tuple[str, str] | None = None  # ("builtin" | "user", name) of the loaded spectrum
        self.base: sp.Points | None = None  # its points, to tell when the curve has been edited
        self._accent = ""
        self._shown_playing: bool | None = None
        self._ana: np.ndarray | None = None
        self._deadline: float | None = None
        self._fading = False
        self._build()
        self._restore()

        self._save_timer = QTimer(self, singleShot=True, interval=800)
        self._save_timer.timeout.connect(self._save_state)
        self._tick = QTimer(self, interval=33)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start()
        for keys, slot in [
            ("Space", self._toggle_play),
            (QKeySequence.StandardKey.Undo, self.editor.undo),
            (QKeySequence.StandardKey.Redo, self.editor.redo),
            ("Ctrl+Y", self.editor.redo),
            (QKeySequence.StandardKey.Save, self._save),
            ("Ctrl+Shift+S", self._save_as),
        ]:
            QShortcut(QKeySequence(keys), self).activated.connect(slot)

    # Layout
    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 16)
        root.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(14)
        self.play_btn = self._button("", self._toggle_play, "Play or stop (Space)")
        self.play_btn.setObjectName("play")
        self.play_btn.setFixedSize(56, 56)
        self.play_btn.setIconSize(QSize(22, 22))
        top.addWidget(self.play_btn)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        self.name_lbl = QLabel(objectName="name")
        self.desc_lbl = QLabel(objectName="muted")
        titles.addWidget(self.name_lbl)
        titles.addWidget(self.desc_lbl)
        top.addLayout(titles, 1)
        top.addWidget(QLabel("Volume", objectName="muted"))
        self.vol = QSlider(Qt.Orientation.Horizontal, focusPolicy=Qt.FocusPolicy.NoFocus)
        self.vol.setRange(0, 100)
        self.vol.setFixedWidth(170)
        self.vol.valueChanged.connect(self._on_volume)
        top.addWidget(self.vol)
        self.vol_lbl = QLabel(objectName="muted")
        self.vol_lbl.setFixedWidth(38)
        top.addWidget(self.vol_lbl)
        top.addSpacing(6)
        self.stereo_cb = QCheckBox("Stereo", focusPolicy=Qt.FocusPolicy.NoFocus)
        self.stereo_cb.setToolTip("Independent noise in each ear (wider). Off: the same noise in both.")
        self.stereo_cb.toggled.connect(self._on_stereo)
        top.addWidget(self.stereo_cb)
        top.addSpacing(6)
        self.timer_cb = QComboBox(focusPolicy=Qt.FocusPolicy.NoFocus)
        for text, minutes in TIMERS:
            self.timer_cb.addItem(text, minutes)
        self.timer_cb.setToolTip(f"Sleep timer: stops the noise with a {SLEEP_FADE:.0f} s fade-out")
        self.timer_cb.currentIndexChanged.connect(self._on_timer_choice)
        top.addWidget(self.timer_cb)
        self.timer_lbl = QLabel(objectName="muted")
        self.timer_lbl.setMinimumWidth(78)
        top.addWidget(self.timer_lbl)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(12)
        panel = QFrame(objectName="panel")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(12, 12, 12, 10)
        pl.setSpacing(8)
        self.editor = SpectrumEditor()
        self.editor.changed.connect(self._on_curve_changed)
        self.editor.historyChanged.connect(self._update_labels)
        pl.addWidget(self.editor, 1)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addWidget(
            self._button(
                "Darker",
                lambda: self._reshape(sp.tilted, -1.0),
                "Tilt the whole curve by -1 dB per octave around 1 kHz",
            )
        )
        tools.addWidget(
            self._button(
                "Brighter",
                lambda: self._reshape(sp.tilted, 1.0),
                "Tilt the whole curve by +1 dB per octave around 1 kHz",
            )
        )
        tools.addWidget(
            self._button(
                "Smooth", lambda: self._reshape(sp.smoothed), "Pull each point toward its neighbours"
            )
        )
        tools.addSpacing(10)
        self.undo_btn = self._button("Undo", self.editor.undo, "Undo (Ctrl+Z)")
        self.redo_btn = self._button("Redo", self.editor.redo, "Redo (Ctrl+Shift+Z)")
        tools.addWidget(self.undo_btn)
        tools.addWidget(self.redo_btn)
        tools.addStretch(1)
        self.ana_cb = QCheckBox("Show what is playing", focusPolicy=Qt.FocusPolicy.NoFocus)
        self.ana_cb.setToolTip("Overlay the measured spectrum of the output, aligned to the curve")
        self.ana_cb.toggled.connect(self._save_later)
        tools.addWidget(self.ana_cb)
        pl.addLayout(tools)
        hint = QLabel(
            "Drag points to move them (Shift keeps the frequency). Drag on empty space to draw. "
            "Double-click adds a point, right-click removes it.",
            objectName="muted",
        )
        hint.setWordWrap(True)
        pl.addWidget(hint)
        body.addWidget(panel, 1)

        side = QFrame(objectName="panel")
        side.setFixedWidth(272)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 12, 12, 12)
        sl.setSpacing(8)
        sl.addWidget(QLabel("Spectrums", objectName="heading"))
        self.list = QListWidget()
        self.list.setIconSize(QSize(44, 22))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.itemClicked.connect(self._on_item)
        self.list.currentItemChanged.connect(lambda item, _prev: self._on_item(item))
        self.list.itemDoubleClicked.connect(lambda item: self._rename(item))
        self.list.customContextMenuRequested.connect(self._context_menu)
        sl.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.save_btn = self._button("Save", self._save, "Save the curve into the loaded spectrum (Ctrl+S)")
        self.delete_btn = self._button("Delete", self._delete, "Delete the selected saved spectrum")
        row.addWidget(self.save_btn)
        row.addWidget(
            self._button("Save as…", self._save_as, "Save the curve under a new name (Ctrl+Shift+S)")
        )
        row.addWidget(self.delete_btn)
        sl.addLayout(row)
        body.addWidget(side)
        root.addLayout(body, 1)
        self.setCentralWidget(central)
        self.setMinimumSize(980, 560)

    def _button(self, text: str, slot, tip: str) -> QPushButton:
        b = QPushButton(text, focusPolicy=Qt.FocusPolicy.NoFocus)
        b.setToolTip(tip)
        b.clicked.connect(slot)
        return b

    # Preset list
    def _fill_list(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        self._header("Built-in")
        for name, pts in sp.BUILTIN.items():
            self._entry(name, pts, ("builtin", name))
        self._header("Saved")
        if not self.presets:
            empty = QListWidgetItem("Nothing saved yet: shape a curve, then Save as…")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(empty)
        for p in self.presets:
            self._entry(p["name"], p["points"], ("user", p["name"]))
        self._select_current()
        self.list.blockSignals(False)
        self._update_labels()

    def _header(self, text: str) -> None:
        item = QListWidgetItem(text)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        item.setSizeHint(QSize(0, 30))
        self.list.addItem(item)

    def _entry(self, name: str, points: sp.Points, ref: tuple[str, str]) -> None:
        item = QListWidgetItem(curve_icon(points), name)
        item.setData(Qt.ItemDataRole.UserRole, ref)
        self.list.addItem(item)

    def _select_current(self) -> None:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == self.current:
                self.list.setCurrentRow(i)
                return
        self.list.setCurrentItem(None)

    def _points_of(self, ref) -> sp.Points | None:
        if ref and ref[0] == "builtin":
            return sp.BUILTIN.get(ref[1])
        if ref and ref[0] == "user":
            return next((p["points"] for p in self.presets if p["name"] == ref[1]), None)
        return None

    def _on_item(self, item: QListWidgetItem | None) -> None:
        ref = item.data(Qt.ItemDataRole.UserRole) if item else None
        pts = self._points_of(ref)
        if pts is None:
            return
        self.current, self.base = tuple(ref), pts
        self.editor.set_points(pts)
        self._update_labels()
        self._save_later()

    def _context_menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        ref = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not ref or ref[0] != "user":
            return
        menu = QMenu(self)
        menu.addAction("Rename…", lambda: self._rename(item))
        menu.addAction("Save the current curve here", lambda: self._overwrite(ref[1]))
        menu.addSeparator()
        menu.addAction("Delete", lambda: self._delete(item))
        menu.exec(self.list.viewport().mapToGlobal(pos))

    # Saving
    def _ask_name(self, title: str, suggestion: str) -> str | None:
        while True:
            name, ok = QInputDialog.getText(self, title, "Name:", text=suggestion)
            name = name.strip()[:48]
            if not ok or not name:
                return None
            if name.lower() in (n.lower() for n in sp.BUILTIN):
                QMessageBox.information(self, title, f"“{name}” is a built-in spectrum. Pick another name.")
                suggestion = name
                continue
            return name

    def _save(self) -> None:
        if self.current and self.current[0] == "user":
            self._overwrite(self.current[1])
        else:
            self._save_as()

    def _save_as(self) -> None:
        if self.current is None:
            suggestion = "My spectrum"
        elif self.current[0] == "builtin":
            suggestion = f"{self.current[1]}, my take"
        else:
            suggestion = f"{self.current[1]} 2"
        name = self._ask_name("Save spectrum", suggestion)
        if name is None:
            return
        if any(p["name"] == name for p in self.presets):
            answer = QMessageBox.question(self, "Save spectrum", f"Replace the saved spectrum “{name}”?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._overwrite(name)

    def _overwrite(self, name: str) -> None:
        pts = sp.sanitize(sp.pack(self.editor.points))
        for p in self.presets:
            if p["name"] == name:
                p["points"] = pts
                break
        else:
            self.presets.append({"name": name, "points": pts})
        self._write_presets()
        self.current, self.base = ("user", name), pts
        self._fill_list()
        self._save_later()

    def _rename(self, item: QListWidgetItem) -> None:
        ref = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not ref or ref[0] != "user":
            return
        name = self._ask_name("Rename spectrum", ref[1])
        if name is None or name == ref[1]:
            return
        if any(p["name"] == name for p in self.presets):
            QMessageBox.information(self, "Rename spectrum", f"There is already a spectrum called “{name}”.")
            return
        for p in self.presets:
            if p["name"] == ref[1]:
                p["name"] = name
        if self.current == tuple(ref):
            self.current = ("user", name)
        self._write_presets()
        self._fill_list()
        self._save_later()

    def _delete(self, item: QListWidgetItem | None = None) -> None:
        item = item or self.list.currentItem()
        ref = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not ref or ref[0] != "user":
            return
        answer = QMessageBox.question(self, "Delete spectrum", f"Delete “{ref[1]}”? This cannot be undone.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.presets = [p for p in self.presets if p["name"] != ref[1]]
        if self.current == tuple(ref):
            self.current = self.base = None
        self._write_presets()
        self._fill_list()
        self._save_later()

    def _write_presets(self) -> None:
        try:
            sp.save_presets(self.presets)
        except OSError as err:
            QMessageBox.warning(self, "Could not save", f"The spectrums could not be written:\n{err}")

    # Curve
    def _reshape(self, fn, *args) -> None:
        self.editor.set_points(fn(self.editor.points, *args))

    def _on_curve_changed(self) -> None:
        pts = self.editor.points
        self.engine.set_levels(sp.interpolate(pts, self.engine.freqs))
        color = tilt_color(sp.tilt(pts)[0])
        self.editor.set_color(color)
        if color.name() != self._accent:
            self._accent = color.name()
            self.play_btn.setStyleSheet(
                f"QPushButton#play {{ background: {color.name()}; }}"
                f"QPushButton#play:hover {{ background: {color.lighter(112).name()}; }}"
                f"QPushButton#play:pressed {{ background: {color.darker(115).name()}; }}"
            )
            self.vol.setStyleSheet(
                f"QSlider::sub-page:horizontal {{ background: {color.name()}; border-radius: 2px; }}"
            )
        self._update_labels()
        self._save_later()

    def _update_labels(self) -> None:
        pts = self.editor.points
        edited = not sp.same(pts, self.base)
        if self.current is None:
            self.name_lbl.setText("Unsaved spectrum")
        else:
            self.name_lbl.setText(self.current[1] + (", edited" if edited else ""))
        self.desc_lbl.setText(describe(pts))
        self.undo_btn.setEnabled(self.editor.can_undo)
        self.redo_btn.setEnabled(self.editor.can_redo)
        self.save_btn.setEnabled(not (self.current and self.current[0] == "user" and not edited))
        item = self.list.currentItem()
        ref = item.data(Qt.ItemDataRole.UserRole) if item else None
        self.delete_btn.setEnabled(bool(ref) and ref[0] == "user")

    # Playback
    def _toggle_play(self) -> None:
        if self.engine.playing:
            self.engine.stop()
            self._deadline = None
            self.timer_lbl.setText("")
        else:
            try:
                self.engine.start()
            except Exception as err:  # PortAudio raises several kinds when no output is available
                QMessageBox.warning(self, "No sound output", f"The audio output could not be opened:\n{err}")
                return
            self._arm_timer()
        self._sync_play()

    def _sync_play(self) -> None:
        self._shown_playing = self.engine.playing
        self.play_btn.setIcon(glyph("stop" if self._shown_playing else "play"))

    def _arm_timer(self) -> None:
        minutes = self.timer_cb.currentData()
        self._deadline = time.monotonic() + minutes * 60 if minutes else None
        self._fading = False
        self.timer_lbl.setText("")

    def _on_timer_choice(self) -> None:
        if self.engine.playing:
            self._arm_timer()
        self._save_later()

    def _on_volume(self, v: int) -> None:
        self.engine.set_volume(volume_gain(v))
        self.vol_lbl.setText(f"{v}%")
        self._save_later()

    def _on_stereo(self, on: bool) -> None:
        self.engine.stereo = on
        self._save_later()

    def _on_tick(self) -> None:
        if self.engine.playing != self._shown_playing:
            self._sync_play()
        if self.engine.active and self.ana_cb.isChecked():
            levels = analyze(self.engine.recent(), ANALYZER_FREQS)
            if levels is not None:
                target = sp.interpolate(self.editor.points, ANALYZER_FREQS)
                band = (ANALYZER_FREQS >= 30) & (ANALYZER_FREQS <= 16000)
                levels = levels + np.mean(target[band] - levels[band])
                self._ana = levels if self._ana is None else 0.8 * self._ana + 0.2 * levels
                self.editor.set_analyzer(self._ana)
        elif self._ana is not None:
            self._ana = None
            self.editor.set_analyzer(None)
        if self._deadline is not None:
            left = self._deadline - time.monotonic()
            if not self.engine.active:
                self._deadline = None
                self.timer_lbl.setText("")
            elif left <= SLEEP_FADE and not self._fading:
                self.engine.stop(fade=max(left, 1.0))
                self._fading = True
                self.timer_lbl.setText("Fading out")
            elif not self._fading:
                m, s = divmod(int(left + 0.999), 60)
                h, m = divmod(m, 60)
                self.timer_lbl.setText(f"{h}:{m:02d}:{s:02d} left" if h else f"{m}:{s:02d} left")

    # State between sessions
    def _restore(self) -> None:
        st = sp.load_json("state.json", None)
        st = st if isinstance(st, dict) else {}
        ref = st.get("preset") if st else ["builtin", "Pink"]
        ref = tuple(ref) if isinstance(ref, list) and len(ref) == 2 else None
        self.current = ref if self._points_of(ref) is not None else None
        self.base = self._points_of(self.current)
        pts = sp.sanitize(st["points"]) if "points" in st else sp.BUILTIN["Pink"]
        self.editor.set_points(pts, undoable=False)
        self.vol.setValue(int(st.get("volume", 60)))
        self._on_volume(self.vol.value())
        self.stereo_cb.setChecked(bool(st.get("stereo", True)))
        self.engine.stereo = self.stereo_cb.isChecked()
        self.ana_cb.setChecked(bool(st.get("analyzer", True)))
        self.timer_cb.setCurrentIndex(min(max(int(st.get("timer", 0)), 0), len(TIMERS) - 1))
        if isinstance(st.get("geometry"), str):
            self.restoreGeometry(QByteArray.fromBase64(st["geometry"].encode()))
        else:
            self.resize(1160, 700)
        self._on_curve_changed()
        self._fill_list()
        self._sync_play()

    def _save_later(self, *_args) -> None:
        if hasattr(self, "_save_timer"):
            self._save_timer.start()

    def _save_state(self) -> None:
        try:
            sp.save_json(
                "state.json",
                {
                    "points": sp.pack(self.editor.points),
                    "preset": list(self.current) if self.current else None,
                    "volume": self.vol.value(),
                    "stereo": self.stereo_cb.isChecked(),
                    "analyzer": self.ana_cb.isChecked(),
                    "timer": self.timer_cb.currentIndex(),
                    "geometry": bytes(self.saveGeometry().toBase64()).decode(),
                },
            )
        except OSError:
            pass  # losing the last session's state is not worth interrupting anyone for

    def closeEvent(self, e) -> None:
        self._save_state()
        if self.engine.active:
            self.engine.stop(fade=0.08)
            until = time.monotonic() + 0.3
            while self.engine.active and time.monotonic() < until:
                time.sleep(0.01)
        self.engine.close()
        super().closeEvent(e)


def dark_palette() -> QPalette:
    pal = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, BG),
        (QPalette.ColorRole.WindowText, INK),
        (QPalette.ColorRole.Base, PANEL),
        (QPalette.ColorRole.AlternateBase, "#20232a"),
        (QPalette.ColorRole.Text, INK),
        (QPalette.ColorRole.Button, "#23262e"),
        (QPalette.ColorRole.ButtonText, INK),
        (QPalette.ColorRole.Highlight, "#3b4150"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, "#23262e"),
        (QPalette.ColorRole.ToolTipText, INK),
        (QPalette.ColorRole.PlaceholderText, MUTED),
    ]:
        pal.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5c606b"))
    return pal


def main() -> None:
    QApplication.setApplicationName("noise-generator")
    QApplication.setApplicationDisplayName("Noise Generator")
    app = QApplication(sys.argv)
    app.setDesktopFileName("noise-generator")  # lets KDE show the launcher's icon in the task bar on Wayland
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(str(ICON)))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
