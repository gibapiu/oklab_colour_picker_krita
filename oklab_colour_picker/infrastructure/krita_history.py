"""Persist colour history and observe freehand use through Krita's Qt canvas."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Sequence

from oklab_colour_picker.app.colour_history import (
    MAX_HISTORY_SIZE,
    MIN_HISTORY_SIZE,
    ColourHistory,
    ColourHistoryState,
)
from oklab_colour_picker.infrastructure.krita_adapter import KritaForegroundAdapter
from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtGui, QtWidgets


_SETTINGS_GROUP = "OKLab Colour Selector"
_SETTINGS_KEY = "ColourHistory"
_BRUSH_SMOOTHING_ACTION = "set_no_brush_smoothing"
_CANVAS_CLASSES = ("KisQPainterCanvas", "KisOpenGLCanvas2")

_EVENT = QtCore.QEvent.Type
_KEY = QtCore.Qt.Key
_PRESS = {_EVENT.MouseButtonPress, _EVENT.MouseButtonDblClick, _EVENT.TabletPress}
_RELEASE = {_EVENT.MouseButtonRelease, _EVENT.TabletRelease}

logger = logging.getLogger(__name__)


def create_krita_colour_history(krita) -> ColourHistory:
    def save(state: ColourHistoryState) -> None:
        data = {
            "shown": state.shown,
            "size": state.size,
            "colours": [rgb.hex() for rgb in state.colours],
        }
        krita.writeSetting(_SETTINGS_GROUP, _SETTINGS_KEY, json.dumps(data))

    state = _read_history(krita.readSetting(_SETTINGS_GROUP, _SETTINGS_KEY, "{}"))
    return ColourHistory(state, save)


def _read_history(value: str) -> ColourHistoryState:
    defaults = ColourHistoryState()
    try:
        data = json.loads(value)
    except ValueError:
        return defaults
    if not isinstance(data, dict):
        return defaults

    shown = data.get("shown", defaults.shown)
    size = data.get("size", defaults.size)
    colours = data.get("colours", [])
    if type(shown) is not bool or type(size) is not int or not isinstance(colours, list):
        return defaults
    size = max(MIN_HISTORY_SIZE, min(size, MAX_HISTORY_SIZE))

    unique = []
    for colour in colours:
        if not isinstance(colour, str) or len(colour) != 6:
            continue
        try:
            rgb = bytes.fromhex(colour)
        except ValueError:
            continue
        if len(rgb) == 3 and rgb not in unique:
            unique.append(rgb)
            if len(unique) == size:
                break
    return ColourHistoryState(shown, size, tuple(unique))


@dataclass(frozen=True)
class _Stroke:
    canvas: QtWidgets.QWidget
    view: object
    tablet: bool
    colour: Sequence[float]


class BrushUseObserver(QtCore.QObject):
    """Observe a gesture without accepting events or changing Krita's input."""

    def __init__(self, dock: QtWidgets.QDockWidget, krita, history: ColourHistory) -> None:
        super().__init__(dock)
        self._dock = dock
        self._krita = krita
        self._foreground = KritaForegroundAdapter(krita)
        self._history = history
        self._shown = False
        self._dock_visible = dock.isVisible()
        self._canvases: set[QtWidgets.QWidget] = set()
        self._space_held = False
        self._stroke: _Stroke | None = None
        self._reported_error = False

        dock.visibilityChanged.connect(self._set_dock_visible)
        QtWidgets.QApplication.instance().focusChanged.connect(self._focus_changed)
        dock.destroyed.connect(history.subscribe(self._update_history_visibility))

    def refresh_canvases(self) -> None:
        try:
            parent = self._dock.parentWidget()
            canvases = set()
            if self._dock_visible and self._shown and parent is not None:
                canvases = {
                    widget for widget in parent.window().findChildren(QtWidgets.QWidget)
                    if _is_canvas_widget(widget)
                }
            if canvases != self._canvases:
                self._reset()
            for canvas in self._canvases - canvases:
                try:
                    canvas.removeEventFilter(self)
                except RuntimeError:
                    # Qt already removed the filter when it destroyed the canvas.
                    pass
                self._canvases.remove(canvas)
            for canvas in canvases:
                canvas.installEventFilter(self)
                self._canvases.add(canvas)
        except Exception:
            self._handle_failure()

    def _set_dock_visible(self, visible: bool) -> None:
        self._dock_visible = visible
        self.refresh_canvases()

    def _update_history_visibility(self, state: ColourHistoryState) -> None:
        if self._shown != state.shown:
            self._shown = state.shown
            self.refresh_canvases()

    def _focus_changed(self, _old, focused) -> None:
        try:
            if self._dock_visible and self._shown and _is_canvas_widget(focused):
                # Krita raises its input filter when a canvas gets focus.
                if focused in self._canvases:
                    focused.installEventFilter(self)
                else:
                    parent = self._dock.parentWidget()
                    if parent is not None and focused.window() == parent.window():
                        self.refresh_canvases()
        except Exception:
            self._handle_failure()

    def eventFilter(self, watched, event) -> bool:
        try:
            kind = event.type()
            if kind in (_EVENT.MouseMove, _EVENT.TabletMove):
                return False
            if kind in (_EVENT.FocusOut, _EVENT.WindowDeactivate, _EVENT.Hide):
                self._reset()
            elif kind == _EVENT.TabletLeaveProximity and self._stroke and self._stroke.tablet:
                self._stroke = None
            elif kind in (_EVENT.KeyPress, _EVENT.KeyRelease) and not event.isAutoRepeat():
                if event.key() == _KEY.Key_Space:
                    self._space_held = kind == _EVENT.KeyPress
                elif event.key() == _KEY.Key_Escape:
                    self._stroke = None
            elif kind in _PRESS and self._is_primary_pointer_event(event):
                self._begin_stroke(watched, event)
            elif kind in _RELEASE and self._stroke and self._is_primary_pointer_event(event):
                self._finish_stroke(watched, isinstance(event, QtGui.QTabletEvent))
        except Exception:
            self._handle_failure()
        return False

    def _handle_failure(self) -> None:
        self._reset()
        if not self._reported_error:
            self._reported_error = True
            logger.exception("Could not observe Krita brush use for colour history")

    def _reset(self) -> None:
        self._stroke = None
        self._space_held = False

    @staticmethod
    def _is_primary_pointer_event(event) -> bool:
        if not isinstance(event, (QtGui.QMouseEvent, QtGui.QTabletEvent)):
            return False
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return False
        source = getattr(event, "source", None)
        return source is None or source() == QtCore.Qt.MouseEventSource.MouseEventNotSynthesized

    def _begin_stroke(self, watched, event) -> None:
        tablet = isinstance(event, QtGui.QTabletEvent)
        if not tablet and self._stroke is not None and self._stroke.tablet:
            return
        self._stroke = None
        if self._space_held or event.modifiers() != QtCore.Qt.KeyboardModifier.NoModifier:
            return
        if tablet:
            if hasattr(event, "pointingDevice"):
                eraser_tip = event.pointingDevice().pointerType() == QtGui.QPointingDevice.PointerType.Eraser
            else:
                eraser_tip = event.pointerType() == QtGui.QTabletEvent.PointerType.Eraser
            if eraser_tip:
                return

        window = self._krita.activeWindow()
        main_widget = None if window is None else window.qwindow()
        if not self._is_active_canvas(main_widget, watched):
            return
        view = window.activeView()
        if view is None or not self._can_paint(view):
            return
        colour = self._foreground.read_foreground(view)
        if colour is not None:
            self._stroke = _Stroke(watched, view, tablet, colour)

    @staticmethod
    def _is_active_canvas(window, canvas: QtWidgets.QWidget) -> bool:
        if window is None or canvas.window() != window:
            return False
        parent = canvas.parentWidget()
        while parent is not None:
            if isinstance(parent, QtWidgets.QMdiSubWindow):
                return parent.mdiArea().activeSubWindow() == parent
            parent = parent.parentWidget()
        return True

    def _can_paint(self, view) -> bool:
        # Krita enables this shortcut only while the Freehand Brush tool is active.
        smoothing = self._krita.action(_BRUSH_SMOOTHING_ACTION)
        if smoothing is None or not smoothing.isEnabled():
            return False
        eraser = self._krita.action("erase_action")
        if eraser is not None and eraser.isChecked():
            return False
        if view.currentBlendingMode() == "erase" or view.paintingOpacity() <= 0:
            return False

        document = view.document()
        node = None if document is None else document.activeNode()
        if node is None:
            return False
        paint_ability = getattr(node, "paintAbility", None)
        if paint_ability is not None and paint_ability() != "PAINT":
            return False
        while node is not None:
            if node.locked() or not node.visible():
                return False
            node = node.parentNode()
        return True

    def _finish_stroke(self, watched, tablet: bool) -> None:
        stroke = self._stroke
        if watched is not stroke.canvas or stroke.tablet != tablet:
            return
        self._stroke = None
        if stroke.view == self._foreground.active_view():
            self._history.remember(stroke.colour)


def _is_canvas_widget(widget) -> bool:
    return widget is not None and any(widget.inherits(name) for name in _CANVAS_CLASSES)
