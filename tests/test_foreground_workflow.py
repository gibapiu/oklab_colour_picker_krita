"""Krita foreground and Revert through the real dock controls."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

pytest.importorskip("pytestqt")
pytestmark = pytest.mark.qt

from oklab_colour_picker.app.controller import ColourPickerController
from oklab_colour_picker.domain import color_math
from oklab_colour_picker.infrastructure.krita_adapter import (
    KritaForegroundAdapter,
    QtSingleShotScheduler,
)
from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtWidgets
from oklab_colour_picker.plugin import create_dock_widget_class
from oklab_colour_picker.ui.readout.swatch import UnifiedSwatch
from tests.helpers import FakeForegroundTimer
from tests.qt_helpers import key_event, mouse_event


ORIGINAL = "#754961"
BACKGROUND = "#466e61"
EXTERNAL = "#3e6790"


@dataclass(eq=False)
class MainWindow:
    active_canvas: object | None = field(default_factory=object)
    foreground: str = ORIGINAL
    background: str = BACKGROUND
    readable: bool = True
    write_result: str = "normal"
    writes: list[str] = field(default_factory=list)

    def activeView(self):
        if self.active_canvas is not None:
            return View(self, self.active_canvas)
        return None


class ManagedColour:
    def __init__(self, *_colour_space):
        self._components = []

    @classmethod
    def from_hex(cls, colour):
        managed = cls()
        r, g, b = bytes.fromhex(colour[1:])
        managed.setComponents([b / 255, g / 255, r / 255, 1.0])
        return managed

    def setComponents(self, components):
        self._components = components

    def components(self):
        return self._components

    def colorModel(self):
        return "RGBA"

    def colorDepth(self):
        return "U8"

    def colorProfile(self):
        return "sRGB-elle-V2-srgbtrc.icc"

    def to_hex(self):
        b, g, r = (round(channel * 255) for channel in self._components[:3])
        return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class View:
    window_state: MainWindow
    canvas_id: object

    def window(self):
        return self.window_state

    def foregroundColor(self):
        if self.window_state.readable:
            return ManagedColour.from_hex(self.window_state.foreground)
        return None

    def setForeGroundColor(self, colour):
        window = self.window_state
        window.writes.append(colour.to_hex())
        if window.write_result == "failed":
            raise RuntimeError("Krita refused the write")
        window.foreground = EXTERNAL if window.write_result == "adjusted" else colour.to_hex()
        window.readable = window.write_result != "unreadable"


class Krita:
    def __init__(self):
        self.window = MainWindow()

    def activeWindow(self):
        return self.window


@pytest.fixture
def poll_timer():
    return FakeForegroundTimer()


@pytest.fixture
def krita():
    return Krita()


@pytest.fixture
def picker(qtbot, krita, poll_timer):
    adapter = KritaForegroundAdapter(krita, managed_color_factory=ManagedColour)
    controller = ColourPickerController(
        adapter, scheduler=QtSingleShotScheduler(), foreground_timer=poll_timer
    )
    dock_type = create_dock_widget_class(
        QtWidgets.QDockWidget, controller_factory=lambda: controller
    )
    dock = dock_type()
    dock.resize(420, 380)
    qtbot.addWidget(dock)
    dock.show()
    QtWidgets.QApplication.processEvents()
    panel = dock.widget()
    swatch = panel.findChild(UnifiedSwatch)
    editor = swatch.findChild(QtWidgets.QLineEdit)
    revert = swatch.findChild(QtWidgets.QToolButton)
    yield krita.window, dock, panel, editor, revert
    controller.close()


def _mouse(widget, phase, point):
    QtCore.QCoreApplication.sendEvent(widget, mouse_event(phase, point))


def _drag_target(panel, control):
    if control == "selector":
        widget = panel.active_selector
        center = widget.rect().center()
        return widget, center, center + QtCore.QPoint(widget.width() // 14, 0)
    widget = panel.findChild(QtWidgets.QSlider)
    return widget, QtCore.QPoint(widget.width() // 3, 8), QtCore.QPoint(widget.width() * 2 // 3, 8)


def _type_hex(qtbot, editor, colour):
    qtbot.mouseClick(editor, QtCore.Qt.MouseButton.LeftButton)
    assert not editor.isReadOnly()
    qtbot.keyClicks(editor, colour)


def _type_number(qtbot, editor, text):
    qtbot.mouseClick(editor, QtCore.Qt.MouseButton.LeftButton)
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClicks(editor, text)


def _commit_hex(qtbot, editor, colour):
    _type_hex(qtbot, editor, colour)
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()


def _arrow(widget, phase, *, held=False):
    QtCore.QCoreApplication.sendEvent(widget, key_event(phase, "Right", autorepeat=held))


def _click(qtbot, button):
    qtbot.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()


@pytest.mark.parametrize("control", ["selector", "slider"])
def test_revert_restores_confirmed_colour_after_drag(qtbot, picker, poll_timer, control):
    window, _, panel, hex_field, revert = picker
    assert hex_field.text() == ORIGINAL
    assert not revert.isEnabled()
    widget, middle, end = _drag_target(panel, control)
    _mouse(widget, "press", middle)
    preview = hex_field.text()
    assert preview != ORIGINAL
    assert window.foreground == ORIGINAL
    poll_timer.tick()
    assert hex_field.text() == preview

    _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()
    assert window.foreground != ORIGINAL
    committed = window.foreground
    assert committed != preview
    assert hex_field.text() == committed
    qtbot.mouseClick(revert, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == ORIGINAL
    assert hex_field.text() == ORIGINAL


def test_selector_drag_coalesces_gradients_and_refreshes_at_release(qtbot, picker, monkeypatch):
    window, _, panel, hex_field, _ = picker
    readout = panel._readout_panel
    widget, start, end = _drag_target(panel, "selector")
    middle = start + (end - start) / 2
    monkeypatch.setattr(readout, "screen", lambda: SimpleNamespace(refreshRate=lambda: 20.0))
    qtbot.waitUntil(lambda: not readout._track_timer.isActive())
    refreshes = []
    monkeypatch.setattr(
        readout._track_presenter, "refresh", lambda _rows, *lch: refreshes.append(lch)
    )

    _mouse(widget, "press", start)
    first_hex = hex_field.text()
    first = panel._current_snapshot.colour
    assert refreshes == [first.selector_lch]

    _mouse(widget, "move", start + (end - start) / 4)
    _mouse(widget, "move", middle)
    preview = panel._current_snapshot.colour
    assert refreshes == [first.selector_lch]
    assert hex_field.text() != first_hex
    assert readout._row_c.value() == pytest.approx(preview.intent.chroma, abs=0.001)
    assert widget.indicator_position() == (middle.x(), middle.y())

    qtbot.waitUntil(lambda: len(refreshes) == 2)
    assert refreshes == [first.selector_lch, preview.selector_lch]

    _mouse(widget, "move", start)
    assert len(refreshes) == 2
    _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()
    assert len(refreshes) == 3
    assert refreshes[-1] == panel._current_snapshot.colour.selector_lch
    assert refreshes[-1] != preview.selector_lch
    assert hex_field.text() == window.foreground
    qtbot.waitUntil(lambda: not readout._track_timer.isActive())
    assert len(refreshes) == 3


def test_revert_alternates_between_the_last_two_colours(qtbot, picker):
    window, _, _, hex_field, revert = picker
    for colour in (BACKGROUND, EXTERNAL):
        _commit_hex(qtbot, hex_field, colour)

    for expected in (BACKGROUND, EXTERNAL, BACKGROUND):
        _click(qtbot, revert)
        assert window.foreground == hex_field.text() == expected
    assert window.writes == [BACKGROUND, EXTERNAL, BACKGROUND, EXTERNAL, BACKGROUND]


@pytest.mark.parametrize("change", ["swap", "popup"])
def test_external_foreground_redraws_during_an_edit(qtbot, picker, poll_timer, change):
    window, _, panel, hex_field, revert = picker
    widget, middle, end = _drag_target(panel, "selector")
    _mouse(widget, "press", middle)
    if change == "swap":
        window.foreground, window.background = window.background, window.foreground
        expected = BACKGROUND
    else:
        expected = hex_field.text()
        assert expected != ORIGINAL
        window.foreground = expected

    poll_timer.tick()
    assert hex_field.text() == expected
    assert ORIGINAL in revert.toolTip()
    expected_rgb = tuple(bytes.fromhex(expected[1:]))
    for selector in panel.selector_widgets:
        assert tuple(color_math.oklab_to_srgb8(selector.selected_colour)) == expected_rgb
    _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()
    assert window.writes == []
    assert hex_field.text() == expected
    if change == "swap":
        window.foreground, window.background = window.background, window.foreground
        poll_timer.tick()
        assert hex_field.text() == ORIGINAL
        assert BACKGROUND in revert.toolTip()
        expected = BACKGROUND
    else:
        expected = ORIGINAL
    qtbot.mouseClick(revert, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == expected


def test_external_foreground_drops_a_queued_commit(qtbot, picker, poll_timer):
    window, _, panel, hex_field, revert = picker
    widget, middle, end = _drag_target(panel, "selector")
    _mouse(widget, "press", middle)
    _mouse(widget, "release", end)

    window.foreground = EXTERNAL
    poll_timer.tick()
    QtWidgets.QApplication.processEvents()

    assert window.writes == []
    assert hex_field.text() == EXTERNAL
    assert ORIGINAL in revert.toolTip()


def test_held_arrow_key_previews_and_commits_on_release(qtbot, picker, poll_timer):
    window, _, panel, hex_field, revert = picker
    selector = panel.active_selector
    _arrow(selector, "press")
    first_step = hex_field.text()
    _arrow(selector, "press", held=True)
    held = hex_field.text()
    poll_timer.tick()

    assert ORIGINAL != first_step != held == hex_field.text()
    assert window.writes == []
    _arrow(selector, "release")
    QtWidgets.QApplication.processEvents()
    assert window.writes == [held]
    _click(qtbot, revert)
    assert window.foreground == hex_field.text() == ORIGINAL


def test_external_foreground_ends_a_held_arrow_key(qtbot, picker, poll_timer):
    window, _, panel, hex_field, _ = picker
    selector = panel.active_selector
    _arrow(selector, "press")
    window.foreground = EXTERNAL
    poll_timer.tick()

    _arrow(selector, "press", held=True)
    _arrow(selector, "release")
    QtWidgets.QApplication.processEvents()

    assert window.writes == []
    assert hex_field.text() == EXTERNAL


@pytest.mark.parametrize("phase", ["dragging", "queued"])
def test_view_switch_discards_old_input_and_loads_kritas_foreground(qtbot, picker, phase):
    window, dock, panel, hex_field, revert = picker
    widget, middle, end = _drag_target(panel, "slider")
    _mouse(widget, "press", middle)
    assert hex_field.text() != ORIGINAL
    if phase == "queued":
        _mouse(widget, "release", end)

    window.active_canvas = object()
    dock.canvasChanged(window.active_canvas)
    if phase == "dragging":
        _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()

    assert window.writes == []
    assert hex_field.text() == window.foreground == ORIGINAL
    assert not revert.isEnabled()
    _type_hex(qtbot, hex_field, EXTERNAL)
    qtbot.keyClick(hex_field, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == EXTERNAL
    assert ORIGINAL in revert.toolTip()


def test_revert_after_opening_another_document(qtbot, picker):
    window, dock, _, hex_field, revert = picker
    for foreground in (BACKGROUND, EXTERNAL):
        _type_hex(qtbot, hex_field, foreground)
        qtbot.keyClick(hex_field, QtCore.Qt.Key.Key_Return)
        QtWidgets.QApplication.processEvents()
        assert window.foreground == foreground

    window.active_canvas = object()
    dock.canvasChanged(window.active_canvas)
    assert hex_field.text() == EXTERNAL
    assert revert.isEnabled()
    qtbot.mouseClick(revert, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == BACKGROUND


def test_each_main_window_keeps_its_own_revert(qtbot, krita, picker):
    first, dock, _, hex_field, revert = picker
    _commit_hex(qtbot, hex_field, BACKGROUND)

    second = MainWindow(foreground=EXTERNAL)
    krita.window = second
    dock.canvasChanged(second.active_canvas)
    assert hex_field.text() == EXTERNAL
    assert not revert.isEnabled()
    _commit_hex(qtbot, hex_field, ORIGINAL)

    krita.window = first
    dock.canvasChanged(first.active_canvas)
    assert hex_field.text() == BACKGROUND
    _click(qtbot, revert)
    assert first.foreground == ORIGINAL
    assert second.writes == [ORIGINAL]


def test_new_main_window_keeps_the_hue_of_a_grey(qtbot, krita, picker):
    _, dock, panel, hex_field, _ = picker
    grey = "#777777"
    _commit_hex(qtbot, hex_field, grey)
    hue = panel.findChildren(QtWidgets.QDoubleSpinBox)[2]
    _type_number(qtbot, hue, "210")
    qtbot.keyClick(hue, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()

    krita.window = MainWindow(foreground=grey)
    dock.canvasChanged(krita.window.active_canvas)

    assert hue.value() == 210


def test_picker_is_disabled_while_no_document_is_open(qtbot, picker):
    window, dock, panel, hex_field, revert = picker
    _commit_hex(qtbot, hex_field, EXTERNAL)
    assert window.foreground == EXTERNAL and revert.isEnabled()

    window.active_canvas = None
    dock.canvasChanged(None)
    assert not revert.isEnabled()
    assert not hex_field.isEnabled()
    assert not panel.active_selector.isEnabled()

    window.active_canvas = object()
    dock.canvasChanged(window.active_canvas)
    assert hex_field.isEnabled() and panel.active_selector.isEnabled()
    assert hex_field.text() == EXTERNAL
    assert ORIGINAL in revert.toolTip()


@pytest.mark.parametrize("write_result", ["failed", "unreadable", "adjusted"])
def test_revert_depends_on_readback_from_krita(qtbot, picker, poll_timer, write_result):
    window, _, panel, hex_field, revert = picker
    window.write_result = write_result
    widget, middle, end = _drag_target(panel, "slider")
    _mouse(widget, "press", middle)
    _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()
    assert len(window.writes) == 1

    if write_result == "adjusted":
        assert hex_field.text() == EXTERNAL
        assert ORIGINAL in revert.toolTip()
        return

    assert hex_field.text() == ORIGINAL
    assert not revert.isEnabled()
    if write_result == "unreadable":
        window.readable = True
        poll_timer.tick()
        assert hex_field.text() == window.foreground
        assert ORIGINAL in revert.toolTip()


def test_cancelled_draft_keeps_confirmed_foreground_and_revert_target(qtbot, picker):
    window, _, panel, hex_field, revert = picker
    _type_hex(qtbot, hex_field, EXTERNAL)
    qtbot.keyClick(hex_field, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == EXTERNAL
    widget = panel.findChild(QtWidgets.QSlider)
    start = QtCore.QPoint(widget.handle_x_center(widget.track_rect()), 8)
    far = QtCore.QPoint(widget.width() * 3 // 4, 8)
    _mouse(widget, "press", start)
    _mouse(widget, "move", far)
    assert hex_field.text() != EXTERNAL
    _mouse(widget, "release", start)
    QtWidgets.QApplication.processEvents()
    assert hex_field.text() == window.foreground == EXTERNAL
    assert ORIGINAL in revert.toolTip()
    assert window.writes == [EXTERNAL]


@pytest.mark.parametrize("control", ["hex", "spin"])
def test_external_foreground_discards_unfinished_text(qtbot, picker, poll_timer, control):
    window, _, panel, hex_field, revert = picker
    editor = hex_field if control == "hex" else panel.findChild(QtWidgets.QDoubleSpinBox)
    if control == "hex":
        _type_hex(qtbot, editor, BACKGROUND)
    else:
        _type_number(qtbot, editor, "0.825")
    assert editor.text() == (BACKGROUND if control == "hex" else "0.825")

    window.foreground = EXTERNAL
    poll_timer.tick()
    assert hex_field.text() == EXTERNAL
    assert ORIGINAL in revert.toolTip()
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()

    assert window.writes == []
    assert hex_field.text() == EXTERNAL


def test_hue_at_zero_chroma_does_not_advance_revert(qtbot, picker):
    window, _, panel, hex_field, revert = picker
    grey = "#777777"
    _type_hex(qtbot, hex_field, grey)
    qtbot.keyClick(hex_field, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == grey

    _, chroma, hue = panel.findChildren(QtWidgets.QDoubleSpinBox)
    _type_number(qtbot, hue, "210")
    qtbot.keyClick(hue, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()

    assert hue.value() == 210
    assert window.writes == [grey]
    assert ORIGINAL in revert.toolTip()

    _type_number(qtbot, chroma, "0.08")
    qtbot.keyClick(chroma, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert window.foreground != grey
    assert hue.value() == 210
    qtbot.mouseClick(revert, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert window.foreground == grey
    assert hue.value() == 210
