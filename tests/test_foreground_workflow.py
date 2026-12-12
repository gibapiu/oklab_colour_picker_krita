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
from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtGui, QtWidgets
from oklab_colour_picker.plugin import create_dock_widget_class
from oklab_colour_picker.ui.readout.axis import GradientSlider
from oklab_colour_picker.ui.readout.panel import ReadoutPanel
from oklab_colour_picker.ui.readout.swatch import UnifiedSwatch
from tests.helpers import FakeForegroundTimer
from tests.qt_helpers import accessible_child, focus_event, key_event, mouse_event, rendered_rgb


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


class KisQPainterCanvas(QtWidgets.QWidget):
    pass


class PaintingView(View):
    def document(self):
        node = SimpleNamespace(locked=lambda: False, visible=lambda: True, parentNode=lambda: None)
        return SimpleNamespace(activeNode=lambda: node)

    def currentBlendingMode(self):
        return "normal"

    def paintingOpacity(self):
        return 1.0


@pytest.fixture
def painting_workspace(qtbot):
    krita = Krita()
    window = krita.window
    main = QtWidgets.QMainWindow()
    qtbot.addWidget(main)
    canvas = KisQPainterCanvas(main)
    main.setCentralWidget(canvas)
    window.freehand_selected = True
    smoothing = SimpleNamespace(isEnabled=lambda: window.freehand_selected)
    eraser = main.addToolBar("Brush").addAction("Eraser")
    eraser.setCheckable(True)
    window.qwindow = lambda: main
    window.activeView = lambda: PaintingView(window, canvas)
    actions = {"set_no_brush_smoothing": smoothing, "erase_action": eraser}
    krita.action = actions.get
    settings = {}
    krita.readSetting = lambda group, name, default: settings.get((group, name), default)
    krita.writeSetting = lambda group, name, value: settings.update({(group, name): value})

    def open_picker(*, visible=True):
        controller = ColourPickerController(
            KritaForegroundAdapter(krita, managed_color_factory=ManagedColour),
            scheduler=QtSingleShotScheduler(),
        )
        dock_type = create_dock_widget_class(
            QtWidgets.QDockWidget,
            controller_factory=lambda: controller,
            krita_instance=krita,
        )
        dock = dock_type()
        if not visible:
            dock.hide()
        main.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        if visible:
            dock.show()
        return dock.widget()

    main.resize(760, 470)
    main.show()
    return window, canvas, eraser, open_picker


def _visible_history_buttons(panel):
    return [
        button for button in panel.findChildren(QtWidgets.QToolButton)
        if button.isVisible() and button.accessibleName().startswith("Use #")
    ]


def _history_colours(panel):
    return [button.toolTip().lower() for button in _visible_history_buttons(panel)]


def _paint(canvas, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
    point = canvas.rect().center()
    for phase in ("press", "release"):
        QtCore.QCoreApplication.sendEvent(canvas, mouse_event(phase, point, modifiers=modifiers))
    QtWidgets.QApplication.processEvents()


def test_history_recalls_painted_foregrounds_in_order(qtbot, painting_workspace):
    window, canvas, eraser, open_picker = painting_workspace
    panel = open_picker()
    editor = panel.findChild(UnifiedSwatch).findChild(QtWidgets.QLineEdit)
    _commit_hex(qtbot, editor, EXTERNAL)
    assert _history_colours(panel) == []

    _paint(canvas)
    window.foreground = ORIGINAL
    _paint(canvas)
    window.foreground = BACKGROUND
    window.freehand_selected = False
    _paint(canvas)
    window.freehand_selected = True
    _paint(canvas, QtCore.Qt.KeyboardModifier.ControlModifier)
    QtCore.QCoreApplication.sendEvent(canvas, key_event("press", "Space"))
    _paint(canvas)
    QtCore.QCoreApplication.sendEvent(canvas, key_event("release", "Space"))
    eraser.setChecked(True)
    _paint(canvas)
    eraser.setChecked(False)
    assert _history_colours(panel) == [ORIGINAL, EXTERNAL]

    _click(qtbot, _visible_history_buttons(panel)[1])
    assert window.foreground == EXTERNAL
    assert _history_colours(panel) == [ORIGINAL, EXTERNAL]
    _paint(canvas)
    assert _history_colours(panel) == [EXTERNAL, ORIGINAL]

    clear = next(
        button for button in panel.findChildren(QtWidgets.QToolButton)
        if button.accessibleName() == "Clear Colour History"
    )
    _click(qtbot, clear)
    assert _history_colours(panel) == []


def test_history_size_visibility_and_swatches_survive_reopening(qtbot, painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker()
    settings = next(
        button.menu() for button in panel.findChildren(QtWidgets.QToolButton)
        if button.accessibleName() == "Colour Picker Settings"
    )

    def choose_size():
        dialog = QtWidgets.QApplication.activeModalWidget()
        field = dialog.findChild(QtWidgets.QSpinBox)
        limits_and_default.extend((field.minimum(), field.maximum(), field.value()))
        field.setValue(3)
        dialog.accept()

    limits_and_default = []
    QtCore.QTimer.singleShot(0, choose_size)
    next(action for action in settings.actions() if action.text().startswith("History Size")).trigger()
    assert limits_and_default == [3, 32, 12]

    for colour in (ORIGINAL, EXTERNAL, BACKGROUND, "#447788"):
        window.foreground = colour
        _paint(canvas)
    expected = ["#447788", BACKGROUND, EXTERNAL]
    assert _history_colours(panel) == expected

    tab_area = panel.findChild(QtWidgets.QTabWidget)
    menu_button = tab_area.cornerWidget(QtCore.Qt.Corner.TopLeftCorner)
    assert menu_button.menu() is settings
    tab_bar = tab_area.tabBar().geometry()
    assert menu_button.geometry().right() < tab_bar.left()
    assert tab_bar.top() <= menu_button.geometry().center().y() <= tab_bar.bottom()
    first, second, *_ = _visible_history_buttons(panel)
    first_position = first.mapTo(panel, QtCore.QPoint())
    second_position = second.mapTo(panel, QtCore.QPoint())
    assert first_position.y() == second_position.y()
    assert first_position.x() < second_position.x()
    assert all(
        first_position.y() > slider.mapTo(panel, slider.rect().bottomLeft()).y()
        for slider in panel.findChildren(QtWidgets.QSlider)
    )
    shown_height = tab_area.height()
    show = next(action for action in settings.actions() if action.text() == "Show Colour History")
    show.trigger()
    QtWidgets.QApplication.processEvents()
    assert tab_area.height() > shown_height

    window.foreground = "#111111"
    _paint(canvas)
    panel.parentWidget().close()
    reopened = open_picker()
    assert not _visible_history_buttons(reopened)
    menu = next(button.menu() for button in reopened.findChildren(QtWidgets.QToolButton) if button.menu())
    next(action for action in menu.actions() if action.text() == "Show Colour History").trigger()
    QtWidgets.QApplication.processEvents()
    assert _history_colours(reopened) == expected
    _paint(canvas)
    assert _history_colours(reopened) == ["#111111", *expected[:2]]


def test_history_scrolls_horizontally_to_the_oldest_swatch(qtbot, painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker()
    panel.parentWidget().setFixedWidth(270)
    colours = [f"#{channel:02x}4a66" for channel in range(20, 140, 10)]
    for colour in colours:
        window.foreground = colour
        _paint(canvas)

    history = panel.findChild(QtWidgets.QScrollArea)
    scrollbar = history.horizontalScrollBar()
    oldest = _visible_history_buttons(panel)[-1]
    assert oldest.mapTo(history.viewport(), oldest.rect().center()).x() > history.viewport().width()
    qtbot.keyClick(scrollbar, QtCore.Qt.Key.Key_End)
    assert history.viewport().rect().contains(oldest.mapTo(history.viewport(), oldest.rect().center()))
    _click(qtbot, oldest)
    assert window.foreground == colours[0]


def test_history_only_records_while_picker_is_open(painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker(visible=False)
    dock = panel.parentWidget()
    _paint(canvas)
    dock.show()
    QtWidgets.QApplication.processEvents()
    assert _history_colours(panel) == []

    _paint(canvas)
    dock.close()
    window.foreground = EXTERNAL
    _paint(canvas)

    dock.show()
    QtWidgets.QApplication.processEvents()
    assert _history_colours(panel) == [ORIGINAL]
    _paint(canvas)
    assert _history_colours(panel) == [EXTERNAL, ORIGINAL]


def test_brush_observation_recovers_after_krita_api_errors(painting_workspace, monkeypatch, caplog):
    _window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker()

    def unavailable(_view):
        raise TypeError("brush settings unavailable")

    with monkeypatch.context() as broken_api:
        broken_api.setattr(PaintingView, "currentBlendingMode", unavailable)
        _paint(canvas)
        _paint(canvas)
    assert _history_colours(panel) == []
    assert caplog.text.count("Could not observe Krita brush use") == 1

    _paint(canvas)
    assert _history_colours(panel) == [ORIGINAL]


class KritaCanvasInput(QtCore.QObject):
    """Consumes canvas input and moves its filter to the front on focus, like Krita's."""

    _CONSUMED = {
        QtCore.QEvent.Type.MouseButtonPress,
        QtCore.QEvent.Type.MouseButtonRelease,
        QtCore.QEvent.Type.KeyPress,
    }

    def __init__(self, canvas):
        super().__init__(canvas)
        canvas.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.FocusIn:
            watched.removeEventFilter(self)
            watched.installEventFilter(self)
        return event.type() in self._CONSUMED


def _enter(canvas):
    point = QtCore.QPointF(canvas.rect().center())
    QtCore.QCoreApplication.sendEvent(canvas, QtGui.QEnterEvent(point, point, point))
    QtWidgets.QApplication.processEvents()


def test_history_moves_ahead_of_krita_canvas_input(qtbot, painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker()

    KritaCanvasInput(canvas)
    _paint(canvas)
    assert _history_colours(panel) == []
    _enter(canvas)
    _paint(canvas)
    assert _history_colours(panel) == [ORIGINAL]

    window.foreground = EXTERNAL
    QtCore.QCoreApplication.sendEvent(canvas, focus_event("in"))
    QtWidgets.QApplication.processEvents()
    _paint(canvas)
    assert _history_colours(panel) == [EXTERNAL, ORIGINAL]

    window.foreground = BACKGROUND
    panel.parentWidget().canvasChanged(object())
    KritaCanvasInput(canvas)
    QtWidgets.QApplication.processEvents()
    _paint(canvas)
    assert _history_colours(panel) == [BACKGROUND, EXTERNAL, ORIGINAL]


def test_first_mouse_stroke_that_focuses_the_canvas_is_recorded(qtbot, painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    panel = open_picker()
    KritaCanvasInput(canvas)
    _enter(canvas)
    editor = panel.findChild(UnifiedSwatch).findChild(QtWidgets.QLineEdit)
    editor.setFocus()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is editor)

    window.foreground = EXTERNAL
    qtbot.mouseClick(canvas, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert QtWidgets.QApplication.focusWidget() is canvas
    assert _history_colours(panel) == [EXTERNAL]


def test_space_held_in_a_docker_skips_the_canvas_drag(qtbot, painting_workspace):
    window, canvas, _eraser, open_picker = painting_workspace
    panel = open_picker()
    panel.window().activateWindow()
    editor = panel.findChild(UnifiedSwatch).findChild(QtWidgets.QLineEdit)
    editor.setFocus()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is editor)

    QtCore.QCoreApplication.sendEvent(editor, key_event("press", "Space"))
    _paint(canvas)
    assert _history_colours(panel) == []

    QtCore.QCoreApplication.sendEvent(editor, key_event("release", "Space"))
    _paint(canvas)
    assert _history_colours(panel) == [ORIGINAL]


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
    readout = panel.findChild(ReadoutPanel)
    slider = accessible_child(readout, GradientSlider, "Lightness slider")
    chroma_field = accessible_child(readout, QtWidgets.QDoubleSpinBox, "Chroma")
    widget, start, end = _drag_target(panel, "selector")
    middle = start + (end - start) / 2
    refresh_rate = 4.0
    monkeypatch.setattr(readout, "screen", lambda: SimpleNamespace(refreshRate=lambda: refresh_rate))

    def track_colours():
        track = slider.track_rect()
        points = (
            QtCore.QPoint(track.left() + round((track.width() - 1) * fraction), track.center().y())
            for fraction in (0.35, 0.65, 0.8)
        )
        return rendered_rgb(slider, *points)

    original_track = track_colours()
    _mouse(widget, "press", start)
    _mouse(widget, "move", start + (end - start) / 4)
    qtbot.waitUntil(lambda: track_colours() != original_track)
    first_hex = hex_field.text()
    first_track = track_colours()

    _mouse(widget, "move", middle)
    latest = start + (end - start) * 3 / 4
    _mouse(widget, "move", latest)
    selection = widget.intent_at((latest.x(), latest.y()))
    assert selection is not None
    assert track_colours() == first_track
    assert hex_field.text() != first_hex
    assert chroma_field.value() == pytest.approx(selection.chroma, abs=0.001)
    assert widget.indicator_position() == (latest.x(), latest.y())

    qtbot.waitUntil(lambda: track_colours() != first_track)
    preview_track = track_colours()
    _mouse(widget, "move", start)
    assert track_colours() == preview_track
    _mouse(widget, "release", end)
    QtWidgets.QApplication.processEvents()
    committed_track = track_colours()
    assert committed_track != preview_track
    assert hex_field.text() == window.foreground
    qtbot.wait(round(1000 / refresh_rate) + 50)
    assert track_colours() == committed_track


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
    assert panel.findChild(QtWidgets.QTabWidget).cornerWidget(QtCore.Qt.Corner.TopLeftCorner).isEnabled()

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
