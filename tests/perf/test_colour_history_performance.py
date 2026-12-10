import os
from statistics import median
from time import perf_counter

import pytest

pytest.importorskip("pytestqt")

from oklab_colour_picker.app.colour_history import ColourHistory
from oklab_colour_picker.infrastructure.krita_history import BrushUseObserver
from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtGui, QtWidgets


class KisQPainterCanvas(QtWidgets.QWidget):
    def tabletEvent(self, event):
        event.accept()


def _tablet_move():
    kind = QtCore.QEvent.Type.TabletMove
    position = QtCore.QPointF(30, 30)
    modifiers = QtCore.Qt.KeyboardModifier.NoModifier
    button = QtCore.Qt.MouseButton.NoButton
    buttons = QtCore.Qt.MouseButton.LeftButton
    if hasattr(QtGui, "QPointingDevice"):
        device = QtGui.QPointingDevice.primaryPointingDevice()
        return QtGui.QTabletEvent(kind, device, position, position, 0.5, 0, 0, 0, 0, 0,
                                  modifiers, button, buttons)
    return QtGui.QTabletEvent(kind, position, position, 2, 1, 0.5, 0, 0, 0, 0, 0,
                              modifiers, 1, button, buttons)


@pytest.mark.perf
@pytest.mark.qt
def test_tablet_move_burst_with_colour_history_open_meets_budget(qtbot, record_property):
    main = QtWidgets.QMainWindow()
    qtbot.addWidget(main)
    canvas = KisQPainterCanvas(main)
    main.setCentralWidget(canvas)
    dock = QtWidgets.QDockWidget("OKLab Colour Selector", main)
    dock.setWidget(QtWidgets.QWidget())
    main.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
    BrushUseObserver(dock, object(), ColourHistory())
    main.show()
    dock.show()
    QtWidgets.QApplication.processEvents()

    count = 4000
    event = _tablet_move()
    send_event = QtCore.QCoreApplication.sendEvent
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(count):
            send_event(canvas, event)
        samples.append(perf_counter() - start)

    elapsed = median(samples)
    record_property("tablet_move_burst_median_ms", round(elapsed * 1000, 2))
    budget = 0.025 * (2 if os.environ.get("CI") else 1)
    assert elapsed <= budget, f"{count} tablet moves took {elapsed:.4f}s, budget {budget:.4f}s"
