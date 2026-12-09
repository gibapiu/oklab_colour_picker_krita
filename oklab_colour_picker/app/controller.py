"""Controller state and Krita foreground synchronization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol, Sequence

import numpy as np

from oklab_colour_picker.domain.colour_presentation import (
    ColourPresenter,
    PresentedColour,
    default_colour_presenter,
)
from oklab_colour_picker.domain.colour_state import (
    ColourIntent,
    normalize_oklab_for_krita,
)
from oklab_colour_picker.domain.gamut_fallback import FallbackStrategy


class ChangeKind(Enum):
    PREVIEW = "preview"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    EXTERNAL = "external"
    INITIAL = "initial"


@dataclass(frozen=True)
class ColourSnapshot:
    colour: PresentedColour
    kind: ChangeKind
    previous: ColourIntent | None = None


ColourListener = Callable[[ColourSnapshot | None], None]
FallbackStrategyProvider = Callable[[ColourIntent], FallbackStrategy]
LOGGER = logging.getLogger(__name__)


class ForegroundAdapter(Protocol):
    def active_view(self) -> object | None: ...

    def window_of(self, view: object) -> object: ...

    def read_foreground(self, view: object) -> np.ndarray | None: ...

    def write_foreground(self, view: object, oklab: Sequence[float]) -> np.ndarray | None: ...


class CommitScheduler(Protocol):
    def call_soon(self, callback: Callable[[], None]) -> None: ...


class ForegroundTimer(Protocol):
    def start(self, callback: Callable[[], None]) -> None: ...

    def stop(self) -> None: ...


class ImmediateScheduler:
    """Synchronous fallback for tests or non-Qt hosts."""

    def call_soon(self, callback: Callable[[], None]) -> None:
        callback()


@dataclass(eq=False)
class _WindowForeground:
    window: object
    view: object
    confirmed: ColourIntent
    previous: ColourIntent | None = None


@dataclass(eq=False)
class _PendingCommit:
    intent: ColourIntent


class ColourPickerController:
    def __init__(
        self,
        adapter: ForegroundAdapter,
        *,
        scheduler: CommitScheduler | None = None,
        foreground_timer: ForegroundTimer | None = None,
        presenter: ColourPresenter | None = None,
    ) -> None:
        self._adapter = adapter
        self._scheduler = scheduler if scheduler is not None else ImmediateScheduler()
        self._foreground_timer = foreground_timer
        self._presenter = presenter or default_colour_presenter()
        self._fallback_strategy_provider: FallbackStrategyProvider | None = None
        self._colour_listeners: list[ColourListener] = []
        self._windows: list[_WindowForeground] = []
        self._active: _WindowForeground | None = None
        self._draft: ColourIntent | None = None
        self._pending: _PendingCommit | None = None

        self.sync_external_foreground()
        if self._foreground_timer is not None:
            self._foreground_timer.start(self.sync_external_foreground)

    def close(self, *_args: object) -> None:
        if self._foreground_timer is not None:
            self._foreground_timer.stop()
        self._clear_edit()

    @property
    def selected_colour(self) -> np.ndarray | None:
        intent = self.selected_intent
        return None if intent is None else intent.paint_oklab

    @property
    def selected_intent(self) -> ColourIntent | None:
        return self._displayed_intent(self._active) if self._active else None

    def add_colour_listener(self, listener: ColourListener) -> None:
        if self._active is None:
            self.sync_external_foreground()
        self._colour_listeners.append(listener)
        if self._active:
            self._notify(listener, self._snapshot(self._active, ChangeKind.INITIAL))

    def remove_colour_listener(self, listener: ColourListener) -> None:
        if listener in self._colour_listeners:
            self._colour_listeners.remove(listener)

    def set_fallback_strategy_provider(
        self, provider: FallbackStrategyProvider | None
    ) -> None:
        self._fallback_strategy_provider = provider

    def reproject(self) -> None:
        if self._active:
            self._broadcast(self._active, ChangeKind.PREVIEW)

    def set_preview_colour(self, value: ColourIntent | Sequence[float]) -> None:
        if scope := self._active:
            self._draft = ColourIntent.from_value(value, achromatic_hue=self._displayed_intent(scope).hue)
            self._broadcast(scope, ChangeKind.PREVIEW)

    def cancel_edit(self) -> None:
        if self._draft:
            self._roll_back()

    def request_foreground_commit(self, value: ColourIntent | Sequence[float]) -> None:
        if scope := self._active:
            intent = ColourIntent.from_value(value, achromatic_hue=self._displayed_intent(scope).hue)
            self._queue_commit(intent)

    def request_revert(self) -> None:
        if self._active and self._active.previous:
            self._queue_commit(self._active.previous)

    def sync_external_foreground(self) -> None:
        view = self._adapter.active_view()
        if view is None:
            self._lose_foreground()
            return

        foreground = self._adapter.read_foreground(view)
        if foreground is None:
            if self._active and self._active.view != view:
                self._lose_foreground()
            elif self._pending:
                self._pending = None
                self._roll_back()
            return

        if self._active and self._active.view == view:
            self._confirm(foreground, ChangeKind.EXTERNAL)
            return

        self._clear_edit()
        window = self._adapter.window_of(view)
        for known in self._windows:
            if known.window == window:
                known.view = view
                self._active = known
                self._confirm(foreground, ChangeKind.INITIAL)
                return

        hue = self._active.confirmed.hue if self._active else 0.0
        paint = normalize_oklab_for_krita(foreground)
        self._active = _WindowForeground(window, view, ColourIntent.from_oklab(paint, achromatic_hue=hue))
        self._windows.append(self._active)
        self._broadcast(self._active, ChangeKind.INITIAL)

    def _queue_commit(self, intent: ColourIntent) -> None:
        if self._pending:
            self._pending.intent = intent
        else:
            pending = _PendingCommit(intent)
            self._pending = pending
            self._scheduler.call_soon(lambda: self._flush_commit(pending))

    def _flush_commit(self, pending: _PendingCommit) -> None:
        if not self._survives_foreground_sync(pending):
            return
        self._pending = None
        active = self._active
        presented = self._present(pending.intent)
        intent = pending.intent if presented.in_gamut else presented.fallback.resolved
        readback = active.confirmed.paint_oklab
        if not intent.quantized_paint_equal(active.confirmed):
            readback = self._adapter.write_foreground(active.view, intent.paint_oklab)
        if readback is None:
            self._roll_back()
        else:
            self._confirm(readback, ChangeKind.COMMIT, requested=intent)

    def _survives_foreground_sync(self, pending: _PendingCommit) -> bool:
        if pending is not self._pending:
            return False
        self.sync_external_foreground()
        return pending is self._pending

    def _confirm(
        self,
        foreground: Sequence[float],
        kind: ChangeKind,
        *,
        requested: ColourIntent | None = None,
    ) -> None:
        active = self._active
        paint = normalize_oklab_for_krita(foreground)
        changed = not np.array_equal(paint, active.confirmed.quantized_paint_oklab)
        if not changed and kind is ChangeKind.EXTERNAL:
            return

        confirmed = active.confirmed
        if changed:
            active.previous = confirmed
        if requested and np.array_equal(paint, requested.quantized_paint_oklab):
            active.confirmed = requested.with_krita_paint_oklab(paint)
        elif changed:
            active.confirmed = ColourIntent.from_oklab(paint, achromatic_hue=confirmed.hue)
        self._clear_edit()
        self._broadcast(active, kind)

    def _roll_back(self) -> None:
        self._draft = None
        self._broadcast(self._active, ChangeKind.ROLLBACK)

    def _lose_foreground(self) -> None:
        lost, self._active = self._active, None
        self._clear_edit()
        if lost:
            self._publish(None)

    def _clear_edit(self) -> None:
        self._draft = None
        self._pending = None

    def _displayed_intent(self, scope: _WindowForeground) -> ColourIntent:
        return self._draft or scope.confirmed

    def _snapshot(self, scope: _WindowForeground, kind: ChangeKind) -> ColourSnapshot:
        return ColourSnapshot(self._present(self._displayed_intent(scope)), kind, scope.previous)

    def _broadcast(self, scope: _WindowForeground, kind: ChangeKind) -> None:
        if self._colour_listeners:
            self._publish(self._snapshot(scope, kind))

    def _publish(self, snapshot: ColourSnapshot | None) -> None:
        for listener in tuple(self._colour_listeners):
            self._notify(listener, snapshot)

    def _notify(self, listener: ColourListener, snapshot: ColourSnapshot | None) -> None:
        try:
            listener(snapshot)
        except Exception:
            LOGGER.exception("colour listener failed")

    def _present(self, intent: ColourIntent) -> PresentedColour:
        if self._fallback_strategy_provider is None:
            return self._presenter.present(intent)
        strategy = self._fallback_strategy_provider(intent)
        return self._presenter.with_fallback_strategy(strategy).present(intent)
