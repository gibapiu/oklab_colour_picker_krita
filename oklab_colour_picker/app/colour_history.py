"""Recently used paint colours and the user's history preferences."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from oklab_colour_picker.domain.color_math import oklab_to_srgb8


MIN_HISTORY_SIZE = 3
MAX_HISTORY_SIZE = 32

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ColourHistoryState:
    shown: bool = True
    size: int = 12
    colours: tuple[bytes, ...] = ()


class ColourHistory:
    """Share the newest-first sRGB swatches and preferences across pickers."""

    def __init__(
        self,
        state: ColourHistoryState = ColourHistoryState(),
        save: Callable[[ColourHistoryState], None] | None = None,
    ) -> None:
        self._state = state
        self._save = save
        self._listeners: list[Callable[[ColourHistoryState], None]] = []

    def subscribe(self, listener: Callable[[ColourHistoryState], None]) -> Callable[[], None]:
        self._listeners.append(listener)
        self._notify(listener, self._state)
        return lambda: self._listeners.remove(listener)

    def set_shown(self, shown: bool) -> None:
        self._update(replace(self._state, shown=shown))

    def set_size(self, size: int) -> None:
        size = max(MIN_HISTORY_SIZE, min(size, MAX_HISTORY_SIZE))
        self._update(replace(self._state, size=size, colours=self._state.colours[:size]))

    def clear(self) -> None:
        self._update(replace(self._state, colours=()))

    def remember(self, paint_oklab: Sequence[float]) -> None:
        if self._state.shown:
            colour = oklab_to_srgb8(paint_oklab).tobytes()
            others = tuple(previous for previous in self._state.colours if previous != colour)
            self._update(replace(self._state, colours=(colour, *others)[:self._state.size]))

    def _update(self, state: ColourHistoryState) -> None:
        if state == self._state:
            return
        self._state = state
        if self._save is not None:
            try:
                self._save(state)
            except Exception:
                logger.exception("Could not save colour history")
        for listener in tuple(self._listeners):
            self._notify(listener, state)

    @staticmethod
    def _notify(listener: Callable[[ColourHistoryState], None], state: ColourHistoryState) -> None:
        try:
            listener(state)
        except Exception:
            logger.exception("Could not update a colour history listener")
