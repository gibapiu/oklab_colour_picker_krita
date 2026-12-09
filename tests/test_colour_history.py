from oklab_colour_picker.app.colour_history import ColourHistory


def test_history_saves_and_updates_other_pickers_when_a_panel_cannot_refresh():
    saved = []
    visible = []

    def broken_panel(state):
        if state.colours:
            raise RuntimeError("panel is unavailable")

    history = ColourHistory(save=saved.append)
    history.subscribe(broken_panel)
    history.subscribe(visible.append)
    history.remember((0.5, 0.0, 0.0))

    assert len(saved) == 1
    assert len(visible) == 2
    assert visible[-1] == saved[0]
    assert len(visible[-1].colours) == 1
