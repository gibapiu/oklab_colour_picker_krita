# Usage

Open the docker from **Settings &rarr; Dockers &rarr; OKLab Colour Selector**
and dock it wherever it fits your workspace.

## Selector tabs

Each tab fixes one OKLCh axis and lets you pick the other two on a 2D slice:

- **Hue / Chroma** &mdash; pick hue and saturation at a fixed lightness.
  Good for picking different colors without breaking the light and dark balance.
- **Hue / Lightness** &mdash; pick hue and lightness at a fixed chroma.
  Good for cases where you need a locked chroma, for example keeping the shadow saturation on the level.
- **Lightness / Chroma** &mdash; pick lightness and saturation at a fixed hue.
  Closer to a regular color picker, but allows you to see the limits of each hue.

The axis the tab keeps fixed is the one you control with the matching Lr, C,
or H slider underneath.

The **Lr slider and number box**, the radius of the **Hue / Lightness** disk, and the vertical axis of the **Lightness / Chroma** rectangle all use **reference-white lightness (Lr)**.
The scale runs from 0 for black to 1 for white. At zero chroma, 0.5 gives a mid-grey.

## Controls

- **Drag** inside the selector to preview live, **release** to commit.
- **Lr, C, H gradient sliders** for lightness, chroma, and hue.
- **Number boxes** for precise values.
- **Hex field** on the swatch — type six digits, with or without `#`.
- **Revert arrow** on the swatch jumps back to the previous colour.

## Colour History

The row below the Lr/C/H sliders keeps recent freehand brush colours, newest first.
Click a swatch to restore it as the foreground colour.
Use the button at the start of the row to clear the list.

Use the menu at the left end of the tab bar to set:
- **History Size** (3–32 colours, default is 12)
- toggle **Show Colour History**.

Hiding the row frees its space. Colour history records only while the picker and history row are visible.
The saved swatches and settings are restored when Krita restarts.

## Out of gamut

Intrinsic differences between colors mean that some colors do no fit into you LCH selection. If your pick sits outside the
visible gamut, the swatch shows a small **⚠** marker and the committed colour
is clipped to the closest in-gamut neighbour.

## Sync

Switching tabs keeps the current colour — you're just looking at it from a
different angle. The docker reads and writes Krita's foreground colour, so it
stays in sync with any other color changes you do.
