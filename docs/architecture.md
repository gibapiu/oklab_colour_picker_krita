# OKLab Colour Picker - Architecture

## 1. What this is

A Krita docker for picking colours in **OKLab / OKLCh** - a colour space where equal number steps look like equal visual steps. Lightness ramps stay straight, hue sweeps keep their brightness, and chroma changes don't drift in hue.

For artists, this means a picker that *feels* right. Three slice views - a hue/chroma disk, a hue/lightness disk, and a lightness/chroma rectangle - sit next to an L/C/H panel with sliders, a hex box, and a swatch. Every move goes straight to Krita's foreground colour.

Two things to care about above all:

- **Great feel for artists.** No lag while dragging. No surprise hue jump when chroma drops to zero. No flicker when switching views.
- **Fast by design.** Heavy maths runs on NumPy. The picker caches what it can and never redraws a slice that hasn't changed.

**What this is *not*.** Not a palette manager, not a colour-management tool, not a replacement for Krita's Advanced Colour Selector. It is one focused docker that picks a single foreground colour in a perceptually uniform space.

---

## 2. Core architecture

### 2.1 Layers

The code is split into five layers, stacked bottom to top. Lower layers don't know about higher ones. Only the pure layers (blue) hold colour maths. The controller (yellow) is the single owner of the current colour. Only the top layer touches Krita. Dedicated tests (`tests/test_import_discipline.py`) enforce this.

```mermaid
flowchart LR
    A["<b>domain · models</b><br/><i>pure maths, value objects, interaction state, slice contracts</i>"]
    B["<b>render</b><br/><i>NumPy → RGBA buffers</i>"]
    C["<b>app</b><br/><i>colour ownership, read models, and selector reuse policy</i>"]
    D["<b>ui</b><br/><i>Qt dock and views: emit intent, draw pushed state</i>"]
    E["<b>infrastructure · plugin</b><br/><i>Krita registration + I/O adapters</i>"]
    A --> B --> C --> D --> E
    style A fill:#172b69, color: #ffffff
    style B fill:#172b69, color: #ffffff
    style C fill:#e8a93f, color: #000000
    style D fill:#99460e, color: #000000
    style E fill:#99460e, color: #000000
```

### 2.2 One colour, one owner, one direction

The controller is the only owner of colour state. Views send previews, commits, cancels and Revert requests to it, and it sends the same snapshot to every view.

- **Krita confirms colours.** A colour becomes confirmed only when Krita reports it: as the readback after a write, or as an observed change.
- **Revert history is per main window.** Krita keeps one foreground per main window, shared by all its documents. The controller keeps the confirmed colour and the previous distinct colour for each window.
- **Previews change only the display.** They never reach Krita or Revert history.
- **Revert follows paint changes.** The Revert target moves only when the colour changes at Krita's 8-bit precision. Changing the hue of a grey does not move it.

```mermaid
flowchart LR
    EDIT[Selector or readout] -->|Preview, commit, cancel, revert| CONTROLLER[Controller]
    CONTROLLER -->|Snapshot with Revert target| EDIT
    CONTROLLER -->|Write, then read back| KRITA[Krita foreground]
    KRITA -->|Readback or observed change| CONTROLLER
```

### 2.3 Picking up colour changes from Krita

The controller reads Krita's foreground every 250 ms, on `canvasChanged`, and when the dock opens, all through one path.

- **Unchanged colour:** no effect on the current gesture.
- **External change** (colour swap, popup palette, another docker): the draft and any queued write are discarded, and the picker shows Krita's colour.
- **Document switch:** handled as an external change. Documents in one window share Revert history; each window has its own.
- **Failed or unreadable write:** the picker returns to the confirmed colour. A later read confirms the colour if Krita applied it.
- **No open document:** the picker is disabled and any queued write is discarded. It is enabled again when a document becomes active.

### 2.4 Picker gestures

- **Selectors** draw the indicator at the pointer or keyboard position during an edit, and keep it there after a commit so Krita's rounding does not shift it. External changes reset it.
- **Keyboard edits** preview each step and commit once, on key release.
- **The readout** sends the same requests as the selectors and shows the Revert target from the controller snapshot. External changes discard unfinished input.

### 2.5 Krita 5 and 6 support

Krita 6 (aka 5.3) introduced several breaking changes to Python plugin support:
a different major PyQt version and a partially incompatible Krita API. When both
versions run in parallel, their NumPy builds may also be incompatible.

Three small boundaries keep those differences out of the rest of the plugin:

- `krita_facade.py` presents one plugin-bootstrap API over both Krita versions, including dock registration and enum differences.
- `qt_facade.py` presents one Qt API over PyQt5 and PyQt6, including binding selection and event differences.
- `dependency_paths.py` isolates private binary dependencies by Python ABI, so Krita runtimes that share app data cannot load each other's NumPy extensions.

Everything downstream uses those stable interfaces and stays indifferent to which Krita and Qt versions are running.

An observer checks whether Krita enables the Freehand Brush's `set_no_brush_smoothing` action through `Krita.action()` for recent colours history feature.
With the Toolbox hidden, Freehand Brush strokes entered history and Line tool strokes were excluded in Krita 5.2.9, 5.3.1, and 6.0.0.
The action is available regardless of the selected brush smoothing mode.

---

## 3. UX decisions

Choices made so the picker *feels* right under an artist's hand:

- **Hold the hue at `chroma=0`.** Hue is undefined at zero chroma in maths, but artists expect "raise chroma and get my hue back". The intent object carries the hue even when the paint is neutral grey.
- **Out-of-gamut still drags smoothly.** When the cursor leaves the in-gamut area, the model snaps to the nearest valid point. A dual-ring indicator (solid where you wanted, dashed where it landed) shows what happened - the gesture never breaks.
- **Out-of-gamut fallback stays on the slice.** A colour that can't be painted projects onto the active tab's plane - clamped to that slice's gamut leaf, the same leaf a drag snaps to. One projected colour does every job: the swatch shows it, Krita paints it, and the dashed ring lands on it. The projection never leaves the plane, so the ring is always visible. The fallback is per-slice, chosen by the active tab and built lazily beside its model - so the same pick resolves onto whichever plane you're working on, which is exactly what an artist expects.

```mermaid
flowchart LR
    D([desired colour<br/>out of gamut]) --> P["active slice<br/>project onto plane"]
    P --> R(["one resolved colour<br/>on the slice leaf"])
    R --> S[swatch]
    R --> K[(Krita paint)]
    R --> I["dashed ring<br/>solid = wanted · dashed = landed"]
    style D fill:#99460e, color:#000000
    style R fill:#e8a93f, color:#000000
```

- **Lightness axes show Lr, not raw OKLab L.** Every lightness axis - the L slider and number box, the Lightness / Chroma rectangle, the Hue / Lightness disk - uses [Ottosson's reference-white estimate Lr](https://bottosson.github.io/posts/colorpicker/#intermission---a-new-lightness-estimate-for-oklab), which tracks CIELAB lightness: 0.5 is mid grey. Raw L spends too much of the axis on near-blacks. The colour itself stays plain OKLab end to end - Krita paint, history, gamut maths - and only the axis coordinates convert, in `color_math.lightness_to_lr` / `lr_to_lightness`.
- **Indicator doesn't drift after commit.** The model is queried in OKLCh, not OKLab. Recovering OKLCh from 8-bit paint drifts by ~0.001 - enough to lose the indicator after every commit. Asking in coordinates makes the answer exact.

---

## 4. Performance decisions

Choices made to keep the picker fast under continuous drag:

- **Cache the slice model.** The Qt-free `SelectorModelCache` rebuilds a slice when its fixed coordinate changes. A selector keeps its active gesture's model while refreshing the displayed preview.
- **NumPy on the hot path.** Pixel maths, gamut masks, and snap searches are vectorised. Slice and slider images are RGBA buffers Qt can blit directly.
- **Debounce commits.** Quick drags coalesce into one adapter write on the next event-loop turn - hundreds of mouse-move events become one Krita write.

---

## 5. Ground rules

- **Write self-documenting code.** Let names do the talking. Add a comment only when the *why* isn't obvious from reading.
- **Keep contracts clean between layers.** Make the selector model a full abstract base class - no duck typing. Reach Krita through three named ports: `ForegroundAdapter`, `CommitScheduler`, `ForegroundTimer`. Check import rules with a test, not with trust.
- **Keep host differences at the boundary.** Krita and Qt version details stay behind their dedicated interfaces.
- **Use what the platform gives.** Reach for Krita's `ManagedColor` for profile conversion, NumPy for pixel maths, and Qt's `QImage`, `QTimer`, and signals for the UI. Don't rewrite what already works.
