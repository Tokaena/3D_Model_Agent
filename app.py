"""
app.py - local web UI for the figurine pipeline (preprocessing step for now).

Run:
    pip install gradio
    python app.py
A browser tab opens at http://127.0.0.1:7860 (local only).

Flow:
  1. Drop images (or click to browse). They are all treated as views of ONE character.
  2. The drop box shrinks to "+ Add images" / "Clear", and a row of previews appears with
     the filename above each image and an angle dropdown below it (pre-filled from the
     filename when it contains front, left, back, right or top). Model, Resolution and
     Output fill sit above the row.
  3. "Process" cuts out the backgrounds and sizes every view to the same character
     height, with a progress bar showing elapsed and estimated time. Results appear under
     the matching input with a small badge.

Hover over any control for a short explanation (see ui_theme.py, which also holds the
styling). The logic lives in plain functions so it can be tested without Gradio; all
Gradio code is inside build_ui().
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

import preprocess as pp
import ui_theme

# Shown in the page title and the browser tab. Change it here and nowhere else.
APP_NAME = "Meshsmith"

# Most views one character can have. The UI has one preview slot per view.
MAX_VIEWS = 8

# (label shown, value used). "Left" means the camera sees the character's left side.
ANGLE_CHOICES = [
    ("Front", "front"),
    ("Left", "left"),
    ("Back", "back"),
    ("Right", "right"),
    ("Top", "top"),
    ("Unknown", "unspecified"),
]
MODEL_CHOICES = [
    ("General", "isnet-general-use"),
    ("Anime", "isnet-anime"),
    ("Quality", "birefnet-general"),
]
SIZE_CHOICES = [256, 512, 768, 1024]

# A view that had to be enlarged more than this to reach the output size will look soft.
LOW_RES_SCALE = 1.5

NAME_LIMIT = 20       # characters of a filename shown above each preview
POLL_SECONDS = 0.25   # how often the progress bar refreshes while a run is going

# Where learned timings are kept (so estimates improve from run to run).
TIMING_FILE = pp.OUTPUT_DIR.parent / "timing.json"

# Seconds, used for the very first estimate before anything has been measured.
# "load": loading a model, "cut": cutting out one image, "skip": preparing an image that
# is already transparent, "finish": framing and saving, per image.
DEFAULT_SECONDS = {"load": 4.0, "cut": 3.0, "skip": 0.4, "finish": 0.15}


# --------------------------------------------------------------------------- #
# Image list handling (no Gradio)
# --------------------------------------------------------------------------- #


def path_of(f) -> str:
    """Path of an uploaded file, whatever shape this Gradio version hands us."""
    if isinstance(f, (str, Path)):
        return str(f)
    if isinstance(f, dict):
        return str(f.get("path") or f.get("name"))
    return str(getattr(f, "name", f))


def short_name(name: str, limit: int = NAME_LIMIT) -> str:
    """Shorten a long filename but keep its extension: 'very_long_name.png' -> 'very_long_na….png'."""
    if len(name) <= limit:
        return name
    stem, ext = Path(name).stem, Path(name).suffix
    keep = max(1, limit - len(ext) - 1)
    return stem[:keep] + "…" + ext


def add_images(
    paths: Sequence[str],
    angles: Sequence[str],
    new_paths: Sequence[str],
    max_views: int = MAX_VIEWS,
) -> tuple[list[str], list[str], str]:
    """Append newly uploaded files. Existing images keep their chosen angle.

    Skips files that are already loaded, guesses the angle of new ones from their
    filename, and stops at max_views. Returns (paths, angles, notice).
    """
    paths, angles = list(paths), list(angles)
    notice = ""
    for p in new_paths:
        p = str(p)
        if p in paths:
            continue
        if len(paths) >= max_views:
            notice = f"Max {max_views} images"
            break
        paths.append(p)
        angles.append(pp.guess_angle(p) or "unspecified")
    return paths, angles, notice


def remove_image(paths: Sequence[str], angles: Sequence[str], index: int) -> tuple[list[str], list[str]]:
    """Drop one image (and its angle) by position."""
    paths, angles = list(paths), list(angles)
    if 0 <= index < len(paths):
        del paths[index]
        del angles[index]
    return paths, angles


def layout_for(paths: Sequence[str], angles: Sequence[str], notice: str = "") -> dict:
    """What the page should show for the current set of loaded images (plain data)."""
    slots = []
    for i in range(MAX_VIEWS):
        if i < len(paths):
            slots.append({
                "visible": True,
                "name": short_name(Path(paths[i]).name),
                "image": paths[i],
                "angle": angles[i],
            })
        else:
            slots.append({"visible": False, "name": "", "image": None, "angle": "unspecified"})
    return {
        "paths": list(paths),
        "loaded": bool(paths),          # settings, preview row and Process button
        "drop_visible": not paths,      # the big drop box
        "notice": notice,
        "slots": slots,
    }


def badge_for(info: dict) -> str:
    """Small caption under a result: "62% of photo", plus "⚠ cropped" / "⚠ low-res" flags."""
    parts = [f"{round(info.get('frame_fill', 0) * 100)}% of photo"]
    if info.get("cropped"):
        parts.append("⚠ cropped")
    if info.get("scale", 0) > LOW_RES_SCALE:
        parts.append("⚠ low-res")
    return " · ".join(parts)


def mini_html(run_dir: str | Path | None, thumb: int = 56) -> str:
    """A compact strip of thumbnails of a finished run, shown when the step is minimized."""
    note = '<div class="mini-strip"><span class="mini-note">Nothing processed yet</span></div>'
    if not run_dir or not Path(run_dir).is_dir():
        return note
    files = sorted(Path(run_dir).glob("*_rgb.png"))
    imgs = []
    for f in files:
        try:
            with Image.open(f) as im:
                small = im.convert("RGB")
                small.thumbnail((thumb * 2, thumb * 2))     # twice the display size, so it stays sharp
                buf = io.BytesIO()
                small.save(buf, "PNG")
        except OSError:
            continue
        label = html_lib.escape(f.stem.removesuffix("_rgb"), quote=True)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        imgs.append(f'<img alt="{label}" title="{label}" src="data:image/png;base64,{data}">')
    if not imgs:
        return note
    return f'<div class="mini-strip">{"".join(imgs)}<span class="mini-note">{len(imgs)} view{"s" if len(imgs) != 1 else ""} ready</span></div>'


def status_for(result: dict, angles: Sequence[str]) -> str:
    """One line under the Process button: problems only, empty when all is well."""
    msgs = list(pp.angle_issues(angles)) if result["items"] else []
    for name, msg in result["errors"]:
        msgs.append(msg if name == "views" else f"{name}: {msg}")
    return ("⚠ " + " · ".join(msgs)) if msgs else ""


# --------------------------------------------------------------------------- #
# Processing (no Gradio)
# --------------------------------------------------------------------------- #


def process_files(
    paths: Sequence[str],
    angles: Sequence[str | None] | None = None,
    views: bool = True,
    size: int = 512,
    fg_ratio: float = 0.85,
    model: str = "isnet-general-use",
    remove_bg: bool = True,
    out_root: str | Path | None = None,
    bg_remover: Callable | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cut_flags: Sequence[bool] | None = None,
) -> dict:
    """Run preprocessing for the UI.

    views=True (the UI's only mode): all paths are views of ONE character, sized to the
    same character height and ordered front/left/back/right/top. views=False: each path
    is its own character.

    on_progress(done, total, name) is called as the run advances: (-1, n, "Loading model")
    before the model loads, (i, n, name) as each image starts, (n, n, "finishing") when
    the images are done and framing starts, and (n, n, "done") at the very end.
    cut_flags says which images need background removal (computed if not given).

    Every call writes into its own timestamped folder under out_root.

    Returns {"run_dir": Path, "items": [...], "slots": [...], "errors": [(name, message)]}.
    `items` are in processing order (front, left, back, ...); `slots` is aligned with the
    input `paths` (None where an image failed) so a UI can put each result under its input.
    """
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("No images given.")
    if angles is None:
        angles = [None] * len(paths)

    # Load the model up front, so its start-up time is its own step rather than being
    # hidden inside the first image.
    if remove_bg and bg_remover is None:
        if cut_flags is None:
            cut_flags = [pp.needs_cutout(p) for p in paths]
        if any(cut_flags) and not pp.session_loaded(model):
            if on_progress:
                on_progress(-1, len(paths), "Loading model")
            pp.get_rembg_session(model)   # raises ImportError with an install hint if rembg is missing

    out_root = Path(out_root) if out_root is not None else pp.OUTPUT_DIR
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / stamp
    # Two runs in the same second would share a folder; add a suffix instead.
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = out_root / f"{stamp}-{n}"
    run_dir.mkdir(parents=True)

    common = dict(
        out_dir=run_dir, size=size, fg_ratio=fg_ratio, remove_bg=remove_bg,
        rembg_model=model, bg_remover=bg_remover,
    )
    items: list[pp.PreprocessResult] = []
    slots: list[pp.PreprocessResult | None] = [None] * len(paths)
    errors: list[tuple[str, str]] = []

    if views:
        if len(paths) > MAX_VIEWS:
            raise ValueError(f"Up to {MAX_VIEWS} images (got {len(paths)}).")
        order = pp.angle_order(angles)
        try:
            items = pp.preprocess_images(
                [paths[i] for i in order],
                angles=[angles[i] for i in order],
                consistent=True, number_outputs=True, progress=on_progress, **common,
            )
            for k, item in enumerate(items):
                slots[order[k]] = item
        except (OSError, ValueError) as exc:     # OSError covers missing and unreadable files
            errors.append(("views", str(exc)))
    else:
        for i, p in enumerate(paths):
            name = Path(p).name
            if on_progress:
                on_progress(i, len(paths), name)
            try:
                got = pp.preprocess_images(
                    [p], consistent=False, align="center", number_outputs=False, **common
                )
                items += got
                slots[i] = got[0]
            except (OSError, ValueError) as exc:
                errors.append((name, str(exc)))
    if on_progress:
        on_progress(len(paths), len(paths), "done")

    return {"run_dir": run_dir, "items": items, "slots": slots, "errors": errors}


def open_folder(folder: str | Path) -> None:
    """Open a folder in the system file explorer."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", str(folder)], check=False)
    else:
        subprocess.run(["xdg-open", str(folder)], check=False)


# --------------------------------------------------------------------------- #
# Progress and time estimates (no Gradio)
# --------------------------------------------------------------------------- #


def fmt_seconds(sec: float) -> str:
    """4.2 -> '4.2s', 38 -> '38s', 125 -> '2m 05s'."""
    sec = max(0.0, float(sec))
    if sec < 9.95:
        return f"{sec:.1f}s"
    whole = round(sec)           # round first, so 59.6 becomes "1m 00s" rather than "60s"
    if whole < 60:
        return f"{whole}s"
    minutes, rest = divmod(whole, 60)
    return f"{minutes}m {rest:02d}s"


def plan_stages(cut_flags_in_order: Sequence[bool], model_cold: bool) -> tuple[list[str], list[str]]:
    """The steps of a run, in order: (kinds, labels).

    kinds are "load" (only if a model has to be loaded), "cut" or "skip" for each image
    (skip = already transparent, so no background removal), and a final "finish".
    """
    kinds: list[str] = []
    labels: list[str] = []
    n = len(cut_flags_in_order)
    if model_cold and any(cut_flags_in_order):
        kinds.append("load")
        labels.append("Loading model")
    for i, cut in enumerate(cut_flags_in_order):
        kinds.append("cut" if cut else "skip")
        labels.append(f"Cutting out {i + 1}/{n}" if cut else f"Preparing {i + 1}/{n}")
    kinds.append("finish")
    labels.append("Saving")
    return kinds, labels


class RunTracker:
    """Elapsed time, estimated total and progress fraction for one Process run.

    The estimate starts from learned timings (or defaults on the very first run) and is
    corrected as steps finish: each remaining step of a kind is assumed to take as long as
    the average of the steps of that kind already completed in this run. The bar shows
    elapsed / (elapsed + estimated remaining), so it moves smoothly and never reaches 100%
    until the run is really done. Safe to call from two threads (worker and UI poller).
    """

    def __init__(self, kinds: Sequence[str], estimates: dict, labels: Sequence[str] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.kinds = list(kinds)
        self.labels = list(labels) if labels is not None else list(kinds)
        self.estimates = dict(estimates)
        self.clock = clock
        self._lock = threading.Lock()
        self._durations: list[float | None] = [None] * len(self.kinds)
        self._stage = -1
        self._t0: float | None = None
        self._stage_t0: float | None = None
        self._t_end: float | None = None
        self._last_fraction = 0.0
        self._offset = 1 if self.kinds and self.kinds[0] == "load" else 0
        self.initial_total = sum(self._expected(k) for k in self.kinds)

    # -- estimates ---------------------------------------------------------- #

    def measured(self, kind: str) -> float | None:
        """Average duration of the finished steps of this kind in this run, if any."""
        done = [d for d, k in zip(self._durations, self.kinds) if k == kind and d is not None]
        return sum(done) / len(done) if done else None

    def _expected(self, kind: str) -> float:
        m = self.measured(kind) if kind != "finish" else None
        if m is not None:
            return m
        return float(self.estimates.get(kind, DEFAULT_SECONDS.get(kind, 1.0)))

    # -- driving it --------------------------------------------------------- #

    def start(self) -> None:
        with self._lock:
            self._t0 = self._stage_t0 = self.clock()
            self._stage = 0

    def enter(self, index: int) -> None:
        """Move to a later step, closing the current one."""
        with self._lock:
            if self._t0 is None or self._t_end is not None:
                return
            index = min(index, len(self.kinds) - 1)
            if index <= self._stage:
                return
            now = self.clock()
            self._durations[self._stage] = now - self._stage_t0
            self._stage, self._stage_t0 = index, now

    def finish(self) -> None:
        with self._lock:
            if self._t0 is None or self._t_end is not None:
                return
            now = self.clock()
            if self._durations[self._stage] is None:
                self._durations[self._stage] = now - self._stage_t0
            self._t_end = now

    def on_progress(self, done: int, total: int, name: str) -> None:
        """Adapter for process_files(on_progress=...)."""
        if name == "done":
            self.finish()
        elif name == "finishing":
            self.enter(len(self.kinds) - 1)
        elif done >= 0:
            self.enter(self._offset + done)

    # -- reading it --------------------------------------------------------- #

    def snapshot(self) -> dict:
        with self._lock:
            if self._t0 is None:
                return {"fraction": 0.0, "elapsed": 0.0, "est_total": self.initial_total,
                        "est_initial": self.initial_total, "label": "Starting", "done": False}
            finished = self._t_end is not None
            now = self._t_end if finished else self.clock()
            elapsed = now - self._t0
            if finished:
                self._last_fraction = 1.0
                return {"fraction": 1.0, "elapsed": elapsed, "est_total": elapsed,
                        "est_initial": self.initial_total, "label": "Done", "done": True}
            cur = self._stage
            cur_expected = self._expected(self.kinds[cur])
            cur_elapsed = now - self._stage_t0
            remaining = max(cur_expected - cur_elapsed, 0.2 * cur_expected)
            remaining += sum(self._expected(k) for k in self.kinds[cur + 1:])
            est_total = elapsed + remaining
            fraction = min(elapsed / est_total, 0.99) if est_total > 0 else 0.0
            # The estimate can grow when a step runs long; the bar must never move backwards.
            fraction = self._last_fraction = max(fraction, self._last_fraction)
            return {"fraction": fraction, "elapsed": elapsed, "est_total": est_total,
                    "est_initial": self.initial_total, "label": self.labels[cur], "done": False}


def progress_html(snap: dict) -> str:
    """The small gauge shown while and after a run."""
    pct = round(snap["fraction"] * 100)
    if snap["done"]:
        text = f"Done in {fmt_seconds(snap['elapsed'])} · estimated {fmt_seconds(snap['est_initial'])}"
    else:
        text = f"{html_lib.escape(snap['label'])} · {fmt_seconds(snap['elapsed'])} of ~{fmt_seconds(snap['est_total'])}"
    cls = "exp-wrap exp-done" if snap["done"] else "exp-wrap"
    return (
        f'<div class="{cls}"><div class="exp-bar"><div class="exp-fill" style="width:{pct}%"></div>'
        f'<span class="exp-pct">{pct}%</span></div><div class="exp-text">{text}</div></div>'
    )


def load_timing(path: str | Path | None = None) -> dict:
    """Learned timings from earlier runs ({} if none or unreadable)."""
    try:
        data = json.loads(Path(path or TIMING_FILE).read_text(encoding="utf-8"))
        return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (OSError, ValueError, AttributeError):
        return {}


def estimates_for(history: dict, model: str, n_images: int) -> dict:
    """Seconds per step kind, from history where available. "finish" is the whole step."""
    return {
        "load": history.get(f"load:{model}", DEFAULT_SECONDS["load"]),
        "cut": history.get(f"cut:{model}", DEFAULT_SECONDS["cut"]),
        "skip": history.get("skip", DEFAULT_SECONDS["skip"]),
        "finish": history.get("finish", DEFAULT_SECONDS["finish"]) * n_images,
    }


def update_timing(history: dict, model: str, tracker: RunTracker, n_images: int) -> dict:
    """Blend what this run measured into the history (half old, half new)."""
    new = dict(history)

    def blend(key: str, observed: float | None) -> None:
        if observed is None:
            return
        new[key] = (new[key] + observed) / 2 if key in new else observed

    blend(f"load:{model}", tracker.measured("load"))
    blend(f"cut:{model}", tracker.measured("cut"))
    blend("skip", tracker.measured("skip"))
    finish = tracker._durations[-1] if tracker.kinds and tracker.kinds[-1] == "finish" else None
    blend("finish", finish / max(n_images, 1) if finish is not None else None)
    return new


def save_timing(data: dict, path: str | Path | None = None) -> None:
    """Best effort: a failure to save timings must never break a run."""
    try:
        target = Path(path or TIMING_FILE)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #


def build_ui():
    """Returns (demo, launch_kwargs). launch_kwargs carries css/js on Gradio versions that want them there."""
    import gradio as gr

    ctor_style, launch_style = ui_theme.style_args(gr.Blocks)

    def skip():
        """An update that leaves a component unchanged."""
        return gr.skip() if hasattr(gr, "skip") else gr.update()

    with gr.Blocks(title=APP_NAME, **ctor_style) as demo:
        paths_state = gr.State([])        # loaded image paths, in the order shown
        last_run = gr.State(None)         # folder of the most recent Process run
        collapsed_state = gr.State(False)  # is the Preprocess step minimized?

        gr.Markdown(f"### {APP_NAME}", elem_id="app-title")

        # ---- Step 1: Preprocess, in its own bordered frame ------------------------------
        # Later steps get their own frames below this one. Minimizing shrinks this step to
        # a strip of thumbnails, which is also how it will look once the next step starts.
        with gr.Column(elem_id="step-preprocess"):
            with gr.Row(elem_id="step-header"):
                gr.Markdown("#### 1 · Preprocess", elem_id="step-title")
                collapse_btn = gr.Button("Minimize", size="sm", scale=0, min_width=110, elem_id="collapse-btn")
            mini = gr.HTML("", visible=False, elem_id="mini-preview")

            with gr.Column(elem_id="step-body") as body:
                drop = gr.File(label="Drop images or click to browse", file_count="multiple",
                               file_types=["image"], elem_id="drop-zone")

                with gr.Row(visible=False, elem_id="toolbar-row") as toolbar:
                    add_btn = gr.UploadButton("+ Add images", file_count="multiple", file_types=["image"],
                                              size="sm", elem_id="add-btn")
                    clear_btn = gr.Button("Clear", size="sm", elem_id="clear-btn")
                    model_dd = gr.Dropdown(MODEL_CHOICES, value="isnet-general-use", label="Model", elem_id="model-dd")
                    res_dd = gr.Dropdown(SIZE_CHOICES, value=512, label="Resolution", elem_id="res-dd")
                    fill_sl = gr.Slider(50, 100, value=85, step=5, label="Output fill %", elem_id="fill-sl")

                cols, names, ins, angle_dds, outs, badges, remove_btns = [], [], [], [], [], [], []
                with gr.Row(visible=False, elem_id="slots-row") as slots_row:
                    for i in range(MAX_VIEWS):
                        with gr.Column(visible=False, scale=0, min_width=190, elem_classes=["slot-col"]) as col:
                            with gr.Row():
                                names.append(gr.Markdown("", elem_classes=["slot-name"]))
                                remove_btns.append(gr.Button("✕", size="sm", min_width=36, elem_id=f"remove-{i}"))
                            ins.append(gr.Image(show_label=False, interactive=False, height=190))
                            angle_dds.append(gr.Dropdown(ANGLE_CHOICES, value="unspecified", label="Angle",
                                                         show_label=False, elem_id=f"angle-{i}"))
                            outs.append(gr.Image(show_label=False, interactive=False, height=190,
                                                 visible=False, elem_id=f"result-{i}"))
                            badges.append(gr.Markdown("", elem_classes=["slot-badge"], elem_id=f"badge-{i}"))
                        cols.append(col)

                process_btn = gr.Button("Process", variant="primary", visible=False, elem_id="process-btn")
                progress = gr.HTML("", visible=False, elem_id="progress")
                status = gr.Markdown("")
                open_btn = gr.Button("Open folder", size="sm", visible=False, elem_id="open-btn")

    # Order of every component the load / add / remove / clear handlers update.
    per_slot = [c for group in zip(cols, names, ins, angle_dds, outs, badges) for c in group]
    all_outputs = [paths_state, drop, toolbar, slots_row, process_btn, progress, status, open_btn,
                   last_run] + per_slot

    def to_updates(layout: dict) -> list:
        """Translate layout_for() output into Gradio updates, in all_outputs order."""
        updates = [
            layout["paths"],
            gr.File(value=None, visible=layout["drop_visible"]),
            gr.Row(visible=layout["loaded"]),
            gr.Row(visible=layout["loaded"]),
            gr.Button(visible=layout["loaded"]),
            gr.HTML(value="", visible=False),
            layout["notice"],
            gr.Button(visible=False),
            None,                                   # any change makes the last run's results stale
        ]
        for s in layout["slots"]:
            updates += [
                gr.Column(visible=s["visible"]),
                s["name"],
                gr.Image(value=s["image"]),
                gr.Dropdown(value=s["angle"]),
                gr.Image(value=None, visible=False),   # results are stale after any change
                "",
            ]
        return updates

    def current(data) -> tuple[list[str], list[str]]:
        paths = list(data[paths_state] or [])
        return paths, [data[d] for d in angle_dds][: len(paths)]

    def make_add(source):
        def add(data):
            paths, angles = current(data)
            new = [path_of(f) for f in (data[source] or [])]
            paths, angles, notice = add_images(paths, angles, new)
            return to_updates(layout_for(paths, angles, notice))
        return add

    def make_remove(i):
        def remove(data):
            paths, angles = current(data)
            paths, angles = remove_image(paths, angles, i)
            return to_updates(layout_for(paths, angles))
        return remove

    def clear():
        return to_updates(layout_for([], []))

    # Outputs of the Process button: progress, status, Open folder, last run, then (result, badge) per slot.
    proc_outputs = [progress, status, open_btn, last_run] + [c for pair in zip(outs, badges) for c in pair]

    def blank_slots():
        out = []
        for _ in range(MAX_VIEWS):
            out += [gr.Image(value=None, visible=False), ""]
        return out

    def cleared_run(progress_value: str = "", status_text: str = "", show_progress: bool = False):
        return [gr.HTML(value=progress_value, visible=show_progress), status_text,
                gr.Button(visible=False), None] + blank_slots()

    def tick(tracker):
        """An update that only moves the progress bar."""
        out = [skip() for _ in proc_outputs]
        out[0] = gr.HTML(value=progress_html(tracker.snapshot()), visible=True)
        return out

    def process(data):
        paths, angles = current(data)
        if not paths:
            yield cleared_run()
            return
        model, size = data[model_dd], int(data[res_dd])
        fill = float(data[fill_sl]) / 100

        # Plan the run so the bar can show an estimate from the start.
        flags = [pp.needs_cutout(p) for p in paths]
        order = pp.angle_order(angles)
        kinds, labels = plan_stages([flags[i] for i in order], model_cold=not pp.session_loaded(model))
        history = load_timing()
        tracker = RunTracker(kinds, estimates_for(history, model, len(paths)), labels)

        box: dict = {}

        def work():
            try:
                box["result"] = process_files(
                    paths, angles=angles, views=True, size=size, fg_ratio=fill, model=model,
                    cut_flags=flags, on_progress=tracker.on_progress,
                )
            except BaseException as exc:   # reported to the user below, never lost in the thread
                box["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        tracker.start()
        worker.start()
        yield cleared_run(progress_html(tracker.snapshot()), show_progress=True)   # clears old results too

        while worker.is_alive():
            worker.join(timeout=POLL_SECONDS)
            if worker.is_alive():
                yield tick(tracker)
        tracker.finish()

        if "error" in box:
            exc = box["error"]
            msg = str(exc) if isinstance(exc, (ImportError, ValueError, OSError)) else f"{type(exc).__name__}: {exc}"
            yield cleared_run(status_text=f"⚠ {msg}")
            return

        result = box["result"]
        if result["items"]:
            save_timing(update_timing(history, model, tracker, len(paths)))

        out = [
            gr.HTML(value=progress_html(tracker.snapshot()), visible=bool(result["items"])),
            status_for(result, angles),
            gr.Button(visible=bool(result["items"])),
            str(result["run_dir"]) if result["items"] else None,
        ]
        for i in range(MAX_VIEWS):
            item = result["slots"][i] if i < len(paths) else None
            if item is not None:
                out += [gr.Image(value=item.rgb, visible=True), badge_for(item.info)]
            else:
                out += [gr.Image(value=None, visible=False), "⚠ failed" if i < len(paths) else ""]
        yield out

    def toggle_collapse(collapsed, run_dir):
        """Minimize the Preprocess step to a strip of result thumbnails, or expand it again."""
        collapsed = not collapsed
        return [
            collapsed,
            gr.Column(visible=not collapsed),
            gr.HTML(value=mini_html(run_dir) if collapsed else "", visible=collapsed),
            gr.Button(value="Expand" if collapsed else "Minimize"),
        ]

    # Events must be attached while the Blocks context is open, so re-enter it.
    angle_set = set(angle_dds)
    with demo:
        drop.upload(make_add(drop), {drop, paths_state, *angle_set}, all_outputs)
        add_btn.upload(make_add(add_btn), {add_btn, paths_state, *angle_set}, all_outputs)
        for i, btn in enumerate(remove_btns):
            btn.click(make_remove(i), {paths_state, *angle_set}, all_outputs)
        clear_btn.click(clear, None, all_outputs)
        process_btn.click(process, {paths_state, model_dd, res_dd, fill_sl, *angle_set}, proc_outputs,
                          show_progress="hidden")
        open_btn.click(lambda run: open_folder(run or pp.OUTPUT_DIR), [last_run], None)
        collapse_btn.click(toggle_collapse, [collapsed_state, last_run], [collapsed_state, body, mini, collapse_btn])

    return demo, launch_style


def main() -> int:
    try:
        demo, launch_style = build_ui()
    except ImportError:
        print("Gradio is not installed. Run: pip install gradio", file=sys.stderr)
        return 1
    # allowed_paths lets the UI read images from the project folder no matter where
    # the script was started from.
    demo.queue().launch(inbrowser=True, allowed_paths=[str(pp.PROJECT_DIR)], **launch_style)
    return 0


if __name__ == "__main__":
    sys.exit(main())
