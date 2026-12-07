"""
app.py - local web UI for the figurine pipeline (preprocessing step for now).

Run:
    pip install gradio
    python app.py
A browser tab opens at http://127.0.0.1:7860 (local only).

Flow:
  1. Drop images (or click to browse). They are all treated as views of ONE character.
  2. The drop box shrinks to "+ Add images" / "Clear", and a row of cards appears. Each
     card has the filename, the photo, an angle dropdown (pre-filled from the filename),
     its own Model / Resolution / Fill settings and its own Process button.
  3. "Process all" (or a card's own Process) cuts out the backgrounds and sizes the views
     to the same character height, with a progress bar showing elapsed and estimated
     time. Results appear under the matching input with a small badge. Background
     removal results are kept, so redoing one photo does not redo the others.
  4. "Next" minimizes this step to a strip of previews and opens step 2.
  5. Step 2 (generate.py): pick a model and detail level, press "Generate mesh", and a raw
     3D mesh (GLB for the viewer, STL on disk) appears in a rotatable preview.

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
import traceback
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

import generate as gen
import generate_step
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
SIZE_CHOICES = [(f"{n} px", n) for n in (256, 512, 768, 1024)]
# Look of the app: "maple" (default) or "sao". Choose with `python app.py --theme sao` or the
# MESHSMITH_THEME environment variable.
ACTIVE_THEME = ui_theme.DEFAULT_THEME

DEFAULT_MODEL = "isnet-general-use"
DEFAULT_SIZE = 512
DEFAULT_FILL = 85      # percent

# A view that had to be enlarged more than this to reach the output size will look soft.
LOW_RES_SCALE = 1.5

NAME_LIMIT = 26       # characters of a filename shown above each preview
POLL_SECONDS = 0.25   # how often the progress bar refreshes while a run is going

# Background-removal results, kept for the life of the program so that redoing one photo
# does not redo the others (see preprocess.cutout_key).
CUTOUTS: dict = {}

# Where learned timings are kept (so estimates improve from run to run).
TIMING_FILE = pp.OUTPUT_DIR.parent / "timing.json"

# Seconds, used for the very first estimate before anything has been measured.
# "load": loading a model, "cut": cutting out one image, "skip": preparing an image that
# is already transparent, "finish": framing and saving, per image.
DEFAULT_SECONDS = {"load": 4.0, "cut": 3.0, "skip": 0.4, "finish": 0.15}

# Same idea for step 2 (mesh generation). Rough guesses until the first real run is measured.
GEN_DEFAULT_SECONDS = {"load": 60.0, "gen": 60.0, "finish": 3.0}
QUALITY_CHOICES = [("Draft (fast)", "draft"), ("Standard", "standard"), ("High (slow)", "high")]
BACKEND_CHOICES = [(spec["label"], key) for key, spec in gen.BACKENDS.items()]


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


def default_settings() -> dict:
    """Settings a newly loaded photo starts with. `fill` is a percent."""
    return {"model": DEFAULT_MODEL, "size": DEFAULT_SIZE, "fill": DEFAULT_FILL}


def remove_setting(settings: Sequence[dict], index: int) -> list[dict]:
    """Drop one photo's settings by position (matches remove_image)."""
    settings = list(settings)
    if 0 <= index < len(settings):
        del settings[index]
    return settings


def layout_for(paths: Sequence[str], angles: Sequence[str], notice: str = "",
               settings: Sequence[dict] | None = None) -> dict:
    """What the page should show for the current set of loaded images (plain data)."""
    settings = list(settings or [])
    settings += [default_settings() for _ in range(len(paths) - len(settings))]
    slots = []
    for i in range(MAX_VIEWS):
        if i < len(paths):
            slots.append({
                "visible": True,
                "name": short_name(Path(paths[i]).name),
                "image": paths[i],
                "angle": angles[i],
                **settings[i],
            })
        else:
            slots.append({"visible": False, "name": "", "image": None, "angle": "unspecified",
                          **default_settings()})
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


def plan_run(paths: Sequence[str], settings: Sequence[dict], done: dict, target: int | None = None):
    """Which photos one Process click works on.

    target=None is "Process all". A number is "process only this photo": the photos that
    were already processed are framed again alongside it, with the settings they were
    processed with, so the views stay matched in size.

    Returns (include, run_settings, chosen): positions of the photos to run, their
    settings (current ones for the chosen photos, remembered ones for the rest), and the
    set of positions the user asked for.
    """
    chosen = set(range(len(paths))) if target is None else {target}
    include = [i for i in range(len(paths)) if i in chosen or paths[i] in done]
    run_settings = [dict(settings[i]) if i in chosen else dict(done[paths[i]]) for i in include]
    return include, run_settings, chosen


def merge_done(done_prev: dict, target: int | None, paths: Sequence[str], include: Sequence[int],
               run_settings: Sequence[dict], ok: Sequence[bool]) -> dict:
    """Which photos have a result after a run, and the settings each was processed with."""
    done = {} if target is None else dict(done_prev)
    for k, i in enumerate(include):
        if ok[k]:
            done[paths[i]] = dict(run_settings[k])
        else:
            done.pop(paths[i], None)
    return done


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
    settings: Sequence[dict] | None = None,
    cache: dict | None = None,
) -> dict:
    """Run preprocessing for the UI.

    views=True (the UI's only mode): all paths are views of ONE character, sized to the
    same character height and ordered front/left/back/right/top. views=False: each path
    is its own character.

    settings: one {"model", "size", "fill" (percent)} per path. If not given, `size`,
    `fg_ratio` and `model` apply to every path. cache: dict that keeps background-removal
    results between calls.

    on_progress(done, total, name) is called as the run advances: (-1, n, "Loading model")
    before each model that has to load, (i, n, name) as each image starts, (n, n,
    "finishing") when the images are done and framing starts, and (n, n, "done") at the
    very end. cut_flags says which images need background removal (computed if not given).

    Every call writes into its own timestamped folder under out_root.

    Returns {"run_dir": Path, "items": [...], "slots": [...], "errors": [(name, message)]}.
    `items` are in processing order (front, left, back, ...); `slots` is aligned with the
    input `paths` (None where an image failed) so a UI can put each result under its input.
    """
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("No images given.")
    n = len(paths)
    if angles is None:
        angles = [None] * n
    if settings is None:
        settings = [{"model": model, "size": size, "fill": fg_ratio * 100}] * n
    if len(settings) != n:
        raise ValueError("One settings entry per image is needed.")
    models = [st["model"] for st in settings]
    sizes = [int(st["size"]) for st in settings]
    ratios = [float(st["fill"]) / 100 for st in settings]

    # Load the models up front, so their start-up time is its own step rather than being
    # hidden inside the first image.
    if remove_bg and bg_remover is None:
        if cut_flags is None:
            cut_flags = [pp.needs_cutout(p) and not pp.cutout_cached(cache, p, remove_bg, m)
                         for p, m in zip(paths, models)]
        for m in dict.fromkeys(m for m, f in zip(models, cut_flags) if f):
            if not pp.session_loaded(m):
                if on_progress:
                    on_progress(-1, n, "Loading model")
                pp.get_rembg_session(m)   # raises ImportError with an install hint if rembg is missing

    out_root = Path(out_root) if out_root is not None else pp.OUTPUT_DIR
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / stamp
    # Two runs in the same second would share a folder; add a suffix instead.
    k = 1
    while run_dir.exists():
        k += 1
        run_dir = out_root / f"{stamp}-{k}"
    run_dir.mkdir(parents=True)

    common = dict(out_dir=run_dir, remove_bg=remove_bg, bg_remover=bg_remover, cutout_cache=cache)
    items: list[pp.PreprocessResult] = []
    slots: list[pp.PreprocessResult | None] = [None] * n
    errors: list[tuple[str, str]] = []

    if views:
        if n > MAX_VIEWS:
            raise ValueError(f"Up to {MAX_VIEWS} images (got {n}).")
        order = pp.angle_order(angles)
        try:
            items = pp.preprocess_images(
                [paths[i] for i in order],
                angles=[angles[i] for i in order],
                size=[sizes[i] for i in order],
                fg_ratio=[ratios[i] for i in order],
                rembg_model=[models[i] for i in order],
                consistent=True, number_outputs=True, progress=on_progress, **common,
            )
            for j, item in enumerate(items):
                slots[order[j]] = item
        except (OSError, ValueError) as exc:     # OSError covers missing and unreadable files
            errors.append(("views", str(exc)))
    else:
        for i, p in enumerate(paths):
            name = Path(p).name
            if on_progress:
                on_progress(i, n, name)
            try:
                got = pp.preprocess_images(
                    [p], consistent=False, align="center", number_outputs=False,
                    size=sizes[i], fg_ratio=ratios[i], rembg_model=models[i], **common,
                )
                items += got
                slots[i] = got[0]
            except (OSError, ValueError) as exc:
                errors.append((name, str(exc)))
    if on_progress:
        on_progress(n, n, "done")

    return {"run_dir": run_dir, "items": items, "slots": slots, "errors": errors}


def shutdown(delay: float = 1.2, exit_fn: Callable[[int], None] = os._exit) -> threading.Timer:
    """Stop the program shortly from now (long enough for the page to receive its reply)."""
    timer = threading.Timer(delay, exit_fn, args=(0,))
    timer.daemon = True
    timer.start()
    return timer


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


def plan_stages(cut_flags_in_order: Sequence[bool], model_cold: bool | int) -> tuple[list[str], list[str]]:
    """The steps of a run, in order: (kinds, labels).

    kinds are "load" (once for each model that has to be loaded; model_cold is that
    count, or True for one), "cut" or "skip" for each image (skip = already transparent
    or already cut out earlier, so no background removal), and a final "finish".
    """
    kinds: list[str] = []
    labels: list[str] = []
    n = len(cut_flags_in_order)
    loads = int(model_cold) if any(cut_flags_in_order) else 0
    for j in range(loads):
        kinds.append("load")
        labels.append("Loading model" if loads == 1 else f"Loading model {j + 1}/{loads}")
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
        self._offset = 0
        while self._offset < len(self.kinds) and self.kinds[self._offset] == "load":
            self._offset += 1
        self._loads_seen = 0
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
        elif done < 0:                       # a model is about to load
            with self._lock:
                self._loads_seen += 1
                step = self._loads_seen - 1
            if step > 0:
                self.enter(step)
        else:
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
    if ACTIVE_THEME == "maple":
        return (
            f'<div class="{cls}"><div class="exp-bar"><div class="exp-fill" style="width:{pct}%"></div>'
            f'<span class="exp-pct">{pct}%</span></div><div class="exp-text">{text}</div></div>'
        )
    # SAO: a slanted bar whose lower right half is cut away; the percentage sits in that cut-out.
    return (
        f'<div class="{cls}"><div class="exp-gauge"><div class="exp-bar"><div class="exp-fill" style="width:{pct}%"></div></div>'
        f'<div class="exp-tab"><span class="exp-pct">{pct}%</span></div></div>'
        f'<div class="exp-text">{text}</div></div>'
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


def update_timing(history: dict, model: str | None, tracker: RunTracker, n_images: int) -> dict:
    """Blend what this run measured into the history (half old, half new).

    model=None (a run that mixed models) skips the per-model timings."""
    new = dict(history)

    def blend(key: str, observed: float | None) -> None:
        if observed is None:
            return
        new[key] = (new[key] + observed) / 2 if key in new else observed

    if model is not None:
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
# Step 2: mesh generation (no Gradio)
# --------------------------------------------------------------------------- #


def plan_generation(backend: str) -> tuple[list[str], list[str]]:
    """Steps of a generation run, for the progress bar: (kinds, labels).

    A "load" step appears only when the model is not in memory yet."""
    cold = not gen.pipeline_loaded(backend)
    kinds = (["load"] if cold else []) + ["gen", "finish"]
    labels = (["Loading model"] if cold else []) + ["Generating mesh", "Saving"]
    return kinds, labels


def gen_estimates(history: dict, backend: str, quality: str) -> dict:
    """Seconds per step kind for a generation run, from earlier runs where available."""
    return {
        "load": history.get(f"gload:{backend}", GEN_DEFAULT_SECONDS["load"]),
        "gen": history.get(f"gen:{backend}:{quality}", GEN_DEFAULT_SECONDS["gen"]),
        "finish": history.get("gfinish", GEN_DEFAULT_SECONDS["finish"]),
    }


def update_gen_timing(history: dict, backend: str, quality: str, tracker: RunTracker) -> dict:
    """Blend what a generation run measured into the history (half old, half new)."""
    new = dict(history)

    def blend(key: str, observed: float | None) -> None:
        if observed is None:
            return
        new[key] = (new[key] + observed) / 2 if key in new else observed

    blend(f"gload:{backend}", tracker.measured("load"))
    blend(f"gen:{backend}:{quality}", tracker.measured("gen"))
    last = tracker._durations[-1] if tracker.kinds and tracker.kinds[-1] == "finish" else None
    blend("gfinish", last)
    return new


def backend_status(backend: str) -> str:
    """Text for the status line under the Step 2 settings: empty when the backend is ready."""
    ok, msg = gen.check_backend(backend)
    return "" if ok else f"⚠ {msg}"


def friendly_error(exc: BaseException) -> str:
    """A message a person can act on for the usual ways generation fails."""
    msg = str(exc) if isinstance(exc, (ImportError, ValueError, OSError)) else f"{type(exc).__name__}: {exc}"
    if "state_dict" in msg and "Missing key" in msg:
        return ("The model's weights do not match the installed 'transformers' library (a version "
                "mismatch, not a download problem). Try: pip install \"transformers<5\" and restart "
                "the app. The full error is in the terminal.")
    if "out of memory" in msg.lower():
        msg += " (The GPU ran out of memory. Try Draft detail, close other programs that use the GPU, then try again.)"
    if len(msg) > 600:
        msg = msg[:600] + "... (shortened; the full error is in the terminal)"
    return msg


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #


def build_ui(theme: str | None = None):
    """Returns (demo, launch_kwargs). launch_kwargs carries css/js on Gradio versions that want them there."""
    import gradio as gr

    global ACTIVE_THEME
    if theme is not None:
        ACTIVE_THEME = ui_theme.resolve_theme(theme)
    ctor_style, launch_style = ui_theme.style_args(gr.Blocks, ACTIVE_THEME)

    def skip():
        """An update that leaves a component unchanged."""
        return gr.skip() if hasattr(gr, "skip") else gr.update()

    with gr.Blocks(title=APP_NAME, **ctor_style) as demo:
        paths_state = gr.State([])         # loaded image paths, in the order shown
        last_run = gr.State(None)          # folder of the most recent Process run
        collapsed_state = gr.State(False)  # is the Preprocess step minimized?
        processed_state = gr.State({})     # {path: settings it was processed with}
        gen_dir_state = gr.State(None)     # folder of the most recent generated mesh

        gr.Markdown(f"### {APP_NAME}", elem_id="app-title")

        # ---- Step 0: make the character images from a text description (optional) ---------
        # Closed until opened. "Send to Preprocess" adds the chosen set to the photo cards below.
        with gr.Column(elem_id="step-images"):
            imgs = generate_step.build_panel(gr)

        # ---- Step 1: Preprocess, in its own bordered frame ------------------------------
        # Later steps get their own frames below this one. Minimizing shrinks this step to
        # a strip of thumbnails, which is also how it looks once the next step starts.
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

                (cols, names, ins, angle_dds, model_dds, res_dds, fill_sls,
                 proc_btns, outs, badges, remove_btns) = ([] for _ in range(11))
                with gr.Row(visible=False, elem_id="slots-row") as slots_row:
                    for i in range(MAX_VIEWS):
                        with gr.Column(visible=False, scale=0, min_width=240, elem_classes=["slot-col"]) as col:
                            if ACTIVE_THEME == "sao":
                                names.append(gr.Markdown("", elem_classes=["slot-name"]))
                            else:
                                with gr.Row(elem_classes=["name-row"]):
                                    names.append(gr.Markdown("", elem_classes=["slot-name"]))
                                    remove_btns.append(gr.Button("✕", size="sm", scale=0, min_width=30,
                                                                 elem_id=f"remove-{i}"))
                            ins.append(gr.Image(show_label=False, interactive=False, height=190))
                            angle_dds.append(gr.Dropdown(ANGLE_CHOICES, value="unspecified", label="Angle",
                                                         show_label=False, elem_id=f"angle-{i}"))
                            with gr.Column(elem_classes=["slot-settings"]):
                                with gr.Row(elem_classes=["setting-row"]):
                                    gr.Markdown("Model", elem_classes=["setting-label"])
                                    model_dds.append(gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="Model",
                                                                 show_label=False, min_width=60, elem_id=f"model-{i}"))
                                with gr.Row(elem_classes=["setting-row"]):
                                    gr.Markdown("Resolution", elem_classes=["setting-label"])
                                    res_dds.append(gr.Dropdown(SIZE_CHOICES, value=DEFAULT_SIZE, label="Resolution",
                                                               show_label=False, min_width=60, elem_id=f"res-{i}"))
                                fill_sls.append(gr.Slider(50, 100, value=DEFAULT_FILL, step=5, label="Output fill %",
                                                          elem_id=f"fill-{i}", elem_classes=["fill-slider"]))
                            if ACTIVE_THEME == "maple":
                                proc_btns.append(gr.Button("Process", size="sm", elem_id=f"proc-{i}"))
                            outs.append(gr.Image(show_label=False, interactive=False, height=190,
                                                 visible=False, elem_id=f"result-{i}"))
                            badges.append(gr.Markdown("", elem_classes=["slot-badge"], elem_id=f"badge-{i}"))
                            if ACTIVE_THEME == "sao":
                                # Round action buttons at the bottom of the card: blue O = process
                                # this photo, red X = remove it (the CSS draws the icons).
                                with gr.Row(elem_classes=["slot-actions"]):
                                    proc_btns.append(gr.Button("Process", size="sm", scale=0, min_width=44,
                                                               elem_id=f"proc-{i}"))
                                    remove_btns.append(gr.Button("✕", size="sm", scale=0, min_width=44,
                                                                 elem_id=f"remove-{i}"))
                        cols.append(col)

                process_btn = gr.Button("Process all", variant="primary", visible=False, elem_id="process-btn")
                progress = gr.HTML("", visible=False, elem_id="progress")
                status = gr.Markdown("")
                open_btn = gr.Button("Open folder", size="sm", visible=False, elem_id="open-btn")
                next_btn = gr.Button("Next  →", variant="primary", visible=False, elem_id="next-btn")

        # ---- Step 2: generate a raw 3D mesh from the processed views -----------------------
        with gr.Column(visible=False, elem_id="step-generate") as step2:
            gr.Markdown("#### 2 · Generate 3D model", elem_id="step2-title")
            gen_inputs = gr.HTML("", elem_id="gen-inputs")
            with gr.Row(elem_id="gen-settings"):
                gen_backend = gr.Dropdown(BACKEND_CHOICES, value=gen.DEFAULT_BACKEND, label="Model",
                                          scale=3, elem_id="gen-backend")
                gen_quality = gr.Dropdown(QUALITY_CHOICES, value=gen.DEFAULT_QUALITY, label="Detail",
                                          scale=2, elem_id="gen-quality")
                gen_seed = gr.Number(value=gen.DEFAULT_SEED, precision=0, label="Seed",
                                     scale=1, min_width=90, elem_id="gen-seed")
            gen_status = gr.Markdown("", elem_id="gen-status")
            gen_btn = gr.Button("Generate mesh", variant="primary", elem_id="gen-btn")
            gen_progress = gr.HTML("", visible=False, elem_id="gen-progress")
            gen_preview_img = gr.Image(label="Raw mesh, four sides (turning around the vertical axis)",
                                       visible=False, interactive=False, elem_id="gen-preview-img")
            gen_preview = gr.Model3D(label="3D viewer (drag to rotate; if it is blank, use the images above)",
                                     visible=False, height=420, elem_id="gen-preview")
            gen_info = gr.Markdown("", elem_id="gen-info")
            gen_open = gr.Button("Open folder", size="sm", visible=False, elem_id="gen-open")

        # Fixed to the top-right corner by the CSS; the script moves Gradio's own footer links in here.
        with gr.Row(elem_id="footer-row"):
            quit_btn = gr.Button("Quit", size="sm", scale=0, min_width=90, elem_id="quit-btn")
            quit_note = gr.Markdown("", elem_id="quit-note")

    settings_sets = [set(model_dds), set(res_dds), set(fill_sls)]
    angle_set = set(angle_dds)
    setting_inputs = [*angle_set, *settings_sets[0], *settings_sets[1], *settings_sets[2]]

    # Order of every component the load / add / remove / clear handlers update.
    per_slot = [c for group in zip(cols, names, ins, angle_dds, model_dds, res_dds, fill_sls, outs, badges)
                for c in group]
    all_outputs = [paths_state, drop, toolbar, slots_row, process_btn, progress, status, open_btn,
                   next_btn, last_run, processed_state] + per_slot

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
            gr.Button(visible=False),
            None,                                   # any change makes the last run's results stale
            {},
        ]
        for s in layout["slots"]:
            updates += [
                gr.Column(visible=s["visible"]),
                s["name"],
                gr.Image(value=s["image"]),
                gr.Dropdown(value=s["angle"]),
                gr.Dropdown(value=s["model"]),
                gr.Dropdown(value=s["size"]),
                gr.Slider(value=s["fill"]),
                gr.Image(value=None, visible=False),   # results are stale after any change
                "",
            ]
        return updates

    def current(data) -> tuple[list[str], list[str], list[dict]]:
        paths = list(data[paths_state] or [])
        n = len(paths)
        angles = [data[d] for d in angle_dds][:n]
        settings = [{"model": data[m], "size": int(data[r]), "fill": float(data[f])}
                    for m, r, f in zip(model_dds, res_dds, fill_sls)][:n]
        return paths, angles, settings

    def make_add(source):
        def add(data):
            paths, angles, settings = current(data)
            before = len(paths)
            new = [path_of(f) for f in (data[source] or [])]
            paths, angles, notice = add_images(paths, angles, new)
            settings += [default_settings() for _ in range(len(paths) - before)]
            return to_updates(layout_for(paths, angles, notice, settings))
        return add

    def make_remove(i):
        def remove(data):
            paths, angles, settings = current(data)
            paths, angles = remove_image(paths, angles, i)
            return to_updates(layout_for(paths, angles, "", remove_setting(settings, i)))
        return remove

    def clear():
        return to_updates(layout_for([], []))

    def send_generated(data):
        """Add the chosen generated set (source as Front, then its views) to the photo cards."""
        paths, angles, settings = current(data)
        before = len(paths)
        try:
            run = generate_step.open_run(data[imgs.name])
            cid = data[imgs.choice]
            new = generate_step.files_to_send(run, cid)
        except (ValueError, OSError, ImportError) as exc:
            return to_updates(layout_for(paths, angles, f"⚠ {exc}", settings))
        paths, angles, notice = add_images(paths, angles, new)
        settings += [default_settings() for _ in range(len(paths) - before)]
        if not notice:
            added = len(paths) - before
            notice = (f"Added {added} images from set #{cid}. The source is labeled Front. Step 2 also needs "
                      "a Left and/or Back view, and ignores unlabeled ones: set the Angle of a side view "
                      "(az090 or az270, check it against the picture) and a back-ish view (az150 or az210), then Process."
                      if added else f"Set #{cid} is already loaded.")
        return to_updates(layout_for(paths, angles, notice, settings))

    # Outputs of the Process buttons: progress, status, Open folder, Next, last run,
    # processed, then (result, badge) per slot.
    proc_outputs = [progress, status, open_btn, next_btn, last_run, processed_state] + \
        [c for pair in zip(outs, badges) for c in pair]

    def blank_slots():
        out = []
        for _ in range(MAX_VIEWS):
            out += [gr.Image(value=None, visible=False), ""]
        return out

    def cleared_run(progress_value: str = "", status_text: str = "", show_progress: bool = False):
        return [gr.HTML(value=progress_value, visible=show_progress), status_text,
                gr.Button(visible=False), gr.Button(visible=False), None, {}] + blank_slots()

    def tick(tracker=None, html_value: str | None = None, status_text=None):
        """An update that only moves the progress bar (and optionally the status line)."""
        out = [skip() for _ in proc_outputs]
        value = html_value if html_value is not None else progress_html(tracker.snapshot())
        out[0] = gr.HTML(value=value, visible=bool(value))
        if status_text is not None:
            out[1] = status_text
        return out

    def make_process(target):
        """Handler for "Process all" (target None) or one card's own Process button."""
        def process(data):
            paths, angles, settings = current(data)
            done_prev = dict(data[processed_state] or {})
            if not paths or (target is not None and target >= len(paths)):
                yield cleared_run()
                return
            include, run_settings, _ = plan_run(paths, settings, done_prev, target)
            inc_paths = [paths[i] for i in include]
            inc_angles = [angles[i] for i in include]
            models = [st["model"] for st in run_settings]

            # Plan the run so the bar can show an estimate from the start.
            flags = [pp.needs_cutout(p) and not pp.cutout_cached(CUTOUTS, p, True, m)
                     for p, m in zip(inc_paths, models)]
            order = pp.angle_order(inc_angles)
            cold = len({m for m, f in zip(models, flags) if f and not pp.session_loaded(m)})
            kinds, labels = plan_stages([flags[i] for i in order], model_cold=cold)
            cut_models = {m for m, f in zip(models, flags) if f}
            timing_model = next(iter(cut_models)) if len(cut_models) == 1 else (None if cut_models else models[0])
            history = load_timing()
            tracker = RunTracker(kinds, estimates_for(history, timing_model or models[0], len(include)), labels)

            box: dict = {}

            def work():
                try:
                    box["result"] = process_files(
                        inc_paths, angles=inc_angles, views=True, settings=run_settings,
                        cut_flags=flags, on_progress=tracker.on_progress, cache=CUTOUTS,
                    )
                except BaseException as exc:   # reported to the user below, never lost in the thread
                    box["error"] = exc

            worker = threading.Thread(target=work, daemon=True)
            tracker.start()
            worker.start()
            if target is None:
                yield cleared_run(progress_html(tracker.snapshot()), show_progress=True)   # clears old results too
            else:
                yield tick(tracker)                                                        # other results stay

            while worker.is_alive():
                worker.join(timeout=POLL_SECONDS)
                if worker.is_alive():
                    yield tick(tracker)
            tracker.finish()

            if "error" in box:
                exc = box["error"]
                msg = str(exc) if isinstance(exc, (ImportError, ValueError, OSError)) else f"{type(exc).__name__}: {exc}"
                if target is None:
                    yield cleared_run(status_text=f"⚠ {msg}")
                else:
                    yield tick(html_value="", status_text=f"⚠ {msg}")
                return

            result = box["result"]
            ok = [result["slots"][k] is not None for k in range(len(include))]
            done = merge_done(done_prev, target, paths, include, run_settings, ok)
            if result["items"]:
                save_timing(update_timing(history, timing_model, tracker, len(include)))

            out = [
                gr.HTML(value=progress_html(tracker.snapshot()), visible=bool(result["items"])),
                status_for(result, inc_angles),
                gr.Button(visible=bool(done)),
                gr.Button(visible=bool(done)),
                str(result["run_dir"]) if result["items"] else (None if target is None else skip()),
                done,
            ]
            for i in range(MAX_VIEWS):
                if i in include:
                    item = result["slots"][include.index(i)]
                    if item is not None:
                        out += [gr.Image(value=item.rgb, visible=True), badge_for(item.info)]
                    else:
                        out += [gr.Image(value=None, visible=False), "⚠ failed"]
                else:
                    out += [gr.Image(value=None, visible=False), ""]
            yield out
        return process

    def toggle_collapse(collapsed, run_dir):
        """Minimize the Preprocess step to a strip of result thumbnails, or expand it again."""
        collapsed = not collapsed
        return [
            collapsed,
            gr.Column(visible=not collapsed),
            gr.HTML(value=mini_html(run_dir) if collapsed else "", visible=collapsed),
            gr.Button(value="Expand" if collapsed else "Minimize"),
        ]

    def go_next(run_dir, backend):
        """Minimize Preprocess and open the next step, showing the views it will use."""
        return [
            True,
            gr.Column(visible=False),
            gr.HTML(value=mini_html(run_dir), visible=True),
            gr.Button(value="Expand"),
            gr.Column(visible=True),
            gr.HTML(value=mini_html(run_dir)),
            backend_status(backend),
        ]

    # Outputs of the Generate button, in this order (see gen_update).
    gen_outputs = [gen_progress, gen_status, gen_preview_img, gen_preview, gen_info, gen_open, gen_dir_state]

    def gen_update(progress=None, status=None, preview_img=None, preview=None, info=None,
                   open_btn_=None, mesh_dir=None) -> list:
        """One update per Step 2 output; anything left as None stays unchanged."""
        return [skip() if v is None else v
                for v in (progress, status, preview_img, preview, info, open_btn_, mesh_dir)]

    def generate_handler(run_dir, backend, quality, seed):
        if not run_dir or not Path(run_dir).is_dir():
            yield gen_update(status="⚠ Process your photos in step 1 first.")
            return
        ok, msg = gen.check_backend(backend)
        if not ok:
            yield gen_update(status=f"⚠ {msg}")
            return
        try:
            _, notes = gen.pick_inputs(backend, gen.find_views(run_dir))
        except ValueError as exc:
            yield gen_update(status=f"⚠ {exc}")
            return

        kinds, labels = plan_generation(backend)
        history = load_timing()
        tracker = RunTracker(kinds, gen_estimates(history, backend, quality), labels)
        box: dict = {}

        def work():
            try:
                box["result"] = gen.generate_mesh(run_dir, backend, quality, int(seed or 0),
                                                  on_progress=tracker.on_progress)
            except BaseException as exc:   # reported below, never lost in the thread
                box["error"] = exc
                traceback.print_exc()      # the panel shows a short version; the terminal gets it all

        worker = threading.Thread(target=work, daemon=True)
        tracker.start()
        worker.start()
        status_line = ("Note: " + " ".join(notes)) if notes else ""
        yield gen_update(progress=gr.HTML(value=progress_html(tracker.snapshot()), visible=True),
                         status=status_line, preview_img=gr.Image(value=None, visible=False),
                         preview=gr.Model3D(value=None, visible=False),
                         info="", open_btn_=gr.Button(visible=False))
        while worker.is_alive():
            worker.join(timeout=POLL_SECONDS)
            if worker.is_alive():
                yield gen_update(progress=gr.HTML(value=progress_html(tracker.snapshot()), visible=True))
        tracker.finish()

        if "error" in box:
            yield gen_update(progress=gr.HTML(value="", visible=False),
                             status=f"⚠ {friendly_error(box['error'])}")
            return
        result = box["result"]
        save_timing(update_gen_timing(history, backend, quality, tracker))
        yield gen_update(
            progress=gr.HTML(value=progress_html(tracker.snapshot()), visible=True),
            status=status_line,
            preview_img=(gr.Image(value=str(result["preview"]), visible=True) if result.get("preview")
                         else gr.Image(value=None, visible=False)),
            preview=gr.Model3D(value=str(result["stl"]), visible=True),
            info=f"{gen.describe(result['stats'])} · saved in `{result['mesh_dir']}`",
            open_btn_=gr.Button(visible=True),
            mesh_dir=str(result["mesh_dir"]),
        )

    def quit_app():
        shutdown()
        return "**Meshsmith has stopped.** You can close this tab."

    # Events must be attached while the Blocks context is open, so re-enter it.
    # Only one run at a time: two runs at once would fight over the same models.
    queue_args = {"show_progress": "hidden", "concurrency_limit": 1, "concurrency_id": "process"}
    proc_inputs = {paths_state, processed_state, *setting_inputs}
    with demo:
        drop.upload(make_add(drop), {drop, paths_state, *setting_inputs}, all_outputs)
        add_btn.upload(make_add(add_btn), {add_btn, paths_state, *setting_inputs}, all_outputs)
        for i, btn in enumerate(remove_btns):
            btn.click(make_remove(i), {paths_state, *setting_inputs}, all_outputs)
        clear_btn.click(clear, None, all_outputs)
        imgs.send_btn.click(send_generated, {imgs.name, imgs.choice, paths_state, *setting_inputs}, all_outputs)
        process_btn.click(make_process(None), proc_inputs, proc_outputs, **queue_args)
        for i, btn in enumerate(proc_btns):
            btn.click(make_process(i), proc_inputs, proc_outputs, **queue_args)
        open_btn.click(lambda run: open_folder(run or pp.OUTPUT_DIR), [last_run], None)
        collapse_btn.click(toggle_collapse, [collapsed_state, last_run], [collapsed_state, body, mini, collapse_btn])
        next_btn.click(go_next, [last_run, gen_backend],
                       [collapsed_state, body, mini, collapse_btn, step2, gen_inputs, gen_status])
        gen_backend.change(backend_status, [gen_backend], [gen_status])
        gen_btn.click(generate_handler, [last_run, gen_backend, gen_quality, gen_seed], gen_outputs, **queue_args)
        gen_open.click(lambda d: open_folder(d or gen.MESH_DIR), [gen_dir_state], None)
        # The script closes the tab shortly afterwards. Browsers only allow that for tabs a script
        # opened, so it may be refused; the message then stays on the page.
        quit_btn.click(quit_app, None, [quit_note], js="() => { setTimeout(() => window.close(), 900); }")

    return demo, launch_style


def pick_theme(argv: Sequence[str]) -> str:
    """Theme from `--theme NAME` (or `--theme=NAME`), else MESHSMITH_THEME, else the default."""
    name = os.environ.get("MESHSMITH_THEME")
    args = list(argv)
    for i, arg in enumerate(args):
        if arg == "--theme" and i + 1 < len(args):
            name = args[i + 1]
        elif arg.startswith("--theme="):
            name = arg.split("=", 1)[1]
    return ui_theme.resolve_theme(name)


def main(argv: Sequence[str] | None = None) -> int:
    theme = pick_theme(sys.argv[1:] if argv is None else argv)
    print(f"Starting {APP_NAME}... (the first start can take a little while while libraries load)", flush=True)
    try:
        demo, launch_style = build_ui(theme)
    except ImportError:
        print("Gradio is not installed. Run: pip install gradio", file=sys.stderr)
        return 1
    print("Ready. Your browser should open on its own; if not, open the address shown below.", flush=True)
    print("To stop the app: click Quit in the page, or press Ctrl+C in this window.", flush=True)
    # allowed_paths lets the UI read images from the project folder no matter where
    # the script was started from.
    demo.queue().launch(inbrowser=True, allowed_paths=[str(pp.PROJECT_DIR)], **launch_style)
    return 0


if __name__ == "__main__":
    sys.exit(main())
