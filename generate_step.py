"""
generate_step.py - the optional "0 · Generate images" step of Meshsmith.

Describe a character, make several candidate images, click your favourites, turn each
into a set of views, see how consistent each set is, and send the best one on to
Step 1 (Preprocess). The heavy work lives in the figurine_views package; this file is
the glue plus the Gradio panel.

Same layout rule as app.py: logic in plain functions (testable without Gradio), Gradio
only inside build_panel().

IMPORTANT: do not add `from __future__ import annotations` to this file. Gradio decides
whether to pass the click event to a handler by looking at the real `gr.SelectData` type
hint, and string hints (which that import creates) are not resolved, so click-to-pick
would silently stop working.

The model packages (diffusers, transformers) are only imported when a button needs them,
so Meshsmith still starts without them.
"""

import functools
import inspect
import re
import shutil
import types
from pathlib import Path

import preprocess as pp

# Every run (candidates, views, scores) lives here; ignored by git together with the rest of outputs/.
RUNS_DIR = pp.OUTPUT_DIR.parent / "generate"

INSTALL_HINT = (
    "Image generation needs extra packages. In the project's venv run: "
    "pip install -r figurine_views/requirements.txt (this does not touch your ROCm PyTorch)."
)
POSE_CHOICES = [("A-pose", "a"), ("T-pose", "t"), ("No pose guide", "none")]
TABLE_HEADERS = ["Set", "Score", "Weakest neighbour", "Colour match", "Flags"]


# --------------------------------------------------------------------------- #
# Plain functions (no Gradio)
# --------------------------------------------------------------------------- #


def open_run(name, prompt="", create=False):
    """Open the named run. With create=True a missing run is made (it needs a prompt)."""
    from figurine_views.run import Run

    name = (name or "").strip()
    if not name:
        raise ValueError("Give the run a name first.")
    prompt = (prompt or "").strip()
    if Run.exists(RUNS_DIR, name):
        run = Run.open(RUNS_DIR, name)
        if prompt:
            run.data["prompt"] = prompt
            run.save()
        return run
    if not create:
        raise ValueError(f"There is no run called '{name}' yet.")
    if not prompt:
        raise ValueError("Describe the character first: the description box is empty.")
    return Run.create(RUNS_DIR, name, prompt)


def candidate_items(run):
    """Gallery items (path, caption) for every candidate, in id order."""
    picks = set(run.picks)
    return [
        (str(run.candidate_path(c)), f"#{c}  ✓ picked" if c in picks else f"#{c}")
        for c in run.candidate_ids()
    ]


def picks_text(run):
    return ", ".join(str(i) for i in run.picks)


def parse_ids(text):
    """'2, 5 and 9' -> [2, 5, 9]."""
    return [int(x) for x in re.findall(r"\d+", text or "")]


def set_picks_from_text(run, text):
    run.set_picks(parse_ids(text))   # raises ValueError for ids that do not exist
    run.save()


def toggle_by_index(run, index):
    """Pick or unpick the candidate shown at this gallery position."""
    ids = run.candidate_ids()
    if isinstance(index, int) and 0 <= index < len(ids):
        run.toggle_pick(ids[index])
        run.save()


def ranked_ids(run):
    """View-set ids, best score first; sets that were not scored yet go last."""
    def key(cid):
        scores = run.view_set(cid).get("scores")
        return (0, -scores["score"]) if scores else (1, cid)
    return sorted(run.view_set_ids(), key=key)


def ranking_rows(run):
    rows = []
    for cid in ranked_ids(run):
        s = run.view_set(cid).get("scores")
        if s:
            rows.append([cid, round(s["score"], 3), round(s["adjacent_sim_min"], 3),
                         round(s["palette_sim_mean"], 3), "; ".join(s["flags"])])
        else:
            rows.append([cid, None, None, None, "not scored yet"])
    return rows


def sheet_items(run):
    items = []
    for cid in ranked_ids(run):
        vs = run.view_set(cid)
        s = vs.get("scores")
        caption = f"#{cid}" + (f"  score {s['score']:.3f}" if s else "")
        items.append((str(run.root / vs["sheet"]), caption))
    return items


def choice_list(run):
    """Dropdown choices (label, candidate id), best first."""
    out = []
    for cid in ranked_ids(run):
        s = run.view_set(cid).get("scores")
        out.append((f"#{cid}  ·  score {s['score']:.3f}" if s else f"#{cid}  ·  not scored", cid))
    return out


def review_message(run):
    ranked = ranked_ids(run)
    if not ranked:
        return ""
    best = ranked[0]
    s = run.view_set(best).get("scores")
    if not s:
        return "Views are ready. Score them to rank the sets."
    msg = f"Best by score: set #{best} ({s['score']:.3f}). The score only sorts the sets: look at each sheet before choosing."
    flagged = [c for c in ranked if (run.view_set(c).get("scores") or {}).get("flagged")]
    if flagged:
        msg += "  Flagged: " + ", ".join(f"#{c}" for c in flagged) + "."
    return msg


def files_to_send(run, cid):
    """Copy a set's source image and views into a send folder; return the paths in order.

    The source is named *_front.png so the Preprocess step labels it Front (the prompt asks
    for a front-facing character). The generated views are left unlabeled on purpose: their
    angles are relative to the source image and do not map exactly onto left/back/right.
    Set their Angle dropdowns by hand if you know which is which.
    """
    if cid is None:
        raise ValueError("Make views first, then choose a set to send.")
    cid = int(cid)
    vs = run.view_set(cid)
    if not vs:
        raise ValueError(f"Set #{cid} has no views yet.")
    dest = run.root / "send" / f"c{cid:04d}"
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    src = dest / f"c{cid:04d}_front.png"
    shutil.copy2(run.candidate_path(cid), src)
    out.append(str(src))
    for e in vs["views"]:
        target = dest / f"c{cid:04d}_v{e['index']}_az{e['azimuth']:03d}.png"
        shutil.copy2(run.root / e["file"], target)
        out.append(str(target))
    return out


def _supported(cls, **kwargs):
    """Keep only the keyword arguments this Gradio version's component accepts."""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


# --------------------------------------------------------------------------- #
# Gradio panel
# --------------------------------------------------------------------------- #


def build_panel(gr):
    """Build the step inside the current Blocks context. Returns the components app.py needs."""

    def guarded(fn):
        """Turn the usual failures into a message box instead of a stack trace."""
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except gr.Error:
                raise
            except ImportError as exc:
                raise gr.Error(f"{INSTALL_HINT} ({exc})")
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc))
            except Exception as exc:
                raise gr.Error(f"{type(exc).__name__}: {exc}")
        return wrapper

    is_open = gr.State(False)
    with gr.Row(elem_id="step0-header"):
        gr.Markdown("#### 0 · Generate images (optional)", elem_id="step0-title")
        toggle = gr.Button("Open", size="sm", scale=0, min_width=110, elem_id="img-toggle")

    with gr.Column(visible=False, elem_id="step0-body") as body:
        gr.Markdown(
            "Describe a character, make several candidates, click your favourites, then make a set "
            "of views for each. Sets are scored for consistency; send the best one on to Step 1. "
            "The first run downloads about 10 GB of models."
        )
        with gr.Row():
            name = gr.Textbox(label="Run name", value="character", scale=3)
            load_btn = gr.Button("Load run", size="sm", scale=0, min_width=110, elem_id="img-load")
        prompt = gr.Textbox(label="Character", lines=2,
                            placeholder="armoured knight with a red cape and a short sword")
        with gr.Row():
            count = gr.Slider(1, 16, value=8, step=1, label="Candidates")
            pose = gr.Dropdown(POSE_CHOICES, value="a", label="Pose guide")
            lowvram = gr.Checkbox(label="Low VRAM mode (slower)")
        model_id = gr.Textbox(
            label="Image model (optional)",
            placeholder="blank = Stable Diffusion XL. Or another SDXL repo id, or the path to a .safetensors file",
        )
        gen_btn = gr.Button("Generate candidates", variant="primary", elem_id="img-btn")
        gallery = gr.Gallery(
            **_supported(gr.Gallery, label="Candidates: click one to pick or unpick it", columns=4,
                         height=420, allow_preview=False, object_fit="contain"),
            elem_id="img-gallery",
        )
        picks = gr.Textbox(label="Picked", placeholder="click images above, or type ids like 2, 5, 9 and press Enter")
        views_btn = gr.Button("Make views and score the picks", variant="primary", elem_id="img-views")
        table = gr.Dataframe(**_supported(gr.Dataframe, headers=TABLE_HEADERS, interactive=False, wrap=True))
        sheets = gr.Gallery(
            **_supported(gr.Gallery, label="View sets, best score first (the source image is the first tile)",
                         columns=1, height=520, object_fit="contain"),
            elem_id="img-sheets",
        )
        with gr.Row():
            choice = gr.Dropdown([], label="Set to send", scale=3)
            send_btn = gr.Button("Send to Preprocess", variant="primary", scale=1, elem_id="img-send")
        status = gr.Markdown("", elem_id="img-status")

    def cand_outputs(run, message=""):
        return [candidate_items(run), picks_text(run), message]

    def review_outputs(run, message=""):
        ranked = ranked_ids(run)
        return [ranking_rows(run), sheet_items(run),
                gr.Dropdown(choices=choice_list(run), value=ranked[0] if ranked else None),
                message or review_message(run)]

    @guarded
    def on_toggle(opened):
        opened = not opened
        return [opened, gr.Column(visible=opened), gr.Button(value="Close" if opened else "Open")]

    @guarded
    def on_generate(run_name, text, n, pose_kind, low_vram, model, progress=gr.Progress()):
        from figurine_views.generate import get_generator
        from figurine_views.pipeline import generate_candidates

        run = open_run(run_name, text, create=True)
        n = int(n)
        done = [0]

        def log(_msg):
            done[0] += 1
            progress(done[0] / n, desc=f"Made {done[0]} of {n}")

        progress(0, desc="Loading the image model (the first run downloads about 10 GB)...")
        generator = get_generator("sdxl", model_id=(model or "").strip() or None, offload=bool(low_vram))
        generate_candidates(run, generator, n, pose_kind=pose_kind, log=log)
        return cand_outputs(run, f"Made {n} new candidates. Click the ones you like, then make their views.")

    @guarded
    def on_select(run_name, evt: gr.SelectData):
        run = open_run(run_name)
        index = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else None)
        toggle_by_index(run, index)
        return cand_outputs(run)

    @guarded
    def on_picks(run_name, text):
        run = open_run(run_name)
        set_picks_from_text(run, text)
        return cand_outputs(run)

    @guarded
    def on_views(run_name, low_vram, progress=gr.Progress()):
        from figurine_views.consistency import DinoV2Embedder
        from figurine_views.multiview import get_backend
        from figurine_views.pipeline import make_views, score_run

        run = open_run(run_name)
        ids = run.picks
        if not ids:
            raise ValueError("Click some candidates first to pick them.")
        total, done = 2 * len(ids), [0]

        def log(_msg):
            done[0] += 1
            progress(min(done[0] / total, 0.99), desc=_msg)

        progress(0, desc="Loading the multi-view model (the first run downloads a few GB)...")
        make_views(run, get_backend("zero123plus", offload=bool(low_vram)), ids=ids, log=log)
        progress(0.5, desc="Scoring consistency...")
        score_run(run, DinoV2Embedder(), ids=ids, log=log)
        return review_outputs(run)

    @guarded
    def on_load(run_name):
        run = open_run(run_name)
        return cand_outputs(run)[:2] + review_outputs(run, f"Loaded '{run.name}'. {review_message(run)}".strip())

    queue = {"concurrency_limit": 1, "concurrency_id": "process"}   # same slot as app.py: one GPU job at a time
    toggle.click(on_toggle, [is_open], [is_open, body, toggle])
    gen_btn.click(on_generate, [name, prompt, count, pose, lowvram, model_id], [gallery, picks, status], **queue)
    gallery.select(on_select, [name], [gallery, picks, status])
    picks.submit(on_picks, [name, picks], [gallery, picks, status])
    views_btn.click(on_views, [name, lowvram], [table, sheets, choice, status], **queue)
    load_btn.click(on_load, [name], [gallery, picks, table, sheets, choice, status])

    return types.SimpleNamespace(name=name, choice=choice, send_btn=send_btn, status=status)
