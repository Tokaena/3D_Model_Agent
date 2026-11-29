"""
app.py - local web UI for the figurine pipeline.

Right now it covers the preprocessing step only (background removal, crop, framing).
Later steps (generation, repair, preview, download) will be added to this same page.

Run:
    pip install gradio
    python app.py
A browser tab opens at http://127.0.0.1:7860 (local only, nothing leaves your PC except
the one-time rembg model download).

Using it:
  - Drag images onto the upload box, or click it to open a file picker (multi-select works).
  - Pick "Separate characters" if each image is a different character, or "Views of ONE
    character" if they are front/side/back shots of the same one. In the second case an
    angle dropdown appears for each image, pre-filled from the filename when it says
    "front", "left", "back", "right" or "top".
  - Click "Process images". Results are saved to outputs/prep/<date-time>/ and shown on
    the right, on the gray background the 3D models will see.

The processing logic lives in plain functions (process_files and friends) so it can be
tested without Gradio. The Gradio code is confined to build_ui().
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import preprocess as pp

# Most views a single character will have. The UI shows one angle dropdown per slot.
MAX_VIEWS = 8

# (label shown, value used)
ANGLE_CHOICES = [
    ("Front", "front"),
    ("Left side (you see their left)", "left"),
    ("Back", "back"),
    ("Right side (you see their right)", "right"),
    ("Top", "top"),
    ("Not sure", "unspecified"),
]

MODEL_CHOICES = [
    ("General (default)", "isnet-general-use"),
    ("Anime / cartoon art", "isnet-anime"),
    ("High quality, slower", "birefnet-general"),
]


# --------------------------------------------------------------------------- #
# Logic (no Gradio)
# --------------------------------------------------------------------------- #


def path_of(f) -> str:
    """Path of an uploaded file, whatever shape this Gradio version hands us."""
    if isinstance(f, (str, Path)):
        return str(f)
    if isinstance(f, dict):
        return str(f.get("path") or f.get("name"))
    return str(getattr(f, "name", f))


def process_files(
    paths: Sequence[str],
    angles: Sequence[str | None] | None = None,
    views: bool = False,
    size: int = 512,
    fg_ratio: float = 0.85,
    model: str = "isnet-general-use",
    remove_bg: bool = True,
    out_root: str | Path | None = None,
    bg_remover: Callable | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Run preprocessing for the UI.

    views=True: all paths are views of one character (shared scale, feet aligned,
    ordered front/left/back/right/top). views=False: each path is its own character.

    Every call writes into its own timestamped folder under out_root, so runs never
    overwrite or mix with each other.

    Returns {"run_dir": Path, "items": [PreprocessResult, ...], "errors": [(name, message)]}.
    """
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("No images given.")
    if angles is None:
        angles = [None] * len(paths)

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
    errors: list[tuple[str, str]] = []

    if views:
        if len(paths) > MAX_VIEWS:
            raise ValueError(f"Views mode supports up to {MAX_VIEWS} images (got {len(paths)}).")
        ordered, ordered_angles = pp.sort_by_angle(paths, angles)
        if on_progress:
            on_progress(0, 1, "processing views")
        try:
            items = pp.preprocess_images(
                ordered, angles=ordered_angles, consistent=True, number_outputs=True, **common
            )
        except ValueError as exc:
            errors.append(("views", str(exc)))
        if on_progress:
            on_progress(1, 1, "done")
    else:
        for i, p in enumerate(paths):
            name = Path(p).name
            if on_progress:
                on_progress(i, len(paths), name)
            try:
                items += pp.preprocess_images(
                    [p], consistent=False, align="center", number_outputs=False, **common
                )
            except (FileNotFoundError, ValueError) as exc:
                errors.append((name, str(exc)))
        if on_progress:
            on_progress(len(paths), len(paths), "done")

    return {"run_dir": run_dir, "items": items, "errors": errors}


def summarize(result: dict) -> str:
    """Markdown status text for a process_files result."""
    items, errors = result["items"], result["errors"]
    lines = []
    if items:
        lines.append(f"**Done.** {len(items)} image(s) saved to `{result['run_dir']}`")
    for it in items:
        name = Path(it.source).name
        label = f" ({it.angle})" if it.angle else ""
        for w in it.info["warnings"]:
            lines.append(f"- **{name}**{label}: {w}")
    for name, msg in errors:
        lines.append(f"- **{name}** failed: {msg}")
    if not items and errors:
        lines.insert(0, "**Nothing was processed.**")
    return "\n".join(lines)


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
# Gradio UI
# --------------------------------------------------------------------------- #


def build_ui():
    import gradio as gr

    def refresh_slots(files, mode):
        """Show one thumbnail + angle dropdown per file when in views mode."""
        paths = [path_of(f) for f in (files or [])]
        in_views = mode == "views"
        updates = []
        for i in range(MAX_VIEWS):
            if in_views and i < len(paths):
                p = paths[i]
                guess = pp.guess_angle(p) or "unspecified"
                updates += [
                    gr.Row(visible=True),
                    gr.Image(value=p),
                    gr.Dropdown(value=guess, label=f"Angle of {Path(p).name}"),
                ]
            else:
                updates += [gr.Row(visible=False), gr.Image(value=None), gr.Dropdown(value="unspecified")]

        if in_views and len(paths) > MAX_VIEWS:
            hint = f"Views mode supports up to {MAX_VIEWS} images; you added {len(paths)}."
        elif in_views and len(paths) > 1:
            hint = ("Set the angle each photo was taken from. After processing you get a "
                    "warning if there is no front view or an angle is used twice.")
        elif in_views and len(paths) <= 1:
            hint = "Add two or more images to set their angles."
        else:
            hint = ""
        return updates + [hint]

    def run(data, progress=gr.Progress()):
        # `data` maps each input component to its value (inputs are passed as a set).
        files, mode = data[files_box], data[mode_radio]
        angles = [data[d] for d in drops]
        size, fg_ratio = data[size_slider], data[fg_slider]
        model, remove_bg = data[model_dd], data[remove_cb]
        paths = [path_of(f) for f in (files or [])]
        if not paths:
            return [], "Add some images first.", None
        views = mode == "views"

        def on_progress(done, total, name):
            progress(done / max(total, 1), desc=f"Processing {name} (the first run downloads a model, so it can take a minute)")

        try:
            result = process_files(
                paths,
                angles=angles[: len(paths)] if views else None,
                views=views,
                size=int(size),
                fg_ratio=float(fg_ratio),
                model=model,
                remove_bg=bool(remove_bg),
                on_progress=on_progress,
            )
        except ImportError as exc:
            return [], f"**Error:** {exc}", None
        except ValueError as exc:
            return [], f"**Error:** {exc}", None

        gallery = []
        for it in result["items"]:
            cap = Path(it.source).name + (f" ({it.angle})" if it.angle else "")
            gallery.append((it.rgb, cap))  # in-memory images avoid file-access limits
        return gallery, summarize(result), str(result["run_dir"])

    def on_open(last_run):
        open_folder(last_run or pp.OUTPUT_DIR)

    with gr.Blocks(title="Figurine Agent") as demo:
        gr.Markdown("# Figurine Agent\nStep 1: prepare your images (background removal and framing).")
        last_run = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                files_box = gr.File(
                    label="Drop images here, or click to browse",
                    file_count="multiple",
                    file_types=["image"],
                )
                mode_radio = gr.Radio(
                    choices=[
                        ("Separate characters (each image on its own)", "separate"),
                        ("Views of ONE character (front, side, back...)", "views"),
                    ],
                    value="separate",
                    label="What are these images?",
                )
                hint = gr.Markdown("")

                rows, thumbs, drops = [], [], []
                for i in range(MAX_VIEWS):
                    with gr.Row(visible=False) as r:
                        t = gr.Image(show_label=False, interactive=False, height=110, width=110)
                        d = gr.Dropdown(choices=ANGLE_CHOICES, value="unspecified", label="Angle")
                    rows.append(r)
                    thumbs.append(t)
                    drops.append(d)

                with gr.Accordion("Settings", open=False):
                    remove_cb = gr.Checkbox(value=True, label="Remove background (untick if images are already cut out)")
                    model_dd = gr.Dropdown(choices=MODEL_CHOICES, value="isnet-general-use", label="Background removal model")
                    size_slider = gr.Slider(256, 1024, value=512, step=64, label="Output size (pixels)")
                    fg_slider = gr.Slider(0.5, 1.0, value=0.85, step=0.05, label="How much of the frame the character fills")

                run_btn = gr.Button("Process images", variant="primary")

            with gr.Column(scale=1):
                gallery = gr.Gallery(label="Results (what the 3D model will see)", columns=3, height=480, object_fit="contain")
                status = gr.Markdown("")
                open_btn = gr.Button("Open output folder")

        slot_outputs = [c for trio in zip(rows, thumbs, drops) for c in trio]
        files_box.change(refresh_slots, [files_box, mode_radio], slot_outputs + [hint])
        mode_radio.change(refresh_slots, [files_box, mode_radio], slot_outputs + [hint])
        run_btn.click(
            run,
            {files_box, mode_radio, *drops, size_slider, fg_slider, model_dd, remove_cb},
            [gallery, status, last_run],
        )
        open_btn.click(on_open, [last_run], None)

    return demo


def main() -> int:
    try:
        demo = build_ui()
    except ImportError:
        print('Gradio is not installed. Run: pip install gradio', file=sys.stderr)
        return 1
    # allowed_paths lets the UI read images from the project folder no matter where
    # the script was started from.
    demo.queue().launch(inbrowser=True, allowed_paths=[str(pp.PROJECT_DIR)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
