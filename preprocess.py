"""
preprocess.py - prepare character images for image-to-3D generation.

Pipeline for each input image:
    1. load (EXIF rotation applied) and convert to RGBA
    2. remove the background (rembg), unless the image already has a real alpha channel
    3. clean the mask (drop stray specks, keep the main subject)
    4. crop to the subject, scale it, and center it on a square canvas

Input is always a list of images. A single view is a list of one. When several
views of the same character are given, they share ONE scale factor so the
character keeps the same size in every view, which matters for multi-view
generation.

Each result carries the transparent RGBA image, an RGB version composited on a
neutral gray background (what many image-to-3D models expect), and a few stats
the agent layer can use later to decide whether an input is usable.

Usage as a library:
    from preprocess import preprocess_images
    results = preprocess_images(["front.png", "side.png"], out_dir="outputs/prep")
    results[0].rgba      # PIL RGBA image, transparent background
    results[0].rgb       # PIL RGB image, gray background
    results[0].info      # dict of stats and warnings

Usage from the command line (run from anywhere; folders are relative to this file):
    python preprocess.py
        processes every image in the "inputs" folder next to this script, one at a
        time, and writes the results to "outputs/prep". Each image is treated as its
        own character.
    python preprocess.py --views
        same, but treats all images in "inputs" as views of ONE character (shared
        scale, feet aligned, files numbered in filename order).
    python preprocess.py front.png side.png --views
        process specific files instead of the inputs folder.
    Other options: --input-dir, --out, --size, --fg-ratio, --model, --no-remove-bg

Dependencies: pillow, numpy, scipy, rembg with onnxruntime:
    pip install pillow numpy scipy "rembg[cpu]"
The first run downloads the rembg model (about 170 MB) and caches it under ~/.u2net.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

# Default folders, relative to the project folder (the folder this file lives in).
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "inputs"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "prep"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Camera angles a view can be labeled with, in the order multi-view models usually
# expect them. "left" means the camera sees the character's left side, "right" the
# right side. None means the angle is unknown.
ANGLE_ORDER = ["front", "left", "back", "right", "top"]

# Words in a filename that hint at the angle (first match wins).
_ANGLE_HINTS = [
    ("front", "front"), ("back", "back"), ("rear", "back"),
    ("left", "left"), ("right", "right"), ("top", "top"), ("above", "top"),
]

# Pixels with alpha above this count as "subject" when measuring and cropping.
ALPHA_THRESHOLD = 16

# An input image counts as "already cut out" if at least this fraction of its
# pixels are clearly transparent. Guards against images that are fully opaque
# (the normal case) or that only have a few stray transparent pixels.
PRE_CUT_TRANSPARENT_FRACTION = 0.02

# Neutral gray used when compositing for models that expect a gray background.
DEFAULT_BG_COLOR = (127, 127, 127)

# Components smaller than this fraction of the largest component are treated as
# specks and removed. Kept small so detached but real parts (a floating
# accessory) survive.
SPECK_FRACTION = 0.002


@dataclass
class PreprocessResult:
    """One preprocessed view."""

    source: str                      # input path or "<image N>"
    rgba: Image.Image                # transparent background, square canvas
    rgb: Image.Image                 # gray background, square canvas
    info: dict = field(default_factory=dict)
    saved_rgba: str | None = None    # paths, if out_dir was given
    saved_rgb: str | None = None
    angle: str | None = None         # "front", "left", "back", "right", "top" or None


# --------------------------------------------------------------------------- #
# Background removal
# --------------------------------------------------------------------------- #

_rembg_sessions: dict[str, object] = {}   # one loaded session per model name


def session_loaded(model_name: str = "isnet-general-use") -> bool:
    """True if this rembg model is already loaded, so using it has no start-up delay."""
    return model_name in _rembg_sessions


def get_rembg_session(model_name: str = "isnet-general-use"):
    """Create (once per model) and return a rembg session.

    isnet-general-use handles illustrated and stylized characters better than the
    default u2net in most cases. Other options: "u2net", "birefnet-general"
    (slower, often cleaner edges), "isnet-anime" (anime/cartoon art).

    rembg runs through onnxruntime. On this machine that means CPU, which is
    fine for a handful of images; it does not need the AMD GPU.
    """
    if model_name not in _rembg_sessions:
        try:
            from rembg import new_session
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                'rembg is not installed. Run: pip install "rembg[cpu]"'
            ) from exc
        _rembg_sessions[model_name] = new_session(model_name)
    return _rembg_sessions[model_name]


def remove_background(image: Image.Image, model_name: str = "isnet-general-use") -> Image.Image:
    """Return an RGBA copy of `image` with the background made transparent."""
    session = get_rembg_session(model_name)  # raises a clear error if rembg is missing
    from rembg import remove  # imported lazily so the module loads without rembg

    out = remove(image.convert("RGB"), session=session)
    return out.convert("RGBA")


def has_real_alpha(image: Image.Image) -> bool:
    """True if the image already has a meaningful transparent background."""
    if image.mode != "RGBA":
        return False
    alpha = np.asarray(image.getchannel("A"))
    transparent = (alpha < 128).mean()
    return transparent >= PRE_CUT_TRANSPARENT_FRACTION


def needs_cutout(item) -> bool:
    """True if this image has no transparent background yet, so background removal must run.

    Used to estimate how long a run will take. If the file cannot be read, returns True
    and leaves the real error to the actual processing step.
    """
    try:
        _, img = _load(item)
    except Exception:
        return True
    return not has_real_alpha(img)


# --------------------------------------------------------------------------- #
# Mask cleanup and geometry
# --------------------------------------------------------------------------- #


def clean_mask(rgba: Image.Image) -> Image.Image:
    """Remove tiny disconnected specks from the alpha channel.

    Keeps the largest connected component and any other component that is at
    least SPECK_FRACTION of its size. If nothing is found, returns the image
    unchanged.
    """
    from scipy import ndimage

    arr = np.array(rgba)
    alpha = arr[..., 3]
    mask = alpha > ALPHA_THRESHOLD
    if not mask.any():
        return rgba

    labels, count = ndimage.label(mask)
    if count <= 1:
        return rgba

    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    largest = sizes.max()
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= largest * SPECK_FRACTION]
    keep = np.isin(labels, keep_ids)

    arr[..., 3] = np.where(keep, alpha, 0)
    return Image.fromarray(arr, "RGBA")


def subject_bbox(rgba: Image.Image) -> tuple[int, int, int, int] | None:
    """Bounding box (left, top, right, bottom) of the subject, or None if empty."""
    alpha = np.asarray(rgba.getchannel("A"))
    ys, xs = np.where(alpha > ALPHA_THRESHOLD)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def touches_border(rgba: Image.Image, margin: int = 2) -> bool:
    """True if the subject reaches the image edge, i.e. it is probably cut off."""
    alpha = np.asarray(rgba.getchannel("A")) > ALPHA_THRESHOLD
    return bool(
        alpha[:margin, :].any()
        or alpha[-margin:, :].any()
        or alpha[:, :margin].any()
        or alpha[:, -margin:].any()
    )


def frame_subject(
    cropped: Image.Image,
    scale: float,
    size: int,
    align: str = "center",
    baseline_margin: int = 0,
) -> Image.Image:
    """Scale a cropped subject by `scale` and place it on a transparent square canvas.

    align = "center": subject centered both ways.
    align = "bottom": centered horizontally, bottom edge at a fixed baseline
                      `baseline_margin` pixels above the canvas bottom. Use this for
                      multi-view figures so feet line up across views.
    """
    new_w = max(1, round(cropped.width * scale))
    new_h = max(1, round(cropped.height * scale))
    new_w, new_h = min(new_w, size), min(new_h, size)
    scaled = cropped.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    x = (size - new_w) // 2
    if align == "center":
        y = (size - new_h) // 2
    else:
        y = max(0, size - baseline_margin - new_h)
    canvas.alpha_composite(scaled, (x, y))
    return canvas


def composite_on_color(rgba: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    """Flatten RGBA onto a solid color and return RGB."""
    bg = Image.new("RGBA", rgba.size, color + (255,))
    bg.alpha_composite(rgba)
    return bg.convert("RGB")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def guess_angle(filename: str | Path) -> str | None:
    """Guess the camera angle from a filename ("hero_front.png" -> "front"), or None."""
    name = Path(filename).stem.lower()
    for word, angle in _ANGLE_HINTS:
        if word in name:
            return angle
    return None


def _normalize_angles(angles, count: int) -> list[str | None]:
    """Validate angle labels. Accepts None, "", "unspecified" for unknown."""
    if angles is None:
        return [None] * count
    angles = list(angles)
    if len(angles) != count:
        raise ValueError(f"Got {len(angles)} angle labels for {count} images.")
    out: list[str | None] = []
    for a in angles:
        a = (a or "").strip().lower()
        if a in ("", "unspecified", "unknown", "none"):
            out.append(None)
        elif a in ANGLE_ORDER:
            out.append(a)
        else:
            raise ValueError(f"Unknown angle '{a}'. Use one of: {', '.join(ANGLE_ORDER)}.")
    return out


def angle_order(angles: Sequence[str | None]) -> list[int]:
    """Indices that put views in front, left, back, right, top order.

    Unlabeled views go last. The sort is stable, so ties keep their original order.
    """
    norm = _normalize_angles(angles, len(angles))
    rank = lambda a: ANGLE_ORDER.index(a) if a in ANGLE_ORDER else len(ANGLE_ORDER)
    return sorted(range(len(norm)), key=lambda i: rank(norm[i]))


def sort_by_angle(items: Sequence, angles: Sequence[str | None]) -> tuple[list, list[str | None]]:
    """Reorder items and angles into front, left, back, right, top order."""
    norm = _normalize_angles(angles, len(items))
    order = angle_order(norm)
    return [items[i] for i in order], [norm[i] for i in order]


def angle_issues(angles: Sequence[str | None]) -> list[str]:
    """Short problems with a set of views, e.g. ["No front view", "Left used twice"].

    Empty when there is one view, when no view has an angle, or when the set looks fine.
    """
    norm = _normalize_angles(angles, len(angles))
    labeled = [a for a in norm if a]
    if len(norm) < 2 or not labeled:
        return []
    issues = []
    if "front" not in labeled:
        issues.append("No front view")
    for a in ANGLE_ORDER:
        if labeled.count(a) > 1:
            issues.append(f"{a.capitalize()} used {labeled.count(a)}x")
    missing = len(norm) - len(labeled)
    if missing:
        issues.append(f"{missing} without an angle")
    return issues


def _check_angles(angles: list[str | None], infos: list[dict]) -> None:
    """Add warnings about the angle labels of a multi-view set."""
    labeled = [a for a in angles if a]
    for a, info in zip(angles, infos):
        if a is None:
            info["warnings"].append("no angle set for this view")
        elif labeled.count(a) > 1:
            info["warnings"].append(f"more than one view is labeled '{a}'")
    if labeled and "front" not in labeled:
        for info in infos:
            info["warnings"].append("none of the views is labeled 'front'")


def find_input_images(folder: str | Path = INPUT_DIR) -> list[Path]:
    """All image files directly inside `folder`, sorted by filename (case-insensitive)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = [
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _load(item) -> tuple[str, Image.Image]:
    """Accept a path or a PIL image. Returns (label, RGBA image)."""
    if isinstance(item, Image.Image):
        img = ImageOps.exif_transpose(item)
        return "<pil image>", img.convert("RGBA")
    path = Path(item)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
        return str(path), img.convert("RGBA")


CUTOUT_CACHE_MAX = 32   # background-removal results kept for reuse


def _per_image(value, n: int, what: str) -> list:
    """One setting for every image, or a list with one entry per image."""
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{what}: expected {n} values, got {len(value)}")
        return list(value)
    return [value] * n


def cutout_key(item, remove_bg: bool, model: str):
    """Cache key for the background removal of an image file, or None for non-files.

    Changes when the file is edited or when the model changes.
    """
    if isinstance(item, Image.Image):
        return None
    try:
        path = Path(item)
        st = path.stat()
        return (str(path.resolve()), st.st_mtime_ns, st.st_size, bool(remove_bg), model)
    except OSError:
        return None


def cutout_cached(cache: dict | None, item, remove_bg: bool, model: str) -> bool:
    """True if preprocess_images would reuse a stored cutout for this image and model."""
    key = cutout_key(item, remove_bg, model)
    return cache is not None and key is not None and key in cache


def preprocess_images(
    images: Sequence,
    out_dir: str | Path | None = None,
    size: int | Sequence[int] = 512,
    fg_ratio: float | Sequence[float] = 0.85,
    bg_color: tuple[int, int, int] = DEFAULT_BG_COLOR,
    remove_bg: bool = True,
    consistent: bool = True,
    align: str | None = None,
    bg_remover: Callable[[Image.Image], Image.Image] | None = None,
    rembg_model: str | Sequence[str] = "isnet-general-use",
    number_outputs: bool = True,
    angles: Sequence[str | None] | None = None,
    match: str = "height",
    progress: Callable[[int, int, str], None] | None = None,
    cutout_cache: dict | None = None,
) -> list[PreprocessResult]:
    """Preprocess one or more images of a character.

    images:      list of file paths and/or PIL images. A single view is a list of one.
    out_dir:     if given, saves <name>_rgba.png and <name>_rgb.png there.
    size:        output canvas is size x size pixels. A list gives one size per image.
    fg_ratio:    the subject's largest dimension fills this fraction of the canvas. A list
                 gives one value per image; with several views a lower value makes that
                 view's character proportionally smaller than the one with the highest value.
    bg_color:    background color for the RGB version.
    remove_bg:   False skips background removal (use when images are already cut out
                 or you only want cropping and framing).
    consistent:  with several views, size them so the character looks the same size in
                 every view. With one image this has no effect.
    match:       how consistent sizing works. "height" (default) scales each view so the
                 character has the same height in all of them, regardless of photo
                 resolution or distance. "pixels" uses one scale in raw pixels, which only
                 works when all photos were taken the same way.
    progress:    optional function(done, total, name) called before each image is
                 processed, so a UI can show a progress bar.
    align:       "center" or "bottom". Default: "bottom" for multiple views (feet line
                 up), "center" for a single image.
    bg_remover:  optional function(RGB PIL image) -> RGBA PIL image. Replaces rembg;
                 useful for swapping in another model or for testing.
    rembg_model: rembg model name, used when bg_remover is not given. A list gives one
                 model per image.
    cutout_cache: optional dict. Background removal is the slow part, so its result for
                 each image file is kept here and reused when the same file is processed
                 again with the same model (see cutout_key / cutout_cached).
    number_outputs: prefix saved files with 01_, 02_, ... to keep view order. Turn off
                 when processing unrelated images one by one.
    angles:      optional camera angle for each image, one of "front", "left", "back",
                 "right", "top", or None/"unspecified". Goes into the saved filenames and
                 `info["angle"]`, and with several images it adds warnings for missing,
                 duplicate, or unlabeled angles. Use sort_by_angle() first to put the
                 views in front, left, back, right, top order.
    """
    if isinstance(images, (str, Path, Image.Image)):
        images = [images]
    images = list(images)
    if not images:
        raise ValueError("No images given.")
    n_img = len(images)
    sizes = _per_image(size, n_img, "size")
    ratios = [float(r) for r in _per_image(fg_ratio, n_img, "fg_ratio")]
    models = _per_image(rembg_model, n_img, "rembg_model")
    if any(not 0.1 <= r <= 1.0 for r in ratios):
        raise ValueError("fg_ratio must be between 0.1 and 1.0")
    if align is None:
        align = "bottom" if len(images) > 1 else "center"
    if align not in ("center", "bottom"):
        raise ValueError("align must be 'center' or 'bottom'")
    angle_list = _normalize_angles(angles, len(images))
    if match not in ("height", "pixels"):
        raise ValueError("match must be 'height' or 'pixels'")

    # Pass 1: load, cut out, clean, crop.
    cropped: list[Image.Image] = []
    labels: list[str] = []
    infos: list[dict] = []

    for n, item in enumerate(images):
        if progress is not None:
            progress(n, len(images), Path(item).name if isinstance(item, (str, Path)) else f"image {n + 1}")
        key = None if bg_remover is not None else cutout_key(item, remove_bg, models[n])
        if cutout_cache is not None and key is not None and key in cutout_cache:
            label, crop, cached_info = cutout_cache[key]
            cropped.append(crop)
            labels.append(label)
            infos.append({**cached_info, "warnings": list(cached_info["warnings"])})
            continue
        label, img = _load(item)
        info: dict = {"source": label, "input_size": img.size, "warnings": []}

        if has_real_alpha(img):
            info["background"] = "kept existing transparency"
        elif remove_bg:
            if bg_remover is not None:
                img = bg_remover(img.convert("RGB")).convert("RGBA")
            else:
                img = remove_background(img, models[n])
            info["background"] = "removed"
        else:
            info["background"] = "not removed (remove_bg=False)"

        img = clean_mask(img)

        if touches_border(img):
            info["warnings"].append(
                "subject touches the image edge; it may be cropped in the original photo"
            )

        box = subject_bbox(img)
        if box is None:
            raise ValueError(
                f"No subject found in {Path(label).name}. The background removal produced "
                "an empty mask. Try a clearer image or a different rembg_model."
            )
        crop = img.crop(box)
        info["subject_size"] = crop.size

        # How much of the original photo the subject takes up. The limiting dimension
        # (whichever of height or width reaches the edge first) is what "fills the frame"
        # means. This is informational only: cropping and rescaling below remove any
        # difference in how the photos were framed.
        info["height_fill"] = round(crop.height / img.height, 3)
        info["width_fill"] = round(crop.width / img.width, 3)
        info["frame_fill"] = max(info["height_fill"], info["width_fill"])
        info["cropped"] = touches_border(img)

        total = img.width * img.height
        coverage = (np.asarray(img.getchannel("A")) > ALPHA_THRESHOLD).sum() / total
        info["subject_coverage"] = round(float(coverage), 4)
        if coverage < 0.02:
            info["warnings"].append("subject is very small in the original image")

        cropped.append(crop)
        labels.append(label)
        infos.append(info)
        if cutout_cache is not None and key is not None:
            cutout_cache[key] = (label, crop, {**info, "warnings": list(info["warnings"])})
            while len(cutout_cache) > CUTOUT_CACHE_MAX:
                cutout_cache.pop(next(iter(cutout_cache)))

    if progress is not None:
        progress(len(images), len(images), "finishing")

    for a, info in zip(angle_list, infos):
        info["angle"] = a
    # Only check a multi-view set once the user has labeled at least one view;
    # with no labels at all there is nothing to check.
    if len(cropped) > 1 and any(angle_list):
        _check_angles(angle_list, infos)

    # Pass 2: choose scale(s) and frame.
    targets = [r * sz for r, sz in zip(ratios, sizes)]
    if consistent and len(cropped) > 1 and match == "height":
        # A standing character is the same height from every side, so scale each view
        # until its subject has the same height (as a fraction of its canvas). This works
        # even when the photos have different resolutions or were taken at different
        # distances. The view with the widest subject (relative to its height) decides how
        # big that height can be. A view with a lower fill value is made proportionally
        # smaller than the view with the highest one; with equal values all heights match.
        side_views = [i for i, a in enumerate(angle_list) if a != "top"]
        if not side_views:  # only top views: no shared height, frame each on its own
            side_views = list(range(len(cropped)))
        widest_ratio = max(cropped[i].width / cropped[i].height for i in side_views)
        top_fill = max(ratios[i] for i in side_views)
        base = top_fill / max(1.0, widest_ratio)       # character height / canvas, for the top fill value
        scales = [base * (ratios[i] / top_fill) * sizes[i] / c.height for i, c in enumerate(cropped)]
        # A top view shows depth and width, not height, so it borrows the average
        # scale of the other views instead of being forced to the same height.
        if len(side_views) < len(cropped):
            avg = sum(scales[i] / sizes[i] for i in side_views) / len(side_views)
            for i in range(len(cropped)):
                if i not in side_views:
                    scales[i] = min(avg * sizes[i], targets[i] / max(cropped[i].size))
    elif consistent and len(cropped) > 1:
        # match="pixels": one shared scale in raw pixels. Only right when every photo
        # has the same resolution and the character is the same distance from the camera.
        biggest = max(max(c.size) for c in cropped)
        scales = [t / biggest for t in targets]
        heights = [c.height for c in cropped]
        if max(heights) > 0 and min(heights) / max(heights) < 0.6:
            for info in infos:
                info["warnings"].append(
                    "views differ a lot in subject height; check that they show the same "
                    "pose and camera distance"
                )
    else:
        scales = [t / max(c.size) for t, c in zip(targets, cropped)]

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    results: list[PreprocessResult] = []
    for i, (crop, scale, label, info) in enumerate(zip(cropped, scales, labels, infos)):
        size = sizes[i]
        # Shared baseline for "bottom" alignment: the same margin a full-height subject
        # would have, so the tallest view is vertically centered and the rest sit on its feet.
        baseline_margin = round((size - targets[i]) / 2)
        rgba = frame_subject(crop, scale, size, align=align, baseline_margin=baseline_margin)
        rgb = composite_on_color(rgba, bg_color)
        info["scale"] = round(float(scale), 4)
        info["output_size"] = (size, size)

        res = PreprocessResult(source=label, rgba=rgba, rgb=rgb, info=info, angle=angle_list[i])

        if out_path is not None:
            stem = Path(label).stem if not label.startswith("<") else f"image_{i + 1}"
            if angle_list[i]:
                stem = f"{angle_list[i]}_{stem}"
            # Index prefix keeps view order and avoids name clashes.
            base = f"{i + 1:02d}_{stem}" if number_outputs else stem
            res.saved_rgba = str(out_path / f"{base}_rgba.png")
            res.saved_rgb = str(out_path / f"{base}_rgb.png")
            rgba.save(res.saved_rgba)
            rgb.save(res.saved_rgb)

        results.append(res)

    return results


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _parse_color(text: str) -> tuple[int, int, int]:
    parts = [int(p) for p in text.split(",")]
    if len(parts) != 3 or any(not 0 <= p <= 255 for p in parts):
        raise argparse.ArgumentTypeError("color must be R,G,B with values 0-255")
    return parts[0], parts[1], parts[2]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove backgrounds and frame character images for image-to-3D. "
                    "With no image arguments, processes every image in the inputs folder."
    )
    parser.add_argument("images", nargs="*",
                        help="image files to process (default: all images in the inputs folder)")
    parser.add_argument("--input-dir", default=str(INPUT_DIR),
                        help=f"folder to read images from (default: {INPUT_DIR})")
    parser.add_argument("--out", default=str(OUTPUT_DIR),
                        help=f"output folder (default: {OUTPUT_DIR})")
    parser.add_argument("--views", action="store_true",
                        help="treat all images as views of ONE character: shared scale, feet "
                             "aligned, outputs numbered in filename order. Without this flag "
                             "each image is processed on its own.")
    parser.add_argument("--size", type=int, default=512, help="square output size in pixels")
    parser.add_argument("--fg-ratio", type=float, default=0.85,
                        help="fraction of the canvas the subject fills (default 0.85)")
    parser.add_argument("--bg-color", type=_parse_color, default=DEFAULT_BG_COLOR,
                        help="background for the RGB version as R,G,B (default 127,127,127)")
    parser.add_argument("--no-remove-bg", action="store_true",
                        help="skip background removal (images already cut out)")
    parser.add_argument("--align", choices=["center", "bottom"], default=None,
                        help="vertical alignment (default: bottom with --views, center otherwise)")
    parser.add_argument("--model", default="isnet-general-use",
                        help="rembg model (default isnet-general-use; try isnet-anime, birefnet-general)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    # Decide which files to process.
    if args.images:
        paths = [Path(p) for p in args.images]
    else:
        input_dir = Path(args.input_dir)
        paths = find_input_images(input_dir)
        if not paths:
            input_dir.mkdir(parents=True, exist_ok=True)
            print(f"No images found in {input_dir}\n"
                  f"Put your .png/.jpg/.webp images there and run this again.",
                  file=sys.stderr)
            return 1
        print(f"Found {len(paths)} image(s) in {input_dir}")

    common = dict(
        out_dir=args.out,
        size=args.size,
        fg_ratio=args.fg_ratio,
        bg_color=args.bg_color,
        remove_bg=not args.no_remove_bg,
        rembg_model=args.model,
    )

    def report(r: PreprocessResult) -> None:
        print(f"{r.source}")
        print(f"  background: {r.info['background']}")
        print(f"  subject {r.info['subject_size']} px -> scale {r.info['scale']}, "
              f"coverage in original {r.info['subject_coverage']:.1%}")
        for w in r.info["warnings"]:
            print(f"  WARNING: {w}")
        print(f"  saved: {r.saved_rgba}")
        print(f"         {r.saved_rgb}")

    # All images are views of one character: process together.
    if args.views:
        try:
            results = preprocess_images(
                paths, consistent=True, align=args.align, number_outputs=True, **common
            )
        except (FileNotFoundError, ValueError, ImportError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        for r in results:
            report(r)
        print(f"\nDone. {len(results)} view(s) saved to {args.out}")
        return 0

    # Default: each image is its own character, processed one at a time.
    stems = [p.stem.lower() for p in paths]
    if len(set(stems)) != len(stems):
        print("Error: two images share the same name (ignoring extension), so their outputs "
              "would overwrite each other. Rename one of them.", file=sys.stderr)
        return 1

    done, failed = 0, []
    for p in paths:
        try:
            results = preprocess_images(
                [p], consistent=False, align=args.align or "center",
                number_outputs=False, **common
            )
        except ImportError as exc:  # missing rembg affects every image, so stop
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except (FileNotFoundError, ValueError) as exc:
            print(f"{p}\n  FAILED: {exc}")
            failed.append(p)
            continue
        report(results[0])
        done += 1

    print(f"\nDone. {done} image(s) saved to {args.out}" + (f", {len(failed)} failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
