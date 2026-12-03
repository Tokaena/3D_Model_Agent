"""
generate.py - step 2: turn the preprocessed views into a raw 3D mesh.

Input:  a folder written by step 1 (outputs/prep/<run>/), which holds files such as
        01_front_hero_rgba.png (transparent background, one per view).
Output: outputs/mesh/<timestamp>/mesh.glb and mesh.stl, plus a dict of statistics.

This is a RAW mesh: it is not yet watertight-checked, flattened at the bottom, scaled or
checked against the printer's minimum feature size. That is the job of the next step
(repair.py).

Backends (Tencent Hunyuan3D 2.x, shape generation only, no texturing):
  hunyuan-mv    Hunyuan3D-2mv, multi-view. Uses the front, left and back views.
  hunyuan-mini  Hunyuan3D-2mini, single view. Uses the front view (or the first view).
Texturing is not used: a plain FDM print has no texture, and the texture half of Hunyuan3D
is the part that needs CUDA-only C++ extensions.

Nothing here imports torch or hy3dgen until a mesh is really generated, so the rest of the
program (and the tests) work without them. check_backend() tells the UI whether a backend
is ready and what to install if it is not.

Run from the command line (after step 1 has produced a run folder):
    python generate.py                      # newest run in outputs/prep, multi-view
    python generate.py outputs/prep/<run> --backend hunyuan-mini --quality draft
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

import preprocess as pp

PROJECT_DIR = pp.PROJECT_DIR
MESH_DIR = PROJECT_DIR / "outputs" / "mesh"

BACKENDS: dict[str, dict] = {
    "hunyuan-mv": {
        "label": "Hunyuan3D 2 · multi-view",
        "repo": "tencent/Hunyuan3D-2mv",
        "subfolder": "hunyuan3d-dit-v2-mv",
        "multi_view": True,
        "views": ("front", "left", "back"),     # the keys this model accepts
    },
    "hunyuan-mini": {
        "label": "Hunyuan3D 2 mini · single view",
        "repo": "tencent/Hunyuan3D-2mini",
        "subfolder": "hunyuan3d-dit-v2-mini",
        "multi_view": False,
        "views": ("front",),
    },
}
DEFAULT_BACKEND = "hunyuan-mv"

# name -> (octree resolution, diffusion steps). A higher octree resolution gives a finer
# surface and needs more GPU memory and time. These are starting points, to be tuned on the
# real card (RX 7800 XT, 16 GB).
QUALITY: dict[str, tuple[int, int]] = {
    "draft": (256, 20),
    "standard": (320, 30),
    "high": (380, 40),
}
DEFAULT_QUALITY = "draft"
DEFAULT_SEED = 12345

INSTALL_HINT = (
    "Hunyuan3D is not installed yet. In the project's venv (with the AMD PyTorch already "
    "installed): git clone https://github.com/Tencent/Hunyuan3D-2 third_party/Hunyuan3D-2, "
    "then pip install -r third_party/Hunyuan3D-2/requirements.txt and pip install -e "
    "third_party/Hunyuan3D-2. Skip the two '# for texture' build steps. "
    "The models (several GB) download on first use."
)

_VIEW_NAME = re.compile(r"^\d+_(front|left|back|right|top)_", re.IGNORECASE)

# Loaded pipelines, kept for the life of the program (loading takes a while).
PIPELINES: dict = {}


# --------------------------------------------------------------------------- #
# Finding the views (no torch)
# --------------------------------------------------------------------------- #


def latest_run(root: str | Path | None = None) -> Path | None:
    """Newest step-1 run folder that contains results, or None."""
    root = Path(root) if root is not None else pp.OUTPUT_DIR
    if not root.is_dir():
        return None
    runs = sorted((d for d in root.iterdir() if d.is_dir() and any(d.glob("*_rgba.png"))),
                  key=lambda d: d.name)
    return runs[-1] if runs else None


def find_views(run_dir: str | Path) -> list[tuple[str | None, Path]]:
    """[(angle or None, path)] for every *_rgba.png in a step-1 run, in file (= view) order."""
    run_dir = Path(run_dir)
    found = []
    for f in sorted(run_dir.glob("*_rgba.png")):
        m = _VIEW_NAME.match(f.name)
        found.append((m.group(1).lower() if m else None, f))
    return found


def pick_inputs(backend: str, views: Sequence[tuple[str | None, Path]]) -> tuple[dict[str, Path], list[str]]:
    """Choose which views feed the backend. Returns ({key: path}, warnings).

    Multi-view uses front, left and back; right and top are not accepted by the model and
    are ignored (with a note). A single-view backend uses the front view, else the first.
    Raises ValueError when there is nothing usable.
    """
    spec = BACKENDS[backend]
    if not views:
        raise ValueError("No processed views found. Run step 1 first.")
    by_angle: dict[str, Path] = {}
    for angle, path in views:
        if angle and angle not in by_angle:
            by_angle[angle] = path
    warnings: list[str] = []

    if not spec["multi_view"]:
        if "front" in by_angle:
            chosen = by_angle["front"]
        else:
            chosen = views[0][1]
            warnings.append("No view is labelled Front, so the first view was used.")
        if len(views) > 1:
            warnings.append("This model uses a single view; the other views are not used.")
        return {"front": chosen}, warnings

    inputs = {k: by_angle[k] for k in spec["views"] if k in by_angle}
    if "front" not in inputs:
        raise ValueError("The multi-view model needs a view labelled Front. Label one in step 1 and process again.")
    if len(inputs) < 2:
        raise ValueError("The multi-view model needs at least two of Front, Left and Back. "
                         "Add another view, or switch to the single-view model.")
    missing = [k for k in spec["views"] if k not in inputs]
    if missing:
        warnings.append("No " + " or ".join(missing) + " view; that side will be guessed by the model.")
    ignored = [a for a in by_angle if a not in spec["views"]]
    if ignored:
        warnings.append("Not used by this model: " + ", ".join(sorted(ignored)) + ".")
    unlabelled = sum(1 for a, _ in views if a is None)
    if unlabelled:
        warnings.append(f"{unlabelled} view(s) without an angle were not used.")
    return inputs, warnings


# --------------------------------------------------------------------------- #
# Backend availability and loading (torch only when needed)
# --------------------------------------------------------------------------- #


def check_backend(backend: str) -> tuple[bool, str]:
    """Is this backend ready? Returns (ok, message). Cheap: imports nothing heavy."""
    if backend not in BACKENDS:
        return False, f"Unknown backend '{backend}'."
    if importlib.util.find_spec("torch") is None:
        return False, "PyTorch is not installed in this environment."
    if importlib.util.find_spec("hy3dgen") is None:
        return False, INSTALL_HINT
    if importlib.util.find_spec("trimesh") is None:
        return False, "trimesh is not installed. Run: pip install trimesh"
    return True, "Ready."


def pick_device() -> str:
    """'cuda' (which is also what AMD ROCm builds of PyTorch call the GPU) or 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def pipeline_loaded(backend: str) -> bool:
    return backend in PIPELINES


def load_pipeline(backend: str):
    """Load (once) and return the Hunyuan3D shape pipeline for this backend."""
    if backend in PIPELINES:
        return PIPELINES[backend]
    ok, msg = check_backend(backend)
    if not ok:
        raise ImportError(msg)
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    spec = BACKENDS[backend]
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        spec["repo"], subfolder=spec["subfolder"], use_safetensors=True, device=pick_device(),
    )
    PIPELINES[backend] = pipe
    return pipe


def free_gpu() -> None:
    """Hand cached GPU memory back after a run (best effort)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def render_views(vertices, faces, size: int = 360, angles: Sequence[int] = (0, 90, 180, 270)) -> Image.Image:
    """Draw a mesh from several sides as one image, with plain numpy (no GPU, no 3D viewer).

    Each triangle is drawn as a small shaded square at its centre, farthest first, which looks
    solid for the dense meshes this step makes and costs almost nothing. The tallest side of the
    mesh is treated as "up". The views turn around that axis, so angles 0/90/180/270 show the
    front, one side, the back and the other side (which is which depends on the mesh).
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    bg = np.array([236, 238, 242], dtype=np.uint8)
    if len(v) == 0 or len(f) == 0:
        return Image.fromarray(np.tile(bg, (size, size * len(angles), 1)))

    up = int(np.argmax(v.max(0) - v.min(0)))
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    # Rotations (never mirror), so the longest axis ends up as y.
    v = {1: np.stack([x, y, z], 1), 2: np.stack([x, z, -y], 1), 0: np.stack([-y, x, z], 1)}[up]
    lo, hi = v.min(0), v.max(0)
    ext = float((hi - lo).max()) or 1.0
    v = (v - (lo + hi) / 2) * (0.9 * size / ext)

    tri = v[f]                                           # (faces, 3 corners, xyz)
    centre = tri.mean(1)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.4, 0.5, 0.8])
    light /= np.linalg.norm(light)
    # Square size from the triangles themselves: big triangles (a coarse mesh) need bigger
    # squares to leave no gaps, tiny ones (a dense mesh) need only one pixel.
    longest = np.max(np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], 1), 1)
    k = int(np.clip(np.ceil(np.percentile(longest, 90)), 1, 12))

    tiles = []
    for angle in angles:
        a = np.radians(angle)
        ca, sa = np.cos(a), np.sin(a)

        def turn(p):
            return np.stack([p[:, 0] * ca + p[:, 2] * sa, p[:, 1], -p[:, 0] * sa + p[:, 2] * ca], 1)

        c, n = turn(centre), turn(normal)
        shade = 0.28 + 0.72 * np.abs(n @ light)           # two-sided, so odd winding still shows
        grey = (shade * 215).astype(np.uint8)
        img = np.tile(bg, (size, size, 1))
        order = np.argsort(c[:, 2])                      # far first, so near faces end on top
        px = np.round(c[order, 0] + size / 2).astype(np.int64)
        py = np.round(size / 2 - c[order, 1]).astype(np.int64)
        g = grey[order]
        colour = np.stack([g, g, np.minimum(g.astype(np.int64) + 14, 255).astype(np.uint8)], 1)
        for dy in range(k):
            for dx in range(k):
                qx, qy = px + dx - k // 2, py + dy - k // 2
                ok = (qx >= 0) & (qx < size) & (qy >= 0) & (qy < size)
                img[qy[ok], qx[ok]] = colour[ok]
        tiles.append(img)
    return Image.fromarray(np.concatenate(tiles, axis=1))


# --------------------------------------------------------------------------- #
# Generating
# --------------------------------------------------------------------------- #


def mesh_stats(mesh) -> dict:
    """Numbers about a trimesh-like mesh, for the UI and for the repair step to compare against."""
    stats = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
    }
    try:
        lo, hi = mesh.bounds
        stats["extent"] = [round(float(h - l), 4) for l, h in zip(lo, hi)]   # model units, not mm
    except Exception:
        stats["extent"] = None
    return stats


def generate_mesh(
    run_dir: str | Path,
    backend: str = DEFAULT_BACKEND,
    quality: str = DEFAULT_QUALITY,
    seed: int = DEFAULT_SEED,
    out_root: str | Path | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    pipeline=None,
) -> dict:
    """Generate a raw mesh from the views in a step-1 run folder.

    on_progress follows the same convention as app.process_files: (-1, 1, "Loading model")
    before a model has to load, (0, 1, "Generating") when generation starts, (1, 1,
    "finishing") when saving starts and (1, 1, "done") at the end.
    pipeline: a ready pipeline object (used by tests); otherwise load_pipeline(backend).

    Returns {"mesh_dir", "glb", "stl", "preview" (PNG or None), "stats", "warnings", "inputs"}.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'.")
    if quality not in QUALITY:
        raise ValueError(f"Unknown quality '{quality}'. Use one of: {', '.join(QUALITY)}.")
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError("The processed views are not there any more. Run step 1 again.")
    inputs, warnings = pick_inputs(backend, find_views(run_dir))
    octree, steps = QUALITY[quality]

    if pipeline is None:
        if on_progress and not pipeline_loaded(backend):
            on_progress(-1, 1, "Loading model")
        pipeline = load_pipeline(backend)

    images = {k: Image.open(p).convert("RGBA") for k, p in inputs.items()}
    image_arg = images if BACKENDS[backend]["multi_view"] else images["front"]

    if on_progress:
        on_progress(0, 1, "Generating")
    try:
        import torch
        generator = torch.manual_seed(int(seed))
    except ImportError:          # only happens with an injected pipeline (tests)
        generator = None
    result = pipeline(
        image=image_arg,
        num_inference_steps=steps,
        octree_resolution=octree,
        num_chunks=20000,
        generator=generator,
        output_type="trimesh",
    )
    mesh = result[0] if isinstance(result, (list, tuple)) else result

    if on_progress:
        on_progress(1, 1, "finishing")
    out_root = Path(out_root) if out_root is not None else MESH_DIR
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    mesh_dir = out_root / stamp
    k = 1
    while mesh_dir.exists():
        k += 1
        mesh_dir = out_root / f"{stamp}-{k}"
    mesh_dir.mkdir(parents=True)
    glb, stl = mesh_dir / "mesh.glb", mesh_dir / "mesh.stl"
    mesh.export(str(glb))
    mesh.export(str(stl))
    stats = mesh_stats(mesh)
    stats.update({"backend": backend, "quality": quality, "seed": int(seed),
                  "octree_resolution": octree, "steps": steps, "source_run": str(run_dir)})
    (mesh_dir / "info.json").write_text(_to_json(stats), encoding="utf-8")
    preview = mesh_dir / "preview.png"
    try:
        render_views(mesh.vertices, mesh.faces).save(preview)
    except Exception as exc:       # the preview is a convenience; the mesh is already saved
        print(f"(could not draw the preview image: {exc})", file=sys.stderr)
        preview = None
    free_gpu()
    if on_progress:
        on_progress(1, 1, "done")
    return {"mesh_dir": mesh_dir, "glb": glb, "stl": stl, "preview": preview, "stats": stats,
            "warnings": warnings, "inputs": {k: str(v) for k, v in inputs.items()}}


def _to_json(data: dict) -> str:
    import json
    return json.dumps(data, indent=1)


def describe(stats: dict) -> str:
    """One line about a finished mesh, for the UI."""
    parts = [f"{stats['faces']:,} faces", "watertight" if stats.get("watertight") else "not watertight yet"]
    return " · ".join(parts)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a raw 3D mesh from step-1 results.")
    ap.add_argument("run_dir", nargs="?", help="step-1 run folder (default: the newest in outputs/prep)")
    ap.add_argument("--backend", choices=list(BACKENDS), default=DEFAULT_BACKEND)
    ap.add_argument("--quality", choices=list(QUALITY), default=DEFAULT_QUALITY)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    if run_dir is None:
        print("No processed views found. Run step 1 first (python app.py or python preprocess.py --views).",
              file=sys.stderr)
        return 1
    ok, msg = check_backend(args.backend)
    if not ok:
        print(msg, file=sys.stderr)
        return 1
    t0 = time.monotonic()
    try:
        res = generate_mesh(run_dir, args.backend, args.quality, args.seed,
                            on_progress=lambda d, t, n: print(f"  {n}...", flush=True))
    except (ValueError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for w in res["warnings"]:
        print("note:", w)
    print(f"Saved {res['glb']} and {res['stl']} ({describe(res['stats'])}) in {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
