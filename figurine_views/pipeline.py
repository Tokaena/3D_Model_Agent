"""Orchestration. Each function does one stage, saves progress to the manifest after every item,
and unloads heavy models when it finishes, so VRAM never holds two models at once."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from PIL import Image

from .consistency import ConsistencyConfig, score_view_set
from .generate import DEFAULT_NEGATIVE, build_prompt
from .imaging import contact_sheet
from .pose import make_pose_skeleton
from .run import FINAL_DIR, Run


def generate_candidates(
    run: Run,
    generator,
    n: int,
    seed0: int = 0,
    pose_kind: str = "a",
    pose_image: Image.Image | None = None,
    scaffold: bool = True,
    negative: str | None = None,
    log: Callable[[str], None] = print,
) -> list[int]:
    """Stage 1. Seeds are seed0 + candidate id, so re-running with the same seed0 adds new seeds."""
    prompt = build_prompt(run.prompt, scaffold, pose_kind if pose_image is None else "none")
    neg = negative if negative is not None else (run.negative or DEFAULT_NEGATIVE)

    if pose_image is None and pose_kind in ("a", "t"):
        pose_image = make_pose_skeleton(pose_kind, generator.width, generator.height)
    if pose_image is not None:
        pose_image.save(run.root / "pose.png")

    first = run.next_candidate_id()
    seeds = [seed0 + first + i for i in range(n)]
    new_ids: list[int] = []
    try:
        for seed, img in generator.iter_generate(prompt, neg, seeds, pose_image):
            cid = run.add_candidate(
                seed=seed,
                model=generator.name,
                model_id=generator.model_id,
                prompt=prompt,
                negative=neg,
                pose=("custom" if pose_kind not in ("a", "t") and pose_image is not None else pose_kind),
            )
            img.save(run.candidate_path(cid))
            run.save()
            new_ids.append(cid)
            log(f"candidate {cid} (seed {seed}) saved")
    finally:
        generator.unload()
    return new_ids


def write_candidate_sheet(run: Run, cols: int = 4, thumb: int = 256) -> Path:
    ids = run.candidate_ids()
    images = [Image.open(run.candidate_path(c)) for c in ids]
    labels = [f"#{c}{' *' if c in run.picks else ''}" for c in ids]
    path = run.root / "candidates_sheet.png"
    contact_sheet(images, labels, cols=cols, thumb=thumb).save(path)
    return path


def make_views(
    run: Run,
    backend,
    ids: list[int] | None = None,
    steps: int = 75,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> list[int]:
    """Stage 2 for the picked candidates (or the ids given). Skips sets that already exist."""
    ids = list(ids) if ids else run.picks
    if not ids:
        raise ValueError("nothing picked: pick candidates first")
    done: list[int] = []
    try:
        for cid in ids:
            if run.view_set(cid) and not force:
                log(f"candidate {cid}: views already exist, skipping (use force to redo)")
                continue
            src = Image.open(run.candidate_path(cid)).convert("RGB")
            seed = int(run.candidate(cid).get("seed", 0))
            tiles = backend.run(src, steps=steps, seed=seed)
            if len(tiles) != len(backend.views):
                raise RuntimeError(f"backend returned {len(tiles)} views, expected {len(backend.views)}")

            vdir = run.views_dir(cid)
            vdir.mkdir(parents=True, exist_ok=True)
            entries = []
            for spec, tile in zip(backend.views, tiles):
                fname = f"view_{spec.index}_az{spec.azimuth:03d}_el{spec.elevation:+03d}.png"
                tile.save(vdir / fname)
                entries.append(
                    {
                        "index": spec.index,
                        "azimuth": spec.azimuth,
                        "elevation": spec.elevation,
                        "file": str((vdir / fname).relative_to(run.root).as_posix()),
                    }
                )
            sheet_img = contact_sheet(
                [src] + tiles,
                ["source"] + [f"az {s.azimuth} el {s.elevation:+d}" for s in backend.views],
                cols=len(tiles) + 1 if len(tiles) <= 3 else 4,
                thumb=256,
            )
            sheet_path = vdir / "sheet.png"
            sheet_img.save(sheet_path)
            run.set_view_set(cid, backend.name, entries, str(sheet_path.relative_to(run.root).as_posix()))
            run.save()
            done.append(cid)
            log(f"candidate {cid}: {len(tiles)} views saved")
    finally:
        backend.unload()
    return done


def score_run(
    run: Run,
    embedder,
    ids: list[int] | None = None,
    cfg: ConsistencyConfig | None = None,
    log: Callable[[str], None] = print,
) -> list[tuple[int, dict]]:
    """Stage 3. Returns [(candidate id, scores)] best first."""
    ids = list(ids) if ids else run.view_set_ids()
    results: list[tuple[int, dict]] = []
    try:
        for cid in ids:
            vs = run.view_set(cid)
            if not vs:
                continue
            views = [Image.open(run.root / e["file"]).convert("RGB") for e in vs["views"]]
            ref = Image.open(run.candidate_path(cid)).convert("RGB")
            scores = score_view_set(views, embedder, ref=ref, cfg=cfg)
            run.set_scores(cid, scores)
            run.save()
            results.append((cid, scores))
            log(f"candidate {cid}: score {scores['score']:.3f}" + (" (flagged)" if scores["flagged"] else ""))
    finally:
        if hasattr(embedder, "unload"):
            embedder.unload()
    return sorted(results, key=lambda r: r[1]["score"], reverse=True)


def export_final(run: Run, cid: int, out_dir: str | Path | None = None) -> Path:
    """Copy the chosen set to a clean folder with a views.json describing every file."""
    vs = run.view_set(cid)
    if not vs:
        raise ValueError(f"candidate {cid} has no views yet")
    out = Path(out_dir) if out_dir else run.root / FINAL_DIR
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(run.candidate_path(cid), out / "source.png")
    shutil.copy2(run.root / vs["sheet"], out / "sheet.png")
    views = []
    for e in vs["views"]:
        name = Path(e["file"]).name
        shutil.copy2(run.root / e["file"], out / name)
        views.append({"file": name, "azimuth": e["azimuth"], "elevation": e["elevation"]})

    info = {
        "run": run.name,
        "candidate": int(cid),
        "prompt": run.candidate(cid).get("prompt"),
        "seed": run.candidate(cid).get("seed"),
        "backend": vs["backend"],
        "source": "source.png",
        "views": views,
        "scores": vs.get("scores"),
        "note": "azimuth is relative to the source image's camera (0 = source view)",
    }
    (out / "views.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    run.set_final(cid)
    run.save()
    return out
