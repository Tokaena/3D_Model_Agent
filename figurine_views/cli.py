"""Command line: python -m figurine_views <command> ...  (the same steps are in Meshsmith: app.py)"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

# Same folder Meshsmith's "Generate images" step uses, so runs show up in both.
DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "generate"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="figurine_views", description=__doc__)
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR),
                   help="folder that holds all runs (default: outputs/generate in the project; Meshsmith uses the same one)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="stage 1: make candidate images (creates the run if new)")
    g.add_argument("run")
    g.add_argument("--prompt", default="", help="character description (required for a new run)")
    g.add_argument("--negative", default="")
    g.add_argument("-n", type=int, default=8, help="how many candidates")
    g.add_argument("--seed0", type=int, default=0)
    g.add_argument("--pose", choices=["a", "t", "none"], default="a", help="built-in pose guide")
    g.add_argument("--pose-image", help="your own OpenPose skeleton image (overrides --pose)")
    g.add_argument("--model", default="sdxl", help="generator name (see GENERATORS)")
    g.add_argument("--model-id", help="HF repo id or local .safetensors checkpoint")
    g.add_argument("--width", type=int, default=832)
    g.add_argument("--height", type=int, default=1216)
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--guidance", type=float, default=6.5)
    g.add_argument("--controlnet-scale", type=float, default=0.8)
    g.add_argument("--offload", action="store_true", help="CPU offload to save VRAM (slower)")
    g.add_argument("--no-scaffold", action="store_true", help="use your prompt exactly as written")

    s = sub.add_parser("sheet", help="write a contact sheet of all candidates")
    s.add_argument("run")
    s.add_argument("--cols", type=int, default=4)

    k = sub.add_parser("pick", help="set the favourite candidates (replaces earlier picks)")
    k.add_argument("run")
    k.add_argument("ids", type=int, nargs="+")

    v = sub.add_parser("views", help="stage 2: multi-view for the picked candidates")
    v.add_argument("run")
    v.add_argument("--backend", default="zero123plus")
    v.add_argument("--ids", type=int, nargs="*", help="override the picks")
    v.add_argument("--steps", type=int, default=75)
    v.add_argument("--force", action="store_true")
    v.add_argument("--offload", action="store_true")

    c = sub.add_parser("score", help="stage 3: consistency scores for every view set")
    c.add_argument("run")
    c.add_argument("--embedder-id", default="facebook/dinov2-base")
    c.add_argument("--min-score", type=float, help="flag sets below this score (see calibrate)")
    c.add_argument("--ids", type=int, nargs="*")

    e = sub.add_parser("export", help="copy the chosen set to a clean folder with views.json")
    e.add_argument("run")
    e.add_argument("id", type=int)
    e.add_argument("--out")

    cal = sub.add_parser("calibrate", help="suggest a score threshold from folders of good and bad sets")
    cal.add_argument("--good", nargs="+", required=True, help="folders, each holding one good set of view images")
    cal.add_argument("--bad", nargs="+", required=True, help="folders, each holding one bad set")
    cal.add_argument("--embedder-id", default="facebook/dinov2-base")
    return p


def _print_ranking(results) -> None:
    print(f"{'id':>4} {'score':>7} {'adj_mean':>9} {'adj_min':>8} {'palette':>8} {'ref_min':>8} {'h_cv':>6}  flags")
    for cid, s in results:
        print(
            f"{cid:>4} {s['score']:>7.3f} {s['adjacent_sim_mean']:>9.3f} {s['adjacent_sim_min']:>8.3f} "
            f"{s['palette_sim_mean']:>8.3f} {s.get('ref_sim_min', float('nan')):>8.3f} {s['height_cv']:>6.3f}  "
            + "; ".join(s["flags"])
        )


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    from .run import Run

    if args.cmd == "generate":
        from .generate import get_generator
        from .pipeline import generate_candidates, write_candidate_sheet

        if not Run.exists(args.runs_dir, args.run) and not args.prompt:
            raise SystemExit("new run: please pass --prompt")
        run = Run.open_or_create(args.runs_dir, args.run, args.prompt, args.negative)
        gen = get_generator(
            args.model,
            model_id=args.model_id,
            offload=args.offload,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance=args.guidance,
            controlnet_scale=args.controlnet_scale,
        )
        pose_image = Image.open(args.pose_image) if args.pose_image else None
        generate_candidates(
            run, gen, args.n, seed0=args.seed0, pose_kind=args.pose, pose_image=pose_image,
            scaffold=not args.no_scaffold, negative=args.negative or None,
        )
        print("contact sheet:", write_candidate_sheet(run))
        print(f"next: python -m figurine_views pick {args.run} <ids...>")

    elif args.cmd == "sheet":
        from .pipeline import write_candidate_sheet

        print(write_candidate_sheet(Run.open(args.runs_dir, args.run), cols=args.cols))

    elif args.cmd == "pick":
        run = Run.open(args.runs_dir, args.run)
        run.set_picks(args.ids)
        run.save()
        print("picks:", run.picks)

    elif args.cmd == "views":
        from .multiview import get_backend
        from .pipeline import make_views

        run = Run.open(args.runs_dir, args.run)
        backend = get_backend(args.backend, offload=args.offload)
        make_views(run, backend, ids=args.ids, steps=args.steps, force=args.force)
        print(f"next: python -m figurine_views score {args.run}")

    elif args.cmd == "score":
        from .consistency import ConsistencyConfig, DinoV2Embedder
        from .pipeline import score_run

        run = Run.open(args.runs_dir, args.run)
        cfg = ConsistencyConfig(min_score=args.min_score)
        results = score_run(run, DinoV2Embedder(args.embedder_id), ids=args.ids, cfg=cfg)
        print()
        _print_ranking(results)
        print(f"\nnext: look at each set's sheet.png, then: python -m figurine_views export {args.run} <id>")

    elif args.cmd == "export":
        from .pipeline import export_final

        print("exported to", export_final(Run.open(args.runs_dir, args.run), args.id, args.out))

    elif args.cmd == "calibrate":
        from .consistency import DinoV2Embedder, load_view_dir, score_view_set, suggest_threshold

        emb = DinoV2Embedder(args.embedder_id)
        good = [score_view_set(load_view_dir(d), emb)["score"] for d in args.good]
        bad = [score_view_set(load_view_dir(d), emb)["score"] for d in args.bad]
        emb.unload()
        print("good:", [round(x, 3) for x in good])
        print("bad: ", [round(x, 3) for x in bad])
        res = suggest_threshold(good, bad)
        if res["separable"]:
            print(f"separable. suggested --min-score {res['threshold']:.3f}")
        else:
            print(f"overlap (worst good {res['worst_good']:.3f} <= best bad {res['best_bad']:.3f}); "
                  "add more examples or rely on the outlier flags and your eyes")
    return 0
