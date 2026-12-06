"""Tests for everything that does not need a GPU. Run: python tests/test_logic.py  (or pytest)."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figurine_views.consistency import ConsistencyConfig, score_view_set, suggest_threshold
from figurine_views.generate import build_prompt
from figurine_views.imaging import contact_sheet, crop_square, foreground_mask, palette_hist
from figurine_views.multiview import Zero123PlusBackend, ViewSpec, prepare_cond_image, split_grid
from figurine_views.pipeline import export_final, generate_candidates, make_views, score_run, write_candidate_sheet
from figurine_views.pose import make_pose_skeleton
from figurine_views.run import Run

BG = (200, 200, 200)


def figure(squeeze=1.0, body=(200, 40, 40), legs=(40, 40, 200), hair=(60, 30, 10), size=320, offset=(0, 0)):
    """Toy 'character': head, body, legs on a plain grey background."""
    img = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(img)
    cx = size // 2 + offset[0]
    w = int(60 * squeeze)
    d.ellipse((cx - 25, 40 + offset[1], cx + 25, 90 + offset[1]), fill=(230, 190, 160))
    d.rectangle((cx - 28, 40 + offset[1], cx + 28, 55 + offset[1]), fill=hair)
    d.rectangle((cx - w, 90 + offset[1], cx + w, 190 + offset[1]), fill=body)
    # white blob fully inside the body: must stay foreground
    d.rectangle((cx - 10, 120 + offset[1], cx + 10, 150 + offset[1]), fill=BG)
    d.rectangle((cx - w // 2, 190 + offset[1], cx + w // 2, 290 + offset[1]), fill=legs)
    return img


class FakeEmbedder:
    """Stands in for DINOv2: 12x12 RGB thumbnail as the feature vector."""

    def embed(self, images):
        return np.stack([np.asarray(im.convert("RGB").resize((12, 12))).astype(np.float64).ravel() - 128 for im in images])


class FakeGenerator:
    name, model_id, width, height = "fake", "fake/model", 320, 320

    def __init__(self):
        self.unloaded = False

    def iter_generate(self, prompt, negative, seeds, pose_image=None):
        self.last = (prompt, negative, pose_image)
        for s in seeds:
            yield s, figure(offset=(s % 5, 0))

    def unload(self):
        self.unloaded = True


class FakeBackend:
    name = "fake"
    views = Zero123PlusBackend.views

    def __init__(self, bad_view=None):
        self.bad_view, self.unloaded = bad_view, False

    def run(self, image, steps=75, seed=0):
        tiles = []
        for i in range(6):
            if i == self.bad_view:
                tiles.append(figure(body=(30, 200, 30), legs=(220, 220, 40), hair=(240, 240, 240)))
            else:
                tiles.append(figure(squeeze=1.0 - 0.08 * (i % 3)))
        return tiles

    def unload(self):
        self.unloaded = True


def test_foreground_mask_keeps_interior_holes():
    img = figure()
    m = foreground_mask(img)
    assert m[130, 160], "interior bg-coloured blob must stay foreground"
    assert not m[5, 5] and not m[310, 310]
    assert m[60, 160] and m[250, 160]


def test_crop_square_is_square_and_centred():
    img = figure(offset=(40, 0))
    out = crop_square(img, foreground_mask(img), margin=0.1, size=128)
    assert out.size == (128, 128)
    assert foreground_mask(out, tol=10)[64, 64]


def test_palette_hist_distinguishes_colours():
    a, b = figure(), figure(body=(30, 200, 30), legs=(220, 220, 40))
    ha, hb = palette_hist(a, foreground_mask(a)), palette_hist(b, foreground_mask(b))
    assert abs(ha.sum() - 1) < 1e-9
    assert np.minimum(ha, ha).sum() > 0.99
    assert np.minimum(ha, hb).sum() < 0.6


def test_split_grid_and_cond_image():
    grid = Image.new("RGB", (640, 960))
    d = ImageDraw.Draw(grid)
    for r in range(3):
        for c in range(2):
            d.rectangle((c * 320, r * 320, c * 320 + 319, r * 320 + 319), fill=(r * 80, c * 100, 50))
    tiles = split_grid(grid, 3, 2)
    assert len(tiles) == 6 and all(t.size == (320, 320) for t in tiles)
    assert tiles[3].getpixel((5, 5)) == (80, 100, 50)  # row 1, col 1
    assert prepare_cond_image(figure()).size == (320, 320)
    assert len(Zero123PlusBackend.views) == 6


def test_pose_skeleton():
    for kind in ("a", "t"):
        img = make_pose_skeleton(kind, 832, 1216)
        assert img.size == (832, 1216)
        assert np.asarray(img).max() == 255 and np.asarray(img).mean() > 0.5
    try:
        make_pose_skeleton("x")
        raise AssertionError("should reject unknown kind")
    except ValueError:
        pass


def test_build_prompt():
    assert "A-pose" in build_prompt("a knight")
    assert "T-pose" in build_prompt("a knight", pose_kind="t")
    assert "pose" not in build_prompt("a knight", pose_kind="none").split("knight,", 1)[1].split("light gray")[0]
    assert build_prompt("a knight", scaffold=False) == "a knight"


def test_consistency_ranks_bad_set_lower_and_flags_outlier():
    emb = FakeEmbedder()
    good = [figure(squeeze=1.0 - 0.08 * (i % 3)) for i in range(6)]
    bad = list(good)
    bad[3] = figure(body=(30, 200, 30), legs=(220, 220, 40), hair=(240, 240, 240))
    sg = score_view_set(good, emb, ref=good[0])
    sb = score_view_set(bad, emb, ref=good[0])
    assert sg["score"] > sb["score"], (sg["score"], sb["score"])
    assert sb["palette_sim_min"] < sg["palette_sim_min"]
    assert 3 in sb["outlier_views"] and sb["flagged"]
    assert not sg["outlier_views"]
    assert "ref_sim_mean" in sg
    json.dumps(sb)  # must be JSON-serialisable
    flagged = score_view_set(good, emb, cfg=ConsistencyConfig(min_score=1.5))
    assert flagged["flagged"] and "below threshold" in flagged["flags"][0]


def test_suggest_threshold():
    r = suggest_threshold([0.9, 0.85], [0.6, 0.7])
    assert r["separable"] and abs(r["threshold"] - 0.775) < 1e-9
    assert not suggest_threshold([0.7, 0.6], [0.8])["separable"]


def test_contact_sheet_size():
    sheet = contact_sheet([figure()] * 5, [f"#{i}" for i in range(5)], cols=3, thumb=100, pad=4)
    assert sheet.size == (3 * 100 + 4 * 4, 2 * 100 + 3 * 4)


def test_run_manifest_roundtrip_and_picks():
    with tempfile.TemporaryDirectory() as td:
        run = Run.create(td, "hero", prompt="a knight")
        assert run.add_candidate(seed=1, model="fake") == 0 and run.add_candidate(seed=2, model="fake") == 1
        run.set_picks([1, 0, 1])
        assert run.picks == [0, 1]
        assert run.toggle_pick(0) is False and run.picks == [1]
        run.save()
        again = Run.open(td, "hero")
        assert again.picks == [1] and again.next_candidate_id() == 2
        try:
            again.set_picks([9])
            raise AssertionError("should reject unknown id")
        except ValueError:
            pass
        for bad in ("../x", "a/b", ""):
            try:
                Run.exists(td, bad)
                raise AssertionError(f"should reject {bad!r}")
            except ValueError:
                pass


def test_full_pipeline_with_fakes():
    with tempfile.TemporaryDirectory() as td:
        run = Run.create(td, "hero", prompt="a knight with a red cape")
        gen = FakeGenerator()
        ids = generate_candidates(run, gen, n=4, seed0=100)
        assert ids == [0, 1, 2, 3] and gen.unloaded
        assert run.candidate(2)["seed"] == 102
        assert gen.last[2] is not None and (run.root / "pose.png").exists()
        more = generate_candidates(run, gen, n=2, seed0=100, pose_kind="none")
        assert more == [4, 5] and gen.last[2] is None
        assert write_candidate_sheet(run).exists()

        run.set_picks([1, 3])
        backend = FakeBackend()
        done = make_views(run, backend)
        assert done == [1, 3] and backend.unloaded
        assert make_views(run, FakeBackend()) == []  # resumable: nothing redone
        assert make_views(run, FakeBackend(), force=True) == [1, 3]
        assert (run.root / run.view_set(1)["sheet"]).exists()
        assert run.view_set(1)["views"][2]["azimuth"] == 150

        # make candidate 3 a bad set, then score both
        make_views(run, FakeBackend(bad_view=2), ids=[3], force=True)
        ranked = score_run(run, FakeEmbedder())
        assert [c for c, _ in ranked][0] == 1, ranked
        assert run.view_set(3)["scores"]["flagged"]

        out = export_final(run, 1, Path(td) / "out")
        info = json.loads((out / "views.json").read_text())
        assert info["candidate"] == 1 and len(info["views"]) == 6 and (out / "source.png").exists()
        assert (out / info["views"][0]["file"]).exists()
        assert Run.open(td, "hero").final == 1


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
