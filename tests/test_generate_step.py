"""Tests for generate_step.py (no GPU, no Gradio). Run from the project folder: python tests/test_generate_step.py"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import generate_step as gs
import preprocess as pp
from figurine_views.pipeline import generate_candidates, make_views, score_run
from test_figurine_views import FakeBackend, FakeEmbedder, FakeGenerator


def _fresh(td):
    gs.RUNS_DIR = Path(td)
    run = gs.open_run("hero", "a knight", create=True)
    generate_candidates(run, FakeGenerator(), n=4, seed0=10, log=lambda m: None)
    return run


def test_open_run_rules():
    with tempfile.TemporaryDirectory() as td:
        gs.RUNS_DIR = Path(td)
        for args, kwargs in [(("", "x"), {"create": True}), (("hero", ""), {"create": True}), (("hero",), {})]:
            try:
                gs.open_run(*args, **kwargs)
                raise AssertionError(f"should refuse {args} {kwargs}")
            except ValueError:
                pass
        try:
            gs.open_run("../evil", "x", create=True)
            raise AssertionError("path-like run name must be refused")
        except ValueError:
            pass
        run = gs.open_run("hero", "a knight", create=True)
        again = gs.open_run("hero", "a knight in blue")      # existing run: prompt updates
        assert again.prompt == "a knight in blue" and run.name == again.name


def test_picks_from_clicks_and_text():
    with tempfile.TemporaryDirectory() as td:
        run = _fresh(td)
        assert gs.parse_ids("2, 5 and 9") == [2, 5, 9] and gs.parse_ids("") == []
        gs.toggle_by_index(run, 1)
        gs.toggle_by_index(run, 3)
        assert run.picks == [1, 3] and gs.picks_text(run) == "1, 3"
        gs.toggle_by_index(run, 1)
        gs.toggle_by_index(run, 99)          # out of range: ignored
        gs.toggle_by_index(run, None)
        assert run.picks == [3]
        gs.set_picks_from_text(run, "0, 2")
        assert run.picks == [0, 2]
        try:
            gs.set_picks_from_text(run, "0, 77")
            raise AssertionError("unknown id must be refused")
        except ValueError:
            pass
        captions = [c for _, c in gs.candidate_items(run)]
        assert captions == ["#0  ✓ picked", "#1", "#2  ✓ picked", "#3"]
        assert all(Path(p).exists() for p, _ in gs.candidate_items(run))


def test_ranking_choices_and_send_files():
    with tempfile.TemporaryDirectory() as td:
        run = _fresh(td)
        run.set_picks([1, 3])
        make_views(run, FakeBackend(), log=lambda m: None)
        make_views(run, FakeBackend(bad_view=2), ids=[3], force=True, log=lambda m: None)

        # before scoring: listed, but last-resort order and no scores
        assert [r[0] for r in gs.ranking_rows(run)] == [1, 3] and gs.ranking_rows(run)[0][1] is None
        assert "not scored" in gs.choice_list(run)[0][0]

        score_run(run, FakeEmbedder(), ids=[1, 3], log=lambda m: None)
        rows = gs.ranking_rows(run)
        assert [r[0] for r in rows] == [1, 3] and rows[0][1] > rows[1][1] and rows[1][4]
        assert [c for _, c in gs.choice_list(run)] == [1, 3]
        assert "#1" in gs.review_message(run) and "#3" in gs.review_message(run)   # best, and flagged
        assert [Path(p).exists() for p, _ in gs.sheet_items(run)] == [True, True]

        files = gs.files_to_send(run, 1)
        assert len(files) == 7 and all(Path(f).exists() for f in files)
        assert pp.guess_angle(files[0]) == "front"
        assert [pp.guess_angle(f) for f in files[1:]] == [None] * 6      # views stay unlabeled on purpose
        assert len({Path(f).name for f in files}) == 7

        for bad in (None, 0, 99):
            try:
                gs.files_to_send(run, bad)
                raise AssertionError(f"should refuse {bad!r}")
            except ValueError:
                pass


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
