"""A run = one folder with a manifest.json. Every stage reads and writes it, so any stage can be resumed."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

SCHEMA = 1
CAND_DIR = "01_candidates"
VIEWS_DIR = "03_views"
FINAL_DIR = "05_final"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]*$")


def _check_name(name: str) -> str:
    if not _NAME_RE.match(name or ""):
        raise ValueError("run name may only use letters, digits, spaces and . _ - (and must not start with a symbol)")
    return name


class Run:
    def __init__(self, root: Path, data: dict):
        self.root = Path(root)
        self.data = data

    # ---- opening / saving -------------------------------------------------
    @classmethod
    def exists(cls, runs_dir, name: str) -> bool:
        return (Path(runs_dir) / _check_name(name) / "manifest.json").exists()

    @classmethod
    def create(cls, runs_dir, name: str, prompt: str = "", negative: str = "") -> "Run":
        root = Path(runs_dir) / _check_name(name)
        if (root / "manifest.json").exists():
            raise FileExistsError(f"run '{name}' already exists")
        root.mkdir(parents=True, exist_ok=True)
        run = cls(
            root,
            {
                "schema": SCHEMA,
                "name": name,
                "prompt": prompt,
                "negative": negative,
                "candidates": {},
                "picks": [],
                "view_sets": {},
                "final": None,
            },
        )
        run.save()
        return run

    @classmethod
    def open(cls, runs_dir, name: str) -> "Run":
        root = Path(runs_dir) / _check_name(name)
        with open(root / "manifest.json", "r", encoding="utf-8") as f:
            return cls(root, json.load(f))

    @classmethod
    def open_or_create(cls, runs_dir, name: str, prompt: str = "", negative: str = "") -> "Run":
        if cls.exists(runs_dir, name):
            run = cls.open(runs_dir, name)
            if prompt:
                run.data["prompt"] = prompt
            if negative:
                run.data["negative"] = negative
            run.save()
            return run
        return cls.create(runs_dir, name, prompt, negative)

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "manifest.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.root / "manifest.json")

    # ---- simple properties ------------------------------------------------
    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def prompt(self) -> str:
        return self.data.get("prompt", "")

    @property
    def negative(self) -> str:
        return self.data.get("negative", "")

    @property
    def picks(self) -> list[int]:
        return list(self.data["picks"])

    @property
    def final(self) -> int | None:
        return self.data.get("final")

    # ---- candidates -------------------------------------------------------
    def candidate_ids(self) -> list[int]:
        return sorted(int(k) for k in self.data["candidates"])

    def next_candidate_id(self) -> int:
        ids = self.candidate_ids()
        return (ids[-1] + 1) if ids else 0

    def candidate_path(self, cid: int) -> Path:
        return self.root / CAND_DIR / f"cand_{int(cid):04d}.png"

    def candidate(self, cid: int) -> dict:
        return self.data["candidates"][str(int(cid))]

    def add_candidate(self, **info) -> int:
        cid = self.next_candidate_id()
        (self.root / CAND_DIR).mkdir(parents=True, exist_ok=True)
        info["file"] = f"{CAND_DIR}/cand_{cid:04d}.png"
        self.data["candidates"][str(cid)] = info
        return cid

    # ---- picks ------------------------------------------------------------
    def set_picks(self, ids) -> None:
        valid = set(self.candidate_ids())
        ids = [int(i) for i in ids]
        bad = [i for i in ids if i not in valid]
        if bad:
            raise ValueError(f"unknown candidate id(s): {bad}")
        self.data["picks"] = sorted(set(ids))

    def toggle_pick(self, cid: int) -> bool:
        cid = int(cid)
        picks = set(self.data["picks"])
        if cid in picks:
            picks.remove(cid)
            on = False
        else:
            picks.add(cid)
            on = True
        self.set_picks(picks)
        return on

    # ---- view sets --------------------------------------------------------
    def views_dir(self, cid: int) -> Path:
        return self.root / VIEWS_DIR / f"cand_{int(cid):04d}"

    def view_set(self, cid: int) -> dict | None:
        return self.data["view_sets"].get(str(int(cid)))

    def view_set_ids(self) -> list[int]:
        return sorted(int(k) for k in self.data["view_sets"])

    def set_view_set(self, cid: int, backend: str, views: list[dict], sheet: str) -> None:
        self.data["view_sets"][str(int(cid))] = {
            "backend": backend,
            "views": views,
            "sheet": sheet,
            "scores": None,
        }

    def set_scores(self, cid: int, scores: dict) -> None:
        self.data["view_sets"][str(int(cid))]["scores"] = scores

    def set_final(self, cid: int | None) -> None:
        self.data["final"] = None if cid is None else int(cid)
