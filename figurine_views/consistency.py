"""Stage 3: score how consistent a set of views is. Embedding similarity + palette + scale."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .imaging import crop_square, foreground_mask, palette_hist, subject_height
from .util import default_device, free_vram

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ConsistencyConfig:
    outlier_k: float = 3.0  # robust z-score above which a view counts as an outlier
    mad_floor: float = 0.02  # stops a very tight set from flagging tiny differences
    embed_weight: float = 0.8
    palette_weight: float = 0.2
    min_score: float | None = None  # flag sets scoring below this; set it via `calibrate`


class DinoV2Embedder:
    """DINOv2 features (CLS + mean patch token, each L2-normalised)."""

    def __init__(self, model_id: str = "facebook/dinov2-base", device: str | None = None):
        self.model_id = model_id
        self.device = device or default_device()
        self._model = None
        self._proc = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        self._proc = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._load()
        # Resize ourselves so the processor does not centre-crop away parts of the figure.
        resized = [im.convert("RGB").resize((224, 224)) for im in images]
        inputs = self._proc(images=resized, do_resize=False, do_center_crop=False, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            hidden = self._model(**inputs).last_hidden_state
        cls = F.normalize(hidden[:, 0].float(), dim=1)
        patch = F.normalize(hidden[:, 1:].mean(dim=1).float(), dim=1)
        return torch.cat([cls, patch], dim=1).cpu().numpy()

    def unload(self) -> None:
        self._model = self._proc = None
        free_vram()


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def prepare_for_embedding(img: Image.Image, size: int = 224, margin: float = 0.12):
    """Subject cropped and centred on neutral grey, so background and framing do not dominate."""
    mask = foreground_mask(img)
    return crop_square(img, mask, margin=margin, size=size, bg=(128, 128, 128)), mask


def score_view_set(views: list[Image.Image], embedder, ref: Image.Image | None = None, cfg: ConsistencyConfig | None = None) -> dict:
    """Score a ring of views ordered by azimuth. Higher is better. All values are plain floats/lists."""
    cfg = cfg or ConsistencyConfig()
    n = len(views)
    if n < 3:
        raise ValueError("need at least 3 views")

    prepped = [prepare_for_embedding(v) for v in views]
    crops = [p[0] for p in prepped]
    masks = [p[1] for p in prepped]
    to_embed = list(crops)
    if ref is not None:
        to_embed.append(prepare_for_embedding(ref)[0])

    emb = _unit(np.asarray(embedder.embed(to_embed), dtype=np.float64))
    v = emb[:n]
    sim = v @ v.T

    adjacent = [float(sim[i, (i + 1) % n]) for i in range(n)]
    off = sim.copy()
    np.fill_diagonal(off, 0.0)
    mean_other = off.sum(axis=1) / (n - 1)
    med = float(np.median(mean_other))
    mad = max(float(np.median(np.abs(mean_other - med))), cfg.mad_floor)
    z = (med - mean_other) / (1.4826 * mad)
    outliers = [int(i) for i in np.nonzero(z > cfg.outlier_k)[0]]

    hists = [palette_hist(view, m) for view, m in zip(views, masks)]
    palette = [float(np.minimum(hists[i], hists[(i + 1) % n]).sum()) for i in range(n)]

    heights = np.array([subject_height(m) for m in masks], dtype=np.float64)
    height_cv = float(heights.std() / heights.mean()) if heights.mean() > 0 else 0.0

    embed_part = 0.5 * float(np.mean(adjacent)) + 0.5 * float(np.min(adjacent))
    pal_part = 0.5 * float(np.mean(palette)) + 0.5 * float(np.min(palette))
    wsum = (cfg.embed_weight + cfg.palette_weight) or 1.0
    score = (cfg.embed_weight * embed_part + cfg.palette_weight * pal_part) / wsum

    out = {
        "score": float(score),
        "adjacent_sim": adjacent,
        "adjacent_sim_mean": float(np.mean(adjacent)),
        "adjacent_sim_min": float(np.min(adjacent)),
        "palette_sim": palette,
        "palette_sim_mean": float(np.mean(palette)),
        "palette_sim_min": float(np.min(palette)),
        "height_cv": height_cv,
        "outlier_views": outliers,
        "outlier_z": [float(x) for x in z],
    }
    if ref is not None:
        ref_sims = v @ emb[n]
        out["ref_sim"] = [float(x) for x in ref_sims]
        out["ref_sim_mean"] = float(np.mean(ref_sims))
        out["ref_sim_min"] = float(np.min(ref_sims))

    flags = []
    if outliers:
        flags.append(f"outlier view(s): {outliers}")
    if cfg.min_score is not None and score < cfg.min_score:
        flags.append(f"score {score:.3f} below threshold {cfg.min_score:.3f}")
    out["flags"] = flags
    out["flagged"] = bool(flags)
    return out


def load_view_dir(path) -> list[Image.Image]:
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [Image.open(p).convert("RGB") for p in files]


def suggest_threshold(good_scores: list[float], bad_scores: list[float]) -> dict:
    """Midpoint between the worst good set and the best bad set, or a warning if they overlap."""
    worst_good, best_bad = min(good_scores), max(bad_scores)
    separable = worst_good > best_bad
    return {
        "worst_good": float(worst_good),
        "best_bad": float(best_bad),
        "separable": bool(separable),
        "threshold": float((worst_good + best_bad) / 2),
    }
