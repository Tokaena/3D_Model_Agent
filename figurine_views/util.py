"""Small shared helpers. Nothing here imports torch at module level."""

from __future__ import annotations

import gc


def free_vram() -> None:
    """Release cached GPU memory (works on ROCm builds too, which expose torch.cuda)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
