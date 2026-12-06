"""Stage 2: one image -> several consistent views. Backends are pluggable via BACKENDS."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .imaging import crop_square, foreground_mask
from .util import default_device, free_vram


@dataclass(frozen=True)
class ViewSpec:
    index: int
    azimuth: int  # degrees around the character, relative to the input image's camera
    elevation: int  # degrees above (+) or below (-) the horizon


def prepare_cond_image(img: Image.Image, size: int = 320, margin: float = 0.08) -> Image.Image:
    """Cut the subject out, centre it on white, pad to a square."""
    return crop_square(img, foreground_mask(img), margin=margin, size=size, bg=(255, 255, 255))


def split_grid(grid: Image.Image, rows: int, cols: int) -> list[Image.Image]:
    """Split a row-major grid image into tiles."""
    w, h = grid.size
    tw, th = w // cols, h // rows
    return [grid.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)) for r in range(rows) for c in range(cols)]


class MultiViewBackend:
    name = "base"
    views: list[ViewSpec] = []

    def run(self, image: Image.Image, steps: int = 75, seed: int = 0) -> list[Image.Image]:
        raise NotImplementedError

    def unload(self) -> None:
        pass


class Zero123PlusBackend(MultiViewBackend):
    """Zero123++ v1.2: returns 6 fixed views in one 3-row x 2-column grid (320 px tiles).

    The azimuth/elevation list below follows the Zero123++ v1.2 documentation as I
    remember it; double-check against the model card if exact angles matter to you.
    Azimuths are relative to the input image, so 30/90/150/210/270/330 are not "front,
    side, back" in the strict sense. 150 and 210 are the most back-facing views.
    """

    name = "zero123plus"
    model_id = "sudo-ai/zero123plus-v1.2"
    pipeline_id = "sudo-ai/zero123plus-pipeline"
    ROWS, COLS = 3, 2
    views = [
        ViewSpec(i, az, el)
        for i, (az, el) in enumerate(
            [(30, 20), (90, -10), (150, 20), (210, -10), (270, 20), (330, -10)]
        )
    ]

    def __init__(self, device: str | None = None, dtype: str = "float16", offload: bool = False):
        self.device = device or default_device()
        self.dtype = dtype
        self.offload = offload
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

        pipe = DiffusionPipeline.from_pretrained(
            self.model_id,
            custom_pipeline=self.pipeline_id,
            torch_dtype=getattr(torch, self.dtype),
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
        if self.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        self._pipe = pipe

    def run(self, image: Image.Image, steps: int = 75, seed: int = 0) -> list[Image.Image]:
        import torch

        self.load()
        cond = prepare_cond_image(image, size=320)
        gen = torch.Generator("cpu").manual_seed(int(seed))
        try:
            grid = self._pipe(cond, num_inference_steps=steps, generator=gen).images[0]
        except TypeError:  # custom pipeline that does not forward `generator`
            torch.manual_seed(int(seed))
            grid = self._pipe(cond, num_inference_steps=steps).images[0]
        return split_grid(grid, self.ROWS, self.COLS)

    def unload(self) -> None:
        self._pipe = None
        free_vram()


BACKENDS = {"zero123plus": Zero123PlusBackend}


def get_backend(name: str = "zero123plus", **kwargs) -> MultiViewBackend:
    if name not in BACKENDS:
        raise KeyError(f"unknown backend '{name}'. Available: {', '.join(BACKENDS)}")
    return BACKENDS[name](**kwargs)
