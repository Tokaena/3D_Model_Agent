"""Stage 1: text -> candidate images. Generators are pluggable via the GENERATORS registry."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from PIL import Image

from .util import default_device, free_vram

DEFAULT_SCAFFOLD = (
    "full body, centered, standing in a neutral A-pose, plain solid light gray background, "
    "soft even studio lighting, character reference sheet, entire figure visible"
)
DEFAULT_NEGATIVE = (
    "cropped, out of frame, cut off, multiple characters, text, watermark, signature, "
    "busy background, dramatic lighting, motion blur, extreme perspective, fisheye"
)


def build_prompt(prompt: str, scaffold: bool = True, pose_kind: str = "a") -> str:
    """Wrap the user's character description with framing/lighting words that help later stages."""
    prompt = prompt.strip()
    if not scaffold:
        return prompt
    text = DEFAULT_SCAFFOLD
    if pose_kind == "t":
        text = text.replace("A-pose", "T-pose")
    elif pose_kind not in ("a",):
        text = text.replace("standing in a neutral A-pose, ", "")
    return f"{prompt}, {text}" if prompt else text


class Generator:
    """Interface. Subclasses need name, model_id, width, height, iter_generate(), unload()."""

    name = "base"
    model_id = ""
    width = 832
    height = 1216

    def iter_generate(
        self, prompt: str, negative: str, seeds: list[int], pose_image: Image.Image | None = None
    ) -> Iterator[tuple[int, Image.Image]]:
        raise NotImplementedError

    def unload(self) -> None:
        pass


class SDXLGenerator(Generator):
    """SDXL-class text-to-image, optionally steered by the OpenPose SDXL ControlNet.

    model_id can be a Hugging Face repo id or a local .safetensors checkpoint path.
    """

    name = "sdxl"
    default_model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    controlnet_id = "thibaud/controlnet-openpose-sdxl-1.0"

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str = "float16",
        offload: bool = False,
        width: int = 832,
        height: int = 1216,
        steps: int = 30,
        guidance: float = 6.5,
        controlnet_scale: float = 0.8,
    ):
        self.model_id = model_id or self.default_model_id
        self.device = device or default_device()
        self.dtype = dtype
        self.offload = offload
        self.width, self.height = width, height
        self.steps, self.guidance = steps, guidance
        self.controlnet_scale = controlnet_scale
        self._pipe = None
        self._with_pose: bool | None = None

    def _ensure(self, with_pose: bool) -> None:
        if self._pipe is not None and self._with_pose == with_pose:
            return
        self.unload()
        import torch

        dtype = getattr(torch, self.dtype)
        kwargs = {}
        if with_pose:
            from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

            kwargs["controlnet"] = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=dtype)
            cls = StableDiffusionXLControlNetPipeline
        else:
            from diffusers import StableDiffusionXLPipeline

            cls = StableDiffusionXLPipeline

        if self.model_id.lower().endswith((".safetensors", ".ckpt")) and Path(self.model_id).exists():
            pipe = cls.from_single_file(self.model_id, torch_dtype=dtype, **kwargs)
        else:
            pipe = cls.from_pretrained(self.model_id, torch_dtype=dtype, **kwargs)

        if self.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        try:
            pipe.enable_vae_tiling()
        except Exception:
            pass
        self._pipe, self._with_pose = pipe, with_pose

    def iter_generate(self, prompt, negative, seeds, pose_image=None):
        import torch

        with_pose = pose_image is not None
        self._ensure(with_pose)
        for seed in seeds:
            kwargs = dict(
                prompt=prompt,
                negative_prompt=negative,
                width=self.width,
                height=self.height,
                num_inference_steps=self.steps,
                guidance_scale=self.guidance,
                generator=torch.Generator("cpu").manual_seed(int(seed)),
            )
            if with_pose:
                kwargs["image"] = pose_image.convert("RGB").resize((self.width, self.height))
                kwargs["controlnet_conditioning_scale"] = self.controlnet_scale
            yield int(seed), self._pipe(**kwargs).images[0]

    def unload(self) -> None:
        self._pipe, self._with_pose = None, None
        free_vram()


GENERATORS = {"sdxl": SDXLGenerator}


def get_generator(name: str = "sdxl", **kwargs) -> Generator:
    if name not in GENERATORS:
        raise KeyError(f"unknown generator '{name}'. Available: {', '.join(GENERATORS)}")
    return GENERATORS[name](**kwargs)
