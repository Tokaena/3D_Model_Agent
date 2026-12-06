"""Image helpers: background masks, subject cropping, palette histograms, contact sheets."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
RESAMPLE_LANCZOS = Image.Resampling.LANCZOS


def _estimate_bg_color(arr: np.ndarray, patch: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    p = max(1, min(patch, h // 4, w // 4))
    corners = [arr[:p, :p], arr[:p, -p:], arr[-p:, :p], arr[-p:, -p:]]
    flat = np.concatenate([c.reshape(-1, arr.shape[2]) for c in corners])
    return np.median(flat, axis=0)


def foreground_mask(img: Image.Image, tol: int = 28, work_size: int = 512) -> np.ndarray:
    """Boolean HxW mask of the subject.

    Uses the alpha channel if the image has a real one. Otherwise assumes a plain
    background: pixels close to the corner colour AND connected to the image border
    count as background, so same-coloured regions inside the figure stay foreground.
    For busy or gradient backgrounds, remove the background with rembg first.
    """
    if img.mode == "RGBA":
        alpha = np.asarray(img.getchannel("A"))
        if alpha.min() < 250:
            return alpha > 127

    rgb = img.convert("RGB")
    w0, h0 = rgb.size
    scale = min(1.0, work_size / max(w0, h0))
    if scale < 1.0:
        small = rgb.resize((max(1, round(w0 * scale)), max(1, round(h0 * scale))), RESAMPLE_BILINEAR)
    else:
        small = rgb
    arr = np.asarray(small).astype(np.int16)
    bg = _estimate_bg_color(arr)
    dist = np.abs(arr - bg).max(axis=2)

    allowed = ((dist <= tol) * 255).astype(np.uint8)
    # Background = bg-coloured pixels connected to the image border. Grow a border seed
    # through the allowed pixels (8-connected) until it stops changing.
    reach = np.zeros_like(allowed)
    reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = 255, 255, 255, 255
    reach = np.minimum(reach, allowed)
    for _ in range(4 * max(allowed.shape)):
        grown = np.minimum(np.asarray(Image.fromarray(reach).filter(ImageFilter.MaxFilter(3))), allowed)
        if np.array_equal(grown, reach):
            break
        reach = grown

    fg = reach == 0
    fg_img = Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    if fg_img.size != (w0, h0):
        fg_img = fg_img.resize((w0, h0), RESAMPLE_BILINEAR)
    return np.asarray(fg_img) > 127


def subject_height(mask: np.ndarray) -> int:
    ys = np.nonzero(mask.any(axis=1))[0]
    return int(ys.max() - ys.min() + 1) if ys.size else 0


def crop_square(
    img: Image.Image,
    mask: np.ndarray,
    margin: float = 0.08,
    size: int | None = None,
    bg: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Crop to the subject, composite on a flat colour, pad to a centred square."""
    rgb_img = img.convert("RGB")
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        side = max(rgb_img.size)
        canvas = Image.new("RGB", (side, side), bg)
        canvas.paste(rgb_img, ((side - rgb_img.width) // 2, (side - rgb_img.height) // 2))
        return canvas.resize((size, size), RESAMPLE_LANCZOS) if size else canvas

    grown = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    m3 = (np.asarray(grown) > 127)[..., None]
    comp = np.where(m3, np.asarray(rgb_img), np.array(bg, dtype=np.uint8)).astype(np.uint8)

    l, r = int(xs.min()), int(xs.max()) + 1
    t, b = int(ys.min()), int(ys.max()) + 1
    sw, sh = r - l, b - t
    side = int(round(max(sw, sh) * (1 + 2 * margin)))
    canvas = Image.new("RGB", (side, side), bg)
    canvas.paste(Image.fromarray(comp).crop((l, t, r, b)), ((side - sw) // 2, (side - sh) // 2))
    if size:
        canvas = canvas.resize((size, size), RESAMPLE_LANCZOS)
    return canvas


HUE_BINS = 12


def palette_hist(img: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Coarse colour histogram of subject pixels: 12 hue bins + dark/mid/light bins.

    Shading changes between views mostly move pixels within a bin, while a costume or
    hair colour change moves them between bins.
    """
    hsv = np.asarray(img.convert("RGB").convert("HSV")).astype(np.float32) / 255.0
    sel = hsv[mask]
    hist = np.zeros(HUE_BINS + 3, dtype=np.float64)
    if sel.shape[0] == 0:
        return hist
    h, s, v = sel[:, 0], sel[:, 1], sel[:, 2]
    chroma = (s > 0.25) & (v > 0.2)
    dark = (~chroma) & (v < 0.3)
    light = (~chroma) & (~dark) & (v > 0.7)
    mid = (~chroma) & (~dark) & (~light)
    hb = np.minimum((h[chroma] * HUE_BINS).astype(int), HUE_BINS - 1)
    hist[:HUE_BINS] = np.bincount(hb, minlength=HUE_BINS)
    hist[HUE_BINS] = dark.sum()
    hist[HUE_BINS + 1] = mid.sum()
    hist[HUE_BINS + 2] = light.sum()
    total = hist.sum()
    return hist / total if total > 0 else hist


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def contact_sheet(
    images: list[Image.Image],
    labels: list[str] | None = None,
    cols: int = 4,
    thumb: int = 256,
    pad: int = 8,
    bg: tuple[int, int, int] = (24, 24, 24),
) -> Image.Image:
    n = max(1, len(images))
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * thumb + (cols + 1) * pad, rows * thumb + (rows + 1) * pad), bg)
    draw = ImageDraw.Draw(sheet)
    font = _font(max(12, thumb // 16))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        x, y = pad + c * (thumb + pad), pad + r * (thumb + pad)
        tile = ImageOps.contain(im.convert("RGB"), (thumb, thumb))
        sheet.paste(tile, (x + (thumb - tile.width) // 2, y + (thumb - tile.height) // 2))
        if labels:
            text = str(labels[i])
            x0, y0, x1, y1 = draw.textbbox((x + 4, y + 4), text, font=font)
            draw.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=(0, 0, 0))
            draw.text((x + 4, y + 4), text, fill=(255, 255, 255), font=font)
    return sheet
