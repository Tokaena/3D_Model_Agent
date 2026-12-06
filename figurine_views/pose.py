"""Built-in OpenPose-style skeletons (A-pose / T-pose) for the pose ControlNet.

Drawn in the standard 18-keypoint OpenPose colours so thibaud/controlnet-openpose-sdxl-1.0
reads them. The figure faces the viewer, so the figure's right side is on the image left.
Coordinates are (u, v) in "figure units": u is horizontal offset from centre, v runs from
0 (nose) to 1 (ankles), both scaled by the figure height. That keeps proportions fixed
whatever the canvas aspect ratio is.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

# index: 0 nose, 1 neck, 2 R shoulder, 3 R elbow, 4 R wrist, 5 L shoulder, 6 L elbow, 7 L wrist,
# 8 R hip, 9 R knee, 10 R ankle, 11 L hip, 12 L knee, 13 L ankle, 14 R eye, 15 L eye, 16 R ear, 17 L ear
_COMMON = {
    0: (0.0, 0.0),
    1: (0.0, 0.10),
    2: (-0.0875, 0.1125),
    5: (0.0875, 0.1125),
    8: (-0.05, 0.50),
    9: (-0.0625, 0.75),
    10: (-0.10, 1.0),
    11: (0.05, 0.50),
    12: (0.0625, 0.75),
    13: (0.10, 1.0),
    14: (-0.025, -0.025),
    15: (0.025, -0.025),
    16: (-0.056, -0.006),
    17: (0.056, -0.006),
}
_ARMS = {
    "a": {3: (-0.175, 0.275), 4: (-0.25, 0.4375), 6: (0.175, 0.275), 7: (0.25, 0.4375)},
    "t": {3: (-0.20, 0.1125), 4: (-0.35, 0.1125), 6: (0.20, 0.1125), 7: (0.35, 0.1125)},
}

LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]
COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
    (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
]


def make_pose_skeleton(
    kind: str = "a",
    width: int = 832,
    height: int = 1216,
    figure_frac: float = 0.78,
    top_frac: float = 0.12,
) -> Image.Image:
    """Return an RGB skeleton image. kind: 'a' (A-pose) or 't' (T-pose)."""
    kind = kind.lower()
    if kind not in _ARMS:
        raise ValueError("pose kind must be 'a' or 't'")
    pts = {**_COMMON, **_ARMS[kind]}
    fig_h = figure_frac * height
    top = top_frac * height
    cx = width / 2
    xy = {i: (cx + u * fig_h, top + v * fig_h) for i, (u, v) in pts.items()}

    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    stick = max(4, round(height / 150))
    radius = max(3, round(height / 220))
    for (a, b), color in zip(LIMBS, COLORS):
        dim = tuple(int(c * 0.6) for c in color)
        draw.line([xy[a], xy[b]], fill=dim, width=stick)
    for i, color in zip(range(18), COLORS):
        x, y = xy[i]
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return img
