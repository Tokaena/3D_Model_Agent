"""
ui_theme.py - look and feel for app.py.

  CSS          cute fantasy-RPG style: cream panels with brown outlines, chunky orange
               buttons, a sky-to-grass backdrop, an EXP-gauge style progress bar. Only the
               general style is borrowed: no official fonts, art or logos.
  TOOLTIPS     hover text for each control, keyed by the component's elem_id.
  OPTION_TIPS  hover text for entries inside the dropdown lists, keyed by their label.
  js()         a small script that attaches those texts as native browser tooltips
               (Gradio has no tooltip option of its own). It re-applies them whenever
               the page redraws, since Gradio rebuilds parts of the page as you work.
  style_args() works out where this Gradio version wants css/js passed (the Blocks
               constructor in Gradio 5, launch() in Gradio 6), so the app runs on either.

If the styling ever fails to load, the app still works, just plainer.
"""

from __future__ import annotations

import inspect
import json

SLOTS = 8  # keep in step with app.MAX_VIEWS

# --------------------------------------------------------------------------- #
# Hover text
# --------------------------------------------------------------------------- #

TOOLTIPS: dict[str, str] = {
    "drop-zone": "Drop photos of ONE character here (front, side, back...), or click to pick files. Up to 8.",
    "add-btn": "Add more photos of the same character.",
    "clear-btn": "Remove all photos and start over.",
    "collapse-btn": "Shrink this step to a strip of previews, or open it up again.",
    "mini-preview": "Previews of the latest results.",
    "process-btn": "Process every photo with its own settings and size the views to the same character height.",
    "next-btn": "Done here: minimize this step and go on to the next one.",
    "quit-btn": "Stop Meshsmith. The program ends; you can close this tab afterwards.",
    "open-btn": "Open the folder with the saved results.",
    "progress": (
        "Time so far, and the estimated total. The estimate sharpens as the run goes and "
        "learns from previous runs."
    ),
}
for _i in range(SLOTS):
    TOOLTIPS[f"angle-{_i}"] = (
        "Camera angle this photo was taken from. 'Left' means you see the character's left "
        "side. Used to order the views and to warn about a missing front."
    )
    TOOLTIPS[f"remove-{_i}"] = "Remove this photo."
    TOOLTIPS[f"model-{_i}"] = (
        "Background removal model for this photo. General suits most art. Anime is for drawn "
        "or cartoon characters. Quality gives the cleanest edges but is slower. A model "
        "downloads (about 170 MB) the first time it is used."
    )
    TOOLTIPS[f"res-{_i}"] = "Width and height of this photo's result, in pixels. 512 suits most image-to-3D models."
    TOOLTIPS[f"fill-{_i}"] = (
        "How much of this photo's RESULT the character takes up; the rest is empty margin. "
        "It has nothing to do with how the photo was framed. If you give photos different "
        "values, the one with the lowest value gets a proportionally smaller character. "
        "85% suits most 3D models."
    )
    TOOLTIPS[f"proc-{_i}"] = (
        "Process only this photo, with its own settings. The other photos keep their results "
        "(their size is re-matched to this one). Handy for redoing a single photo."
    )
    TOOLTIPS[f"result-{_i}"] = "Result: cut out and framed, on the gray background the 3D model will see."
    TOOLTIPS[f"badge-{_i}"] = (
        "Percent of the original photo the character fills. "
        "cropped: the character touches the photo's edge, so part of it may be cut off. "
        "low-res: the photo was enlarged a lot, so the result will look soft."
    )

# Shown when hovering an entry inside an open dropdown list. Keyed by the visible label.
OPTION_TIPS: dict[str, str] = {
    "Front": "The camera faces the character's front.",
    "Left": "The camera sees the character's left side.",
    "Back": "The camera sees the character's back.",
    "Right": "The camera sees the character's right side.",
    "Top": "The camera looks down from above.",
    "Unknown": "Not sure. Views with a known angle are ordered and checked; unknown ones go last.",
    "General": "Works for most art styles. Recommended.",
    "Anime": "For drawn, cartoon or anime characters.",
    "Quality": "Cleanest edges, but slower. Downloads a larger model the first time.",
    "512 px": "Suits most image-to-3D models.",
}


def js() -> str:
    """The page-load script (a single function expression, as Gradio expects)."""
    return """() => {
  const tips = %s;
  const optionTips = %s;
  // The look is built for a light page. Gradio switches to dark colours when the computer is
  // in dark mode, which would put our brown text on dark backgrounds, so keep it light.
  const forceLight = () => {
    // only touch the class when it is there: remove() on a missing class still fires a mutation, which would loop forever
    for (const el of [document.body, document.documentElement]) {
      if (el.classList.contains('dark')) el.classList.remove('dark');
    }
  };
  forceLight();
  new MutationObserver(forceLight).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  new MutationObserver(forceLight).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  // Gradio's footer (Use via API, Built with Gradio, Settings...) sits at the page bottom;
  // move it into our top-right bar next to Quit. If it is not found, it just stays put.
  const moveFooter = () => {
    const bar = document.getElementById('footer-row');
    const foot = document.querySelector('footer');
    if (bar && foot && foot.parentElement !== bar) bar.appendChild(foot);
  };

  const apply = () => {
    moveFooter();
    for (const [id, text] of Object.entries(tips)) {
      const el = document.getElementById(id);
      if (el && el.title !== text) el.title = text;
    }
    document.querySelectorAll('[role="option"], ul.options li').forEach((li) => {
      const text = optionTips[(li.textContent || '').trim()];
      if (text && li.title !== text) li.title = text;
    });
  };
  let queued = false;
  const schedule = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; apply(); });
  };
  apply();
  new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true });
}""" % (json.dumps(TOOLTIPS), json.dumps(OPTION_TIPS))


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&display=swap');

/* Built for a light page: brown text only ever sits on cream or sky, never on dark. */
:root { color-scheme: light; }

/* Backdrop: sky fading into grass */
html, body, gradio-app, .gradio-container.gradio-container.gradio-container {
  --body-background-fill: transparent;
}
html, body {
  min-height: 100vh;
  background: linear-gradient(180deg, #7cc8ff 0%, #bfe6ff 45%, #dff5b8 80%, #a5d760 100%) fixed !important;
}
/* Gradio paints its own page colour on these wrappers, which would hide the backdrop */
gradio-app, gradio-app > div, main, .app, .main, .wrap.app {
  background: transparent !important;
}

/* The app column: narrower, centered, with breathing room on both sides */
.gradio-container.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 20px 28px 48px !important;
  background: transparent !important;
  font-family: 'Fredoka', 'Baloo 2', 'Trebuchet MS', 'Segoe UI', sans-serif !important;

  /* Gradio theme colours, overridden for both light and dark mode */
  --body-text-color: #4a2c0f;
  --body-text-color-subdued: #7a5230;
  --body-background-fill: transparent;
  --background-fill-primary: #fff6dc;
  --background-fill-secondary: #ffeab8;
  --block-background-fill: #fff6dc;
  --block-border-color: #7a4b1e;
  --block-border-width: 2px;
  --block-radius: 12px;
  --block-label-background-fill: #ffd27a;
  --block-label-text-color: #4a2c0f;
  --block-title-text-color: #4a2c0f;
  --block-info-text-color: #7a5230;
  --border-color-primary: #7a4b1e;
  --border-color-accent: #ff9a1f;
  --color-accent: #ff9a1f;
  --color-accent-soft: #ffe3b0;
  --input-background-fill: #fffdf5;
  --input-background-fill-focus: #fffdf5;
  --input-background-fill-hover: #fffdf5;
  --input-border-color: #7a4b1e;
  --block-label-border-color: #7a4b1e;
  --block-title-background-fill: transparent;
  --table-even-background-fill: #fff6dc;
  --table-odd-background-fill: #ffeab8;
  --table-row-focus: #ffe3b0;
  --link-text-color: #b35a00;
  --link-text-color-hover: #7a3c00;
  --link-text-color-visited: #8a4a10;
  --link-text-color-active: #7a3c00;
  --input-border-width: 2px;
  --input-radius: 8px;
  --panel-background-fill: #fff6dc;
  --slider-color: #ff9a1f;
  --button-primary-background-fill: linear-gradient(#d9710f, #b84a06);
  --button-primary-background-fill-hover: linear-gradient(#e6801e, #c85a10);
  --button-primary-text-color: #ffffff;
  --button-primary-border-color: #7a4b1e;
  --button-secondary-background-fill: linear-gradient(#d9710f, #b84a06);
  --button-secondary-background-fill-hover: linear-gradient(#e6801e, #c85a10);
  --button-secondary-text-color: #ffffff;
  --button-secondary-border-color: #7a4b1e;
  --shadow-drop: 0 2px 0 #c89b5c;
}

/* Title banner */
#app-title {
  background: linear-gradient(#d9710f, #b84a06) !important;
  border: 3px solid #7a4b1e !important;
  border-radius: 14px !important;
  box-shadow: 0 4px 0 #b8691a !important;
  padding: 4px 18px !important;
  text-align: center;
}
#app-title, #app-title * {
  color: #ffffff !important;
  text-shadow: -1px -1px 0 #7a4b1e, 1px -1px 0 #7a4b1e, -1px 1px 0 #7a4b1e, 1px 1px 0 #7a4b1e;
  margin: 0 !important;
  font-weight: 700 !important;
  letter-spacing: .5px;
  text-shadow: -1px -1px 0 #7a4b1e, 1px -1px 0 #7a4b1e, -1px 1px 0 #7a4b1e, 1px 1px 0 #7a4b1e, 0 2px 0 #7a4b1e;
}

/* Step frame: one bordered section per pipeline step (Preprocess is step 1) */
#step-preprocess, #step-generate {
  border: 3px solid #7a4b1e !important;
  border-radius: 18px !important;
  background: rgba(255, 246, 220, .6) !important;
  box-shadow: 0 4px 0 #c89b5c !important;
  padding: 12px 18px 18px !important;
  gap: 10px !important;
}
#step-header { align-items: center !important; justify-content: space-between !important; flex-wrap: nowrap !important; }
#step-title, #step-title *, #step2-title, #step2-title * {
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #4a2c0f !important;
  font-weight: 700 !important;
}
#step-body { gap: 12px !important; background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#collapse-btn { flex: 0 0 auto !important; min-width: 110px !important; max-width: 140px !important; }

/* What the step shrinks to: a strip of small result previews */
#mini-preview { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
.mini-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.mini-strip img {
  width: 56px; height: 56px; object-fit: contain;
  background: #7f7f7f; border: 2px solid #7a4b1e; border-radius: 8px;
}
.mini-note { font-weight: 500; color: #4a2c0f; }

/* Panels */
.gradio-container .block {
  border: 2px solid #7a4b1e !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 0 #c89b5c !important;
}

/* Drop zone */
#drop-zone {
  border: 3px dashed #7a4b1e !important;
  background: #fff6dc !important;
}
#drop-zone:hover { background: #ffeab8 !important; }

/* Buttons: chunky, press down when clicked */
.gradio-container button.primary,
.gradio-container button.secondary {
  border: 3px solid #7a4b1e !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  box-shadow: 0 3px 0 #b8691a !important;
  transition: transform .06s ease, filter .12s ease;
}
.gradio-container button.primary,
.gradio-container button.secondary {
  background: linear-gradient(#d9710f, #b84a06) !important;
  color: #fff !important;
  text-shadow: -1px -1px 0 #7a4b1e, 1px -1px 0 #7a4b1e, -1px 1px 0 #7a4b1e, 1px 1px 0 #7a4b1e;
}

/* Settings row and the main buttons sit centered, like the preview cards */
#toolbar-row { justify-content: center !important; align-items: flex-end !important; gap: 10px !important; flex-wrap: wrap !important; }
#process-btn, #open-btn { align-self: center !important; }
#process-btn { width: 260px !important; max-width: 100% !important; font-size: 1.1rem !important; }
.gradio-container button.primary:hover,
.gradio-container button.secondary:hover { filter: brightness(1.06); }
.gradio-container button.primary:active,
.gradio-container button.secondary:active { transform: translateY(2px); box-shadow: 0 1px 0 #b8691a !important; }

/* Preview row: fixed-width cards that hug their image, centered, wrapping if needed */
#slots-row { gap: 14px !important; justify-content: center !important; flex-wrap: wrap !important; }
.slot-col {
  flex: 0 0 240px !important;
  width: 240px !important;
  min-width: 240px !important;
  max-width: 240px !important;
  gap: 6px !important;
}
.slot-col img { object-fit: contain !important; }
/* Filename and remove button always share one row */
.name-row { display: flex !important; flex-wrap: nowrap !important; align-items: center !important; gap: 6px !important; }
.name-row > * { min-width: 0 !important; }
.slot-name { flex: 1 1 auto !important; min-width: 0 !important; }
.slot-name p {
  margin: 0 !important;
  font-weight: 600;
  font-size: .8rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
/* Small remove button, so the filename gets the room */
.slot-col button[id^="remove-"] { flex: 0 0 30px !important; width: 30px !important; min-width: 30px !important; max-width: 30px !important; padding: 2px 0 !important; }
.slot-settings { gap: 6px !important; flex-direction: column !important; flex-wrap: nowrap !important; }
.slot-settings > * { min-width: 0 !important; width: 100% !important; flex: 0 0 auto !important; }
/* Model, Resolution and Output fill share one frame */
.slot-settings {
  background: #fff6dc !important;
  border: 2px solid #7a4b1e !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 0 #c89b5c !important;
  padding: 6px 8px !important;
}
/* The dropdowns keep the normal look (same as the Angle dropdown); only the slider is flattened into the frame */
/* The labels and the fill slider sit directly in the frame, with no boxes of their own */
.slot-settings .setting-label, .slot-settings .setting-label *,
.slot-settings .fill-slider, .slot-settings .fill-slider.block, .slot-settings .fill-slider .block,
.slot-settings .fill-slider .form, .slot-settings [id^="fill-"], .slot-settings [id^="fill-"] .block,
.slot-settings .setting-row, .slot-settings > .form {
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
}
.slot-settings input { min-width: 0 !important; font-size: .9rem !important; text-overflow: clip !important; }
.slot-settings .block { padding: 4px !important; }
/* "Model [ dropdown ]" rows: label on the left, dropdown filling the rest, right-aligned */
.setting-row { display: flex !important; flex-wrap: nowrap !important; align-items: center !important; gap: 8px !important; }
.setting-row > * { min-width: 0 !important; }
.setting-label { flex: 0 0 82px !important; width: 82px !important; }
.setting-label p { margin: 0 !important; font-weight: 600; font-size: .85rem; white-space: nowrap; }
.setting-row > :last-child { flex: 1 1 auto !important; width: auto !important; }
.slot-col button[id^="proc-"] { width: 100% !important; }
#next-btn { align-self: center !important; }

/* Top-right bar: Quit plus Gradio's own footer links (moved here by the script) */
.gradio-container.gradio-container { padding-top: 56px !important; }
#footer-row {
  position: fixed !important;
  margin: 0 !important;
  top: 8px;
  right: 14px;
  z-index: 1000;
  width: auto !important;
  max-width: calc(100vw - 28px);
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 10px !important;
  background: rgba(255, 246, 220, .92) !important;
  border: 3px solid #7a4b1e !important;
  border-radius: 14px !important;
  box-shadow: 0 3px 0 #c89b5c !important;
  padding: 4px 10px !important;
}
#footer-row > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#footer-row footer { position: static !important; margin: 0 !important; padding: 0 !important; display: flex !important; gap: 8px !important; align-items: center !important; flex-wrap: nowrap !important; white-space: nowrap; font-size: .8rem; color: #4a2c0f !important; }
#footer-row footer * { color: #4a2c0f !important; font-size: .8rem !important; }
#footer-row #quit-btn { margin: 0 !important; }
#quit-note, #quit-note p { margin: 0 !important; padding: 0 !important; background: transparent !important; border: none !important; box-shadow: none !important; font-weight: 600; white-space: nowrap; }
#next-btn { width: 200px !important; max-width: 100% !important; }
.slot-badge p { margin: 0 !important; text-align: center; font-weight: 600; font-size: .85rem; }

/* Progress: an EXP-gauge */
#progress {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.exp-wrap { display: flex; flex-direction: column; gap: 4px; max-width: 520px; margin: 0 auto; }
.exp-bar {
  position: relative;
  height: 18px;
  background: #2b1a0a;
  border: 2px solid #4a2c0f;
  border-radius: 10px;
  overflow: hidden;
  box-shadow: inset 0 2px 3px rgba(0, 0, 0, .55);
}
.exp-fill {
  height: 100%;
  background: linear-gradient(#ffe896 0%, #ffc233 48%, #ff9a1f 52%, #ffb43a 100%);
  border-radius: 8px;
  transition: width .25s linear;
}
.exp-pct {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: .72rem;
  font-weight: 700;
  color: #fff;
  /* Light text on the dark track, outlined near-black so it also reads over the bright fill */
  text-shadow: 0 1px 0 #1d1006, 1px 0 0 #1d1006, -1px 0 0 #1d1006, 0 -1px 0 #1d1006, 0 0 3px #1d1006;
}
.exp-text { text-align: center; font-size: .85rem; font-weight: 500; color: #4a2c0f; }
.exp-done .exp-fill { background: linear-gradient(#d6f58f 0%, #8fd14f 48%, #5bb02a 52%, #7ccc3a 100%); }
"""


def style_args(blocks_cls) -> tuple[dict, dict]:
    """Where this Gradio version wants css/js: (Blocks constructor kwargs, launch kwargs).

    Gradio 5 takes them in gr.Blocks(...); Gradio 6 moved them to launch(). Anything the
    installed version accepts nowhere is dropped, which leaves the app working but plainer.
    """
    try:
        init_params = inspect.signature(blocks_cls.__init__).parameters
    except (TypeError, ValueError):
        init_params = {}
    try:
        launch_params = inspect.signature(blocks_cls.launch).parameters
    except (TypeError, ValueError, AttributeError):
        launch_params = {}

    ctor: dict = {}
    launch: dict = {}
    for key, value in (("css", CSS), ("js", js())):
        if key in init_params:
            ctor[key] = value
        elif key in launch_params:
            launch[key] = value
    return ctor, launch
