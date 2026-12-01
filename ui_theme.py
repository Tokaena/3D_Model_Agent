"""
ui_theme.py - look and feel for app.py.

  CSS          sci-fi game-menu style: white and silver panels with thin outlines, silver
               pill buttons that light up orange, an orange marker bar on headings, a pale
               sky backdrop, an HP-bar style progress gauge. Only the general style is
               borrowed: no official fonts, art or logos. (The earlier cream-and-brown
               fantasy look is tagged maple-theme-v1.)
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
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@400;500;600;700&display=swap');

/* Built for a light page: dark slate text only ever sits on white or pale-blue panels. */
:root { color-scheme: light; }

/* Backdrop: pale sky with a faint scan-line texture */
html, body, gradio-app, .gradio-container.gradio-container.gradio-container {
  --body-background-fill: transparent;
}
html, body {
  min-height: 100vh;
  background: repeating-linear-gradient(0deg, rgba(255, 255, 255, .22) 0, rgba(255, 255, 255, .22) 1px, transparent 1px, transparent 4px), linear-gradient(180deg, #8ec9f0 0%, #d6ebf8 40%, #f4f8fb 75%, #ffffff 100%) fixed !important;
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
  font-family: 'Exo 2', 'Segoe UI', 'Trebuchet MS', sans-serif !important;

  /* Gradio theme colours, overridden for both light and dark mode */
  --body-text-color: #333a47;
  --body-text-color-subdued: #667085;
  --body-background-fill: transparent;
  --background-fill-primary: #f6f8fb;
  --background-fill-secondary: #e9eef5;
  --block-background-fill: #f6f8fb;
  --block-border-color: #aab2c0;
  --block-border-width: 2px;
  --block-radius: 8px;
  --block-label-background-fill: #dde6f0;
  --block-label-text-color: #333a47;
  --block-title-text-color: #333a47;
  --block-info-text-color: #667085;
  --border-color-primary: #aab2c0;
  --border-color-accent: #f5a02a;
  --color-accent: #f5a02a;
  --color-accent-soft: #fde8c8;
  --input-background-fill: #ffffff;
  --input-background-fill-focus: #ffffff;
  --input-background-fill-hover: #ffffff;
  --input-border-color: #aab2c0;
  --block-label-border-color: #aab2c0;
  --block-title-background-fill: transparent;
  --table-even-background-fill: #f6f8fb;
  --table-odd-background-fill: #e9eef5;
  --table-row-focus: #fde8c8;
  --link-text-color: #c06a00;
  --link-text-color-hover: #8a4a00;
  --link-text-color-visited: #8a5a20;
  --link-text-color-active: #8a4a00;
  --input-border-width: 2px;
  --input-radius: 8px;
  --panel-background-fill: #f6f8fb;
  --slider-color: #f5a02a;
  --button-primary-background-fill: linear-gradient(#ffffff, #d5dae3);
  --button-primary-background-fill-hover: linear-gradient(#fff3df, #f9c77e);
  --button-primary-text-color: #333a47;
  --button-primary-border-color: #9aa3b2;
  --button-secondary-background-fill: linear-gradient(#ffffff, #d5dae3);
  --button-secondary-background-fill-hover: linear-gradient(#fff3df, #f9c77e);
  --button-secondary-text-color: #333a47;
  --button-secondary-border-color: #9aa3b2;
  --shadow-drop: 0 2px 6px rgba(70, 90, 120, .22);
}

/* Title banner: white panel with an orange marker bar */
#app-title {
  background: linear-gradient(#ffffff, #e6ebf2) !important;
  border: 2px solid #aab2c0 !important;
  border-left: 10px solid #f5a02a !important;
  border-radius: 8px !important;
  box-shadow: 0 2px 8px rgba(70, 90, 120, .3) !important;
  padding: 4px 18px !important;
  text-align: center;
}
#app-title, #app-title * {
  color: #333a47 !important;
  margin: 0 !important;
  font-weight: 700 !important;
  letter-spacing: 6px;
  text-transform: uppercase;
}

/* Step frame: one bordered section per pipeline step (Preprocess is step 1) */
#step-preprocess, #step-generate {
  border: 2px solid #aab2c0 !important;
  border-radius: 10px !important;
  background: rgba(255, 255, 255, .55) !important;
  box-shadow: 0 4px 12px rgba(70, 90, 120, .25) !important;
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
  color: #333a47 !important;
  font-weight: 700 !important;
}
#step-body { gap: 12px !important; background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#collapse-btn { flex: 0 0 auto !important; min-width: 110px !important; max-width: 140px !important; }

/* What the step shrinks to: a strip of small result previews */
#mini-preview { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
.mini-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.mini-strip img {
  width: 56px; height: 56px; object-fit: contain;
  background: #7f7f7f; border: 2px solid #aab2c0; border-radius: 8px;
}
.mini-note { font-weight: 500; color: #333a47; }

/* Panels */
.gradio-container .block {
  border: 2px solid #aab2c0 !important;
  border-radius: 8px !important;
  box-shadow: 0 2px 6px rgba(70, 90, 120, .22) !important;
}

/* Drop zone */
#drop-zone {
  border: 2px dashed #aab2c0 !important;
  background: #f6f8fb !important;
}
#drop-zone:hover { background: #e9eef5 !important; }

/* Buttons: chunky, press down when clicked */
.gradio-container button.primary,
.gradio-container button.secondary {
  border: 2px solid #9aa3b2 !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  letter-spacing: .5px;
  box-shadow: 0 2px 4px rgba(70, 90, 120, .35) !important;
  transition: transform .06s ease, filter .12s ease;
}
.gradio-container button.primary,
.gradio-container button.secondary {
  background: linear-gradient(#ffffff, #d5dae3) !important;
  color: #333a47 !important;
}

/* Settings row and the main buttons sit centered, like the preview cards */
#toolbar-row { justify-content: center !important; align-items: flex-end !important; gap: 10px !important; flex-wrap: wrap !important; }
#process-btn, #open-btn { align-self: center !important; }
#process-btn { width: 260px !important; max-width: 100% !important; font-size: 1.1rem !important; }
.gradio-container button.primary:hover,
.gradio-container button.secondary:hover { background: linear-gradient(#fff3df, #f9c77e) !important; border-color: #f5a02a !important; }
.gradio-container button.primary:active,
.gradio-container button.secondary:active { transform: translateY(2px); box-shadow: 0 0 0 rgba(0, 0, 0, 0) !important; }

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
  background: #f6f8fb !important;
  border: 2px solid #aab2c0 !important;
  border-radius: 8px !important;
  box-shadow: 0 2px 6px rgba(70, 90, 120, .22) !important;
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
  background: rgba(255, 255, 255, .92) !important;
  border: 2px solid #aab2c0 !important;
  border-radius: 8px !important;
  box-shadow: 0 3px 8px rgba(70, 90, 120, .25) !important;
  padding: 4px 10px !important;
}
#footer-row > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#footer-row footer { position: static !important; margin: 0 !important; padding: 0 !important; display: flex !important; gap: 8px !important; align-items: center !important; flex-wrap: nowrap !important; white-space: nowrap; font-size: .8rem; color: #333a47 !important; }
#footer-row footer * { color: #333a47 !important; font-size: .8rem !important; }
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
  background: #2a3140;
  border: 2px solid #1c2230;
  border-radius: 10px;
  overflow: hidden;
  box-shadow: inset 0 2px 3px rgba(0, 0, 0, .55);
}
.exp-fill {
  height: 100%;
  background: linear-gradient(#c8f5a0 0%, #7fd957 48%, #4cb533 52%, #6fcf4a 100%);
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
  text-shadow: 0 1px 0 #0f1420, 1px 0 0 #0f1420, -1px 0 0 #0f1420, 0 -1px 0 #0f1420, 0 0 3px #0f1420;
}
.exp-text { text-align: center; font-size: .85rem; font-weight: 500; color: #333a47; }
.exp-done .exp-fill { background: linear-gradient(#bfeeff 0%, #6fd0f5 48%, #3aa8dc 52%, #55bdea 100%); }

/* Step headings: orange marker bar, spaced capitals */
#step-title h4, #step2-title h4 {
  border-left: 5px solid #f5a02a !important;
  padding-left: 10px !important;
  text-transform: uppercase;
  letter-spacing: 2px;
}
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
