"""
ui_theme.py - look and feel for app.py.

  CSS          sci-fi game-menu style: square white-to-pale-blue panels with thin outlines, gold
               bar buttons, centered window-style headings, a flat cornflower-blue
               backdrop, a slanted HP-bar style progress gauge. Only the general style is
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
    "img-toggle": "Open or close the optional step that makes the character images from a text description.",
    "img-load": "Reload a run you made earlier: its candidates, picks and scores.",
    "img-btn": "Make candidate images from your description. The first run downloads about 10 GB of models.",
    "img-gallery": "Click an image to pick it, click it again to unpick it.",
    "img-views": "Make a set of views for every picked image, then score how well each set agrees with itself.",
    "img-sheets": "Each set: the source image first, then its generated views. The score only sorts them; judge by eye.",
    "img-send": "Add the chosen set to Step 1: the source image (labeled Front) and its views.",
    "quit-btn": "Stop Meshsmith. The program ends; you can close this tab afterwards.",
    "open-btn": "Open the folder with the saved results.",
    "gen-backend": (
        "Which 3D model builds the mesh. The multi-view one uses your front, left and back "
        "photos and gives much better geometry. The single-view one only looks at the front "
        "photo and guesses the rest."
    ),
    "gen-quality": (
        "How fine the surface is. Draft is quick and uses the least GPU memory; High takes "
        "longer and may run out of memory on a 16 GB card. Start with Draft."
    ),
    "gen-seed": "Starting number for the random part of the generation. Same photos + same seed = same mesh. Change it to get a different variation.",
    "gen-btn": "Build a raw 3D mesh from the processed views. The first run loads the model, which takes longer.",
    "gen-progress": "Time so far, and the estimated total. The estimate learns from previous runs.",
    "gen-preview-img": "Four shaded views of the generated mesh, turned 90 degrees each. Quick check of the shape from every side.",
    "gen-preview": "The generated mesh. Drag to rotate, scroll to zoom. This is the raw result; it is cleaned up for printing in a later step.",
    "gen-open": "Open the folder with the saved mesh files (GLB and STL).",
    "gen-inputs": "The processed views from step 1 that are used here.",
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


THEMES = ("maple", "sao")
DEFAULT_THEME = "maple"


def resolve_theme(name=None) -> str:
    """Normalise a theme name; unknown or empty values fall back to the default (Maple)."""
    name = (name or "").strip().lower()
    return name if name in THEMES else DEFAULT_THEME


def js(theme: str = DEFAULT_THEME) -> str:
    """The page-load script (a single function expression, as Gradio expects)."""
    return """() => {
  const tips = %s;
  const optionTips = %s;
  const theme = %s;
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
  const icons = {
    api: '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M14 5l-4 14"/>',
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18"/>',
    gear: '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="7"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    dot: '<circle cx="12" cy="12" r="2"/>'
  };
  // Turn each footer link into a round icon button; the old text becomes its hover tip.
  const iconify = (el) => {
    if (el.dataset.sao) return;
    const label = (el.textContent || '').trim();
    const low = label.toLowerCase();
    const kind = low.includes('api') ? 'api' : low.includes('setting') ? 'gear'
      : low.includes('history') ? 'clock' : low.includes('gradio') ? 'globe' : 'dot';
    el.dataset.sao = '1';
    if (label) el.title = label;
    el.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">' + icons[kind] + '</svg>';
  };
  const moveFooter = () => {
    const bar = document.getElementById('footer-row');
    const foot = document.querySelector('footer');
    if (bar && foot && foot.parentElement !== bar) bar.appendChild(foot);
    if (bar && foot && theme === 'sao') foot.querySelectorAll('button, a').forEach(iconify);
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
}""" % (json.dumps(TOOLTIPS), json.dumps(OPTION_TIPS), json.dumps(resolve_theme(theme)))


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

_CSS_MAPLE = """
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
#step-images, #step-preprocess, #step-generate {
  border: 3px solid #7a4b1e !important;
  border-radius: 18px !important;
  background: rgba(255, 246, 220, .6) !important;
  box-shadow: 0 4px 0 #c89b5c !important;
  padding: 12px 18px 18px !important;
  gap: 10px !important;
}
#step-header, #step0-header { align-items: center !important; justify-content: space-between !important; flex-wrap: nowrap !important; }
#step-title, #step-title *, #step2-title, #step2-title *, #step0-title, #step0-title * {
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #4a2c0f !important;
  font-weight: 700 !important;
}
#step-body, #step0-body { gap: 12px !important; background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#img-toggle, #collapse-btn { flex: 0 0 auto !important; min-width: 110px !important; max-width: 140px !important; }

/* What the step shrinks to: a strip of small result previews */
#mini-preview, #gen-inputs, #gen-status, #gen-info { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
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
#process-btn, #open-btn, #gen-btn, #gen-open { align-self: center !important; }
#process-btn, #gen-btn { width: 260px !important; max-width: 100% !important; font-size: 1.1rem !important; }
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

/* Step 2: settings row and preview */
#gen-settings { gap: 10px !important; flex-wrap: wrap !important; align-items: flex-end !important; }
#gen-preview { max-width: 640px; margin: 0 auto; width: 100%; }
#gen-preview-img { width: 100%; }

/* Progress: an EXP-gauge */
#progress, #gen-progress {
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

_CSS_SAO = """
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@400;500;600;700&display=swap');

/* Built for a light page: dark slate text only ever sits on white or pale-blue panels. */
:root { color-scheme: light; }

/* Backdrop: flat cornflower blue */
html, body, gradio-app, .gradio-container.gradio-container.gradio-container {
  --body-background-fill: transparent;
}
html, body {
  min-height: 100vh;
  background: linear-gradient(180deg, #92c8ff 0%, #86bffb 100%) fixed !important;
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
  --block-background-fill: #f3f7fd;
  --block-border-color: #c5d3e6;
  --block-border-width: 1px;
  --block-radius: 2px;
  --block-label-background-fill: #dde6f0;
  --block-label-text-color: #333a47;
  --block-title-text-color: #333a47;
  --block-info-text-color: #667085;
  --border-color-primary: #c5d3e6;
  --border-color-accent: #eeae22;
  --color-accent: #eeae22;
  --color-accent-soft: #fde8c8;
  --input-background-fill: #ffffff;
  --input-background-fill-focus: #ffffff;
  --input-background-fill-hover: #ffffff;
  --input-border-color: #c5d3e6;
  --block-label-border-color: #c5d3e6;
  --block-title-background-fill: transparent;
  --table-even-background-fill: #f6f8fb;
  --table-odd-background-fill: #e9eef5;
  --table-row-focus: #fde8c8;
  --link-text-color: #c06a00;
  --link-text-color-hover: #8a4a00;
  --link-text-color-visited: #8a5a20;
  --link-text-color-active: #8a4a00;
  --input-border-width: 1px;
  --input-radius: 2px;
  --panel-background-fill: #f6f8fb;
  --slider-color: #eeae22;
  --button-primary-background-fill: linear-gradient(#f9cf5a, #eeae22);
  --button-primary-background-fill-hover: linear-gradient(#ffe595, #f6c43c);
  --button-primary-text-color: #3b3424;
  --button-primary-border-color: #c58f12;
  --button-secondary-background-fill: linear-gradient(#f9cf5a, #eeae22);
  --button-secondary-background-fill-hover: linear-gradient(#ffe595, #f6c43c);
  --button-secondary-text-color: #3b3424;
  --button-secondary-border-color: #c58f12;
  --shadow-drop: 0 2px 6px rgba(30, 70, 130, .3);
}

/* Title: large lettering on the blue, with a pale bar under it */
#app-title {
  background: transparent !important;
  border: none !important;
  border-bottom: 10px solid rgba(255, 255, 255, .7) !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  padding: 0 0 6px !important;
  text-align: left;
}
#app-title, #app-title * {
  color: #1f3a5f !important;
  margin: 0 !important;
  font-weight: 700 !important;
  letter-spacing: 4px;
  text-transform: uppercase;
  font-size: 1.9rem !important;
  text-shadow: 0 1px 0 rgba(255, 255, 255, .8);
}

/* Step frame: one bordered section per pipeline step (Preprocess is step 1) */
#step-images, #step-preprocess, #step-generate {
  border: 1px solid #c5d3e6 !important;
  border-radius: 0 !important;
  background: linear-gradient(#ffffff, #e9f1fb) !important;
  box-shadow: 0 3px 10px rgba(30, 70, 130, .4) !important;
  padding: 10px 18px 18px !important;
  gap: 10px !important;
}
#step-header, #step0-header { align-items: center !important; justify-content: space-between !important; flex-wrap: nowrap !important; border-bottom: 1px solid #8e9aab !important; padding-bottom: 6px !important; }
#step-title, #step2-title, #step0-title { flex: 1 1 auto !important; text-align: center !important; }
#step-title, #step-title *, #step2-title, #step2-title *, #step0-title, #step0-title * {
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #333a47 !important;
  font-weight: 700 !important;
}
#step-body, #step0-body { gap: 12px !important; background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#collapse-btn { flex: 0 0 auto !important; min-width: 110px !important; max-width: 140px !important; }

/* What the step shrinks to: a strip of small result previews */
#mini-preview, #gen-inputs, #gen-status, #gen-info { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
.mini-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.mini-strip img {
  width: 56px; height: 56px; object-fit: contain;
  background: #7f7f7f; border: 1px solid #c5d3e6; border-radius: 0;
}
.mini-note { font-weight: 500; color: #333a47; }

/* Panels */
.gradio-container .block {
  background: linear-gradient(#ffffff, #eef4fb) !important;
  border: 1px solid #c5d3e6 !important;
  border-radius: 0 !important;
  box-shadow: 0 2px 6px rgba(30, 70, 130, .3) !important;
}

/* Drop zone */
#drop-zone {
  border: 2px dashed #5b93d6 !important;
  background: #f6f8fb !important;
}
#drop-zone:hover { background: #e9eef5 !important; }

/* Buttons: flat gold bars with square corners, brighter on hover */
.gradio-container button.primary,
.gradio-container button.secondary {
  background: linear-gradient(#f9cf5a, #eeae22) !important;
  color: #3b3424 !important;
  border: 1px solid #c58f12 !important;
  border-radius: 2px !important;
  font-weight: 700 !important;
  letter-spacing: .5px;
  box-shadow: 0 2px 5px rgba(30, 70, 130, .4) !important;
  transition: transform .06s ease, filter .12s ease;
}

/* Settings row and the main buttons sit centered, like the preview cards */
#toolbar-row { justify-content: center !important; align-items: flex-end !important; gap: 10px !important; flex-wrap: wrap !important; }
#process-btn, #open-btn, #gen-btn, #gen-open { align-self: center !important; }
#process-btn, #gen-btn { width: 260px !important; max-width: 100% !important; font-size: 1.1rem !important; }
.gradio-container button.primary:hover,
.gradio-container button.secondary:hover { background: linear-gradient(#ffe595, #f6c43c) !important; }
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
/* Filename: centered above the photo, with a rule under it (like a window title; no box of its own) */
.gradio-container .slot-col .slot-name {
  background: transparent !important;
  border: none !important;
  border-bottom: 1px solid #8e9aab !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  padding: 0 0 4px !important;
  min-width: 0 !important;
}
.slot-name p {
  margin: 0 !important;
  text-align: center;
  font-weight: 600;
  font-size: .9rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.slot-settings { gap: 6px !important; flex-direction: column !important; flex-wrap: nowrap !important; }
.slot-settings > * { min-width: 0 !important; width: 100% !important; flex: 0 0 auto !important; }
/* Model, Resolution and Output fill share one frame */
.slot-settings {
  background: #f6f8fb !important;
  border: 1px solid #c5d3e6 !important;
  border-radius: 0 !important;
  box-shadow: 0 2px 6px rgba(30, 70, 130, .3) !important;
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
  border: 1px solid #c5d3e6 !important;
  border-radius: 0 !important;
  box-shadow: 0 3px 8px rgba(30, 70, 130, .35) !important;
  padding: 4px 10px !important;
}
#footer-row > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#footer-row footer { position: static !important; margin: 0 !important; padding: 0 !important; display: flex !important; gap: 8px !important; align-items: center !important; flex-wrap: nowrap !important; white-space: nowrap; font-size: .8rem; color: #333a47 !important; }
#footer-row footer * { color: #333a47 !important; font-size: .8rem !important; }
#footer-row #quit-btn { margin: 0 !important; }
#quit-note, #quit-note p { margin: 0 !important; padding: 0 !important; background: transparent !important; border: none !important; box-shadow: none !important; font-weight: 600; white-space: nowrap; }
#next-btn { width: 200px !important; max-width: 100% !important; }
.slot-badge p { margin: 0 !important; text-align: center; font-weight: 600; font-size: .85rem; }

/* Step 2: settings row and preview */
#gen-settings { gap: 10px !important; flex-wrap: wrap !important; align-items: flex-end !important; }
#gen-preview { max-width: 640px; margin: 0 auto; width: 100%; }
#gen-preview-img { width: 100%; }

/* Progress: an EXP-gauge */
#progress, #gen-progress {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.exp-wrap { display: flex; flex-direction: column; gap: 4px; max-width: 520px; margin: 0 auto; }
.exp-bar {
  position: relative;
  height: 18px;
  background: #cfdbea;
  border: 1px solid #7d8da5;
  border-radius: 0;
  overflow: hidden;
  clip-path: polygon(0 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
  box-shadow: inset 0 2px 3px rgba(40, 70, 110, .35);
}
.exp-fill {
  height: 100%;
  background: linear-gradient(#c8f5a0 0%, #7fd957 48%, #4cb533 52%, #6fcf4a 100%);
  border-radius: 0;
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
  color: #23364f;
  text-shadow: 0 0 3px rgba(255, 255, 255, .9);
}
.exp-text { text-align: center; font-size: .85rem; font-weight: 500; color: #333a47; }
.exp-done .exp-fill { background: linear-gradient(#bfeeff 0%, #6fd0f5 48%, #3aa8dc 52%, #55bdea 100%); }

/* Step headings: centered, spaced capitals, like a window title */
#step-title h4, #step2-title h4, #step0-title h4 { text-align: center !important; text-transform: uppercase; letter-spacing: 3px; }
#step2-title, #step0-title { border-bottom: 1px solid #8e9aab !important; padding-bottom: 6px !important; }

/* ---- Round icon buttons --------------------------------------------------------------
   Blue O = process this photo, red X = remove it (bottom of each card); gold circles in the
   top-right corner for Quit and Gradio's own links. Their text is hidden; the icons are drawn
   here, and the hover tips carry the names. */
.slot-actions {
  display: flex !important;
  flex-wrap: nowrap !important;
  justify-content: center !important;
  gap: 28px !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 6px 0 2px !important;
}
.gradio-container .slot-col button[id^="proc-"],
.gradio-container .slot-col button[id^="remove-"],
.gradio-container #footer-row #quit-btn,
#footer-row footer button, #footer-row footer a {
  box-sizing: border-box !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  flex: 0 0 38px !important;
  width: 38px !important;
  min-width: 38px !important;
  max-width: 38px !important;
  height: 38px !important;
  padding: 0 !important;
  margin: 0 !important;
  border: 2px solid #ffffff !important;
  border-radius: 50% !important;
  font-size: 0 !important;
  line-height: 0 !important;
  color: transparent !important;
  text-shadow: none !important;
  letter-spacing: 0 !important;
  text-decoration: none !important;
  box-shadow: 0 0 0 3px rgba(255, 255, 255, .5), 0 2px 6px rgba(30, 70, 130, .45) !important;
}
.gradio-container .slot-col button[id^="proc-"] {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3'%3E%3Ccircle cx='12' cy='12' r='6.5'/%3E%3C/svg%3E") center / 22px 22px no-repeat, linear-gradient(#5b9bf0, #2f6fc4) !important;
}
.gradio-container .slot-col button[id^="proc-"]:hover {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3'%3E%3Ccircle cx='12' cy='12' r='6.5'/%3E%3C/svg%3E") center / 22px 22px no-repeat, linear-gradient(#7db3f7, #4a88dd) !important;
}
.gradio-container .slot-col button[id^="remove-"] {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3.2' stroke-linecap='round'%3E%3Cpath d='M7 7l10 10M17 7L7 17'/%3E%3C/svg%3E") center / 22px 22px no-repeat, linear-gradient(#ee6377, #cc3d52) !important;
}
.gradio-container .slot-col button[id^="remove-"]:hover {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3.2' stroke-linecap='round'%3E%3Cpath d='M7 7l10 10M17 7L7 17'/%3E%3C/svg%3E") center / 22px 22px no-repeat, linear-gradient(#f58595, #dd5266) !important;
}
.gradio-container #footer-row #quit-btn {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.4' stroke-linecap='round'%3E%3Cpath d='M12 3v8M7.5 6.5a7 7 0 1 0 9 0'/%3E%3C/svg%3E") center / 22px 22px no-repeat, radial-gradient(circle at 50% 30%, #fbd465, #e9a91c) !important;
}
#footer-row footer button, #footer-row footer a {
  background: radial-gradient(circle at 50% 30%, #fbd465, #e9a91c) !important;
  cursor: pointer;
}
#footer-row footer svg { width: 20px; height: 20px; flex: 0 0 auto; }
#footer-row footer > :not(button):not(a) { display: none !important; }
/* The corner buttons float on the blue, with no bar behind them */
#footer-row {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  gap: 12px !important;
}

/* Progress gauge: a slanted bar whose lower right half is cut away; the percentage sits in the cut-out */
.exp-wrap { gap: 2px !important; }
.exp-gauge {
  position: relative;
  height: 26px;
  filter: drop-shadow(0 0 1px #5d6f8a);
}
.exp-bar {
  position: absolute;
  inset: 0;
  height: auto;
  border: none;
  background: #cfdbea;
  overflow: hidden;
  clip-path: polygon(0 0, 100% 0, calc(100% - 6px) 50%, calc(100% - 92px) 50%, calc(100% - 100px) 100%, 0 100%);
  box-shadow: none;
}
.exp-tab {
  position: absolute;
  right: 0;
  bottom: 0;
  width: 100px;
  height: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(#e9f0f9, #d2deec);
  clip-path: polygon(8px 0, calc(100% - 6px) 0, calc(100% - 12px) 100%, 0 100%);
}
.exp-tab .exp-pct { position: static; font-size: .7rem; line-height: 13px; padding-right: 4px; }
"""

_CSS = {"maple": _CSS_MAPLE, "sao": _CSS_SAO}
CSS = _CSS_MAPLE  # default look, kept for callers that want a single stylesheet


def style_args(blocks_cls, theme: str = DEFAULT_THEME) -> tuple[dict, dict]:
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
    for key, value in (("css", _CSS[resolve_theme(theme)]), ("js", js(theme))):
        if key in init_params:
            ctor[key] = value
        elif key in launch_params:
            launch[key] = value
    return ctor, launch
