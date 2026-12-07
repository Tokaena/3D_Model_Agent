# Project Context: Image-to-3D-Printable Figurine Agent

## Goal
Build a Python pipeline, orchestrated by a Claude-powered agent, that turns images of a character into a 3D-printable figurine file (STL/3MF). Later, extend it to terrain and landscapes.

## Scope
- Object type: figurines (organic character shapes), 10-30 cm tall
- Input: either a single image or multiple view images (front/side/back) of one character, simple background
- Output: watertight, printable STL/3MF with a flat base, scaled to a target size
- Later: terrain/landscapes, generated from a heightmap or elevation data (separate module, not image-to-3D)

## Status
Development environment is working. `preprocess.py` is written and the user confirmed it works well on 3 real images (2026-11-28). `app.py` (Gradio UI for the preprocessing step) is written but has NOT been run with real Gradio yet: Gradio was not installable in Claude's sandbox, so the UI wiring was only tested against a stub. 2026-12-02: step 2 (mesh generation) is written, `generate.py` plus the Step 2 panel in `app.py` (replaces the placeholder shown after Next). Tested only with stand-ins (no torch, no Hunyuan3D, no Gradio in Claude's sandbox); it has NOT run on the user's machine. No repair/scaling code yet. 2026-12-06: an optional Step 0 (text to character images, shown above Preprocess) was added; see its section below. Also not run on the user's machine yet.

### generate.py + Step 2 panel (2026-12-02, not yet run for real)
- Choice: Hunyuan3D 2.x shape generation only (no texturing, which suits FDM and avoids its CUDA-only C++ texture extensions). Backends in `generate.BACKENDS`: `hunyuan-mv` (Hunyuan3D-2mv, uses the front/left/back views; default) and `hunyuan-mini` (Hunyuan3D-2mini, single front view). Both load with `Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo, subfolder=..., use_safetensors=True, device="cuda")` (on AMD ROCm builds PyTorch calls the GPU "cuda"). Right and top views are not accepted by the multi-view model and are ignored with a note.
- Input: the newest step-1 run folder (`outputs/prep/<run>/*_rgba.png`; the angle is read from the filename, e.g. `01_front_hero_rgba.png`). RGBA images go straight in, so the model's own background removal is skipped.
- Output: `outputs/mesh/<timestamp>/mesh.glb` (for the viewer), `mesh.stl`, `info.json` (faces, watertight, extent in model units, backend, quality, seed). This is a RAW mesh: not scaled, not flattened, not checked for printability (that is `repair.py`, next).
- Detail presets `generate.QUALITY` (octree resolution, steps): draft 256/20 (default), standard 320/30, high 380/40. Starting guesses to tune on the RX 7800 XT (16 GB).
- `check_backend()` is cheap (no heavy imports) and the UI shows its install hint when torch, `hy3dgen` or `trimesh` is missing. `python generate.py [run_dir] --backend ... --quality ... --seed N` runs it without the UI.
- Install (NOT verified on Windows ROCm): clone https://github.com/Tencent/Hunyuan3D-2 into `third_party/` (git-ignored), `pip install -r requirements.txt` and `pip install -e .`, skipping the two "# for texture" build steps; `pip install trimesh`. The weights download on first use (several GB). The AMD PyTorch must stay: if requirements.txt tries to replace torch, stop and keep the ROCm build.
- Preview (2026-12-02): the first real run produced a good mesh (checked in Bambu Studio) but Gradio's `gr.Model3D` showed a blank box with a browser console message "Method not implemented" (GLB). So `generate.render_views()` draws four shaded views (turning 0/90/180/270 degrees, longest axis = up) with plain numpy into `preview.png`, shown as a normal image; the Model3D now reads the STL and may still be blank. Cause of the blank viewer is unknown. Real run needed `transformers<5` and `diffusers<0.36` (a newer `huggingface_hub` breaks the old transformers; Gradio 6 declares it wants the newer hub but imports fine).
- Step 2 panel: shows the step-1 views, Model / Detail / Seed, a Generate mesh button, the same progress gauge as step 1 (load, generate, save; timings learned in `outputs/timing.json` under `gload:`, `gen:`, `gfinish`), a rotatable `gr.Model3D` preview, stats line, Open folder. Generation shares the one-run-at-a-time queue with preprocessing. An out-of-memory error is reported with a "try Draft" hint.
- Verified with stand-ins only: view selection and warnings, generate_mesh with a fake pipeline, progress/timing maths, the handler's success and failure paths, `build_ui()` for both themes against a permissive Gradio stub.
- NOT verified: that `hy3dgen` installs and runs on Windows ROCm; that its shape pipeline accepts PIL RGBA images in the multi-view dict (the model card shows file paths); that its marching cubes step needs no CUDA-only package (believed to be the pure-Python scikit-image path, unconfirmed; the optional faster extractor needs a CUDA-built package); fp16 behaviour on the card; real VRAM use and speed; `gr.Model3D` rendering a GLB in the user's Gradio.
- Known Windows/AMD risks (from other people's reports for Hunyuan3D 2.1 on ROCm): the default 2 s GPU timeout (TDR) can reset the GPU during long kernels and return wrong results silently (raise `TdrDelay`, needs admin and a reboot); first run is slow while MIOpen tunes; do not set `MIOPEN_FIND_MODE=FAST`; ROCm 6.x wheels with a 7.x runtime segfault.
- License: Tencent's Hunyuan3D community license does not apply in the EU, UK or South Korea. The user says this is a personal project and licensing is not an issue (2026-12-02). Multi-view stays the default; the user will use single view only if it works well.
- Fallbacks if Hunyuan3D will not run: TripoSG through the `TwelveNights/ComfyUI-3D-rocm` nodes (reported working on an RX 7800 XT under Windows 11, single image only, via ComfyUI rather than a Python call); TripoSR (MIT, single image, but its `torchmcubes` dependency needs a CUDA or CPU build that is painful on Windows); a hosted API (Meshy, Tripo, Rodin).

### preprocess.py (done, works on real images)
- `preprocess_images(images, out_dir=None, size=512, fg_ratio=0.85, ...)` (size, fg_ratio and rembg_model may each be a list with one value per image; `cutout_cache=` dict reuses background removal results) takes a list of paths or PIL images (a single view is a list of one) and returns a list of `PreprocessResult` (`rgba` transparent, `rgb` on gray 127, `info` stats and warnings).
- Background removal with rembg (default model `isnet-general-use`; alternatives `isnet-anime`, `birefnet-general`). Skips removal if the input already has real transparency. Runs on CPU through onnxruntime, not the AMD GPU.
- Removes stray specks, crops to the subject, scales to fill `fg_ratio` of a square canvas.
- Multiple views are sized so the character has the SAME HEIGHT in every view (`match="height"`, default) and sit on a common baseline (feet aligned). This is independent of photo resolution or camera distance. An earlier version used one shared scale in raw pixels (`match="pixels"`, still available), which made views from differently sized photos come out tiny; found by the user on 2026-11-28. Top views are not forced to the same height; they borrow the average scale of the other views.
- `info["warnings"]` flags subjects touching the image edge, very small subjects, and views with very different heights, for the agent layer to use later.
- Folders (relative to the project folder, not the current directory): put images in `inputs/`, results go to `outputs/prep/`. `inputs/` contents and `outputs/` are git-ignored; `inputs/.gitkeep` keeps the folder in the repo.
- CLI: `python preprocess.py` processes every image in `inputs/`, each as its own character (own scale, centered, saved as `<name>_rgba.png` and `<name>_rgb.png`). `python preprocess.py --views` treats everything in `inputs/` as views of ONE character (shared scale, feet aligned, files numbered `01_`, `02_`, ... in filename order). Explicit file paths still work. Other options: `--input-dir`, `--out`, `--size`, `--fg-ratio`, `--model`, `--no-remove-bg`, `--align`. One bad image does not stop a batch.
- Install (done in the user's venv 2026-11-28, rembg 2.0.88 on Python 3.12 Windows): `pip install pillow numpy scipy "rembg[cpu]"`. First run downloads the rembg model (about 170 MB).
- Angle labels: optional `angles=[...]` (front, left, back, right, top, or None). Saved in filenames (`01_front_<name>_rgba.png`), `info["angle"]`, and `result.angle`. With several views and at least one label, it warns about unlabeled views, duplicate angles, and a missing front. `sort_by_angle()` orders views front, left, back, right, top; `guess_angle(filename)` reads the angle from names like `hero_front.png`. The CLI does not take angles yet (the UI does).
- Whether angle labels will help depends on the chosen image-to-3D model: multi-view models usually expect views in a fixed order or with known camera angles, so the labels are what lets us order and validate them. Single-view models ignore them.

## Environment (working as of 2026-11-28)
- OS: Windows. Project folder: `P:\3D_Model_Agent`, opened in VS Code (Python + Pylance extensions)
- Python 3.12.10 in a venv at `.venv`. 3.12 is required because AMD's Windows PyTorch wheels are built for it.
- GPU: AMD Radeon RX 7800 XT (gfx1101), graphics driver 26.11.2
- PyTorch 2.9.1 with ROCm 7.2.1, installed from AMD's wheels (repo.radeon.com). `torch.cuda.is_available()` returns True and reports the RX 7800 XT. On AMD, PyTorch uses the `cuda` device name.
- Workflow: Claude writes code into the GitHub repo (Tokaena/3D_Model_Agent, private); the user runs `git pull` in VS Code to get changes and tests locally.

### app.py + ui_theme.py (third revision 2026-11-29; the 11-28 version ran on the user's machine, this one has not been run yet)
- Run: `pip install gradio` then `python app.py` (http://127.0.0.1:7860, local only).
- 2026-11-29 evening changes: every photo card now has its OWN Model, Resolution and Fill % plus its own Process button; the main button is "Process all". Process on one card re-cuts only that photo (cutouts are cached in memory by file, modified time and model, so unchanged photos are not cut again) and frames it together with the photos already processed, using the settings those were processed with, so the views stay matched. Fill is per photo: with different values the lower one gets a proportionally smaller character (equal values = equal height, as before). Resolution may differ per photo (heights are matched relative to each canvas). Adding, removing or clearing photos resets the results. A Next button (shown once something is processed) minimizes step 1 to the thumbnail strip and shows a placeholder "2 · Generate 3D model" frame. A Quit button stops the program (os._exit after a short delay); closing the browser tab does NOT stop it, Ctrl+C in the terminal does. Only one run at a time (concurrency_limit=1). Cards are 240 px wide, Model, Resolution and Output fill % in one framed block (labelled rows, dropdowns styled like the Angle dropdown) (side by side clipped the text); all buttons share one orange style; filenames show up to 26 characters, with the 30 px remove button on the same row. Quit plus Gradio's own footer links (History, Use via API, Built with Gradio, Settings) sit in a fixed top-right bar (a script moves the footer into it); Quit also asks the browser to close the tab (browsers may refuse for tabs they did not open from a script).
- OPEN: the user reported having to run `python app.py` twice before the app opened. Cause unknown (not reproducible here, no Gradio). main() now prints start-up messages; ask the user for the terminal output of the first run if it still happens.
- Single character only: every loaded image is a view of ONE character (sized to the same character height, ordered front, left, back, right, top). The CLI still has the old per-image mode.
- Flow: big drop box (drag and drop, or click to browse with multi-select) -> after loading it collapses to `+ Add images` and `Clear`, with Model (General / Anime / Quality), Resolution (256-1024) and Output fill % above one row of fixed-width (190 px) preview cards. Each card: filename above, remove button, image, angle dropdown (pre-filled from the filename). `Process` below the row; results appear under the matching input with a badge; then an `Open folder` button. Up to 8 images; cards wrap to a second row if they do not fit.
- Output fill % (`fg_ratio`, default 85): how much of each RESULT image the character takes up. Reworded because the old label read as if it described the input photos. Same for every view. Hover text says so.
- Badge under each result: `62% of photo` (how much of the original photo the character filled; informational only), plus `cropped` (character touches the photo edge) and `low-res` (enlarged more than 1.5x). A one-line status under the button lists set problems only (no front view, an angle used twice, images without an angle).
- Hover tips: Gradio has no tooltips, so `ui_theme.py` holds a map of elem_id -> text and a small script that sets native `title` attributes (re-applied via MutationObserver whenever Gradio redraws, and also on dropdown list entries). Every button, dropdown, slider, the drop box, the badges and the progress bar has one.
- Progress bar (small EXP-gauge): shows step, elapsed time and the estimated total while running, then `Done in 13s · estimated 14s`. Steps: load model (only if it is not loaded yet), then each image (cut out, or just prepared if it is already transparent), then saving. The first estimate uses learned timings from `outputs/timing.json` (defaults on the very first run, so that one is a rough guess); during the run each remaining step is assumed to take as long as the average of the finished steps of that kind. The bar never moves backwards and stays under 100% until done. Each finished run blends its measured timings into the history.
- Processing runs in a background thread; the handler is a generator that updates only the progress bar while it waits.
- Name: the app is called Meshsmith (`APP_NAME` in app.py; the repo and folder keep their names). No emoji in the title.
- Frame: the whole Preprocess step sits in one bordered panel (`#step-preprocess`) with a Minimize / Expand button. Minimized, it shrinks to a strip of small result thumbnails (or "Nothing processed yet"). `toggle_collapse` is generic, so later steps can reuse the same pattern (collapse step 1 when step 2 starts).
- Contrast: the page is forced to light mode (a script removes Gradio's `dark` class; it only touches the class when present, because `classList.remove` on a missing class still fires a mutation and looped forever in a test). Orange buttons and the banner use deeper oranges with white text and a dark outline. A headless-browser audit checks that no text has contrast ratio under 3. The exact brown-on-dark spot the user saw was never visible to me.
- SWITCHABLE THEMES (2026-12-02): two looks live side by side in `ui_theme.py` (`_CSS_MAPLE`, `_CSS_SAO`; `THEMES`, `DEFAULT_THEME = "maple"`, `resolve_theme`). Maple (DEFAULT, the user's preference) = cream/brown fantasy look with orange buttons, remove button beside the filename, full-width Process button on each card, EXP-style progress bar. SAO = restyled from a reference sheet of the SAO menu UI: flat cornflower backdrop, square panels, gold bar buttons, slanted HP-bar progress with the percentage in a cut-out tab, round icon buttons (blue O process, red X remove at the bottom of each card; gold circle icons top-right for Quit and the Gradio links, via CSS plus a small script that swaps footer text for icons), centered photo names with a rule, Exo 2 font. Choose with `python app.py --theme sao` (or `--theme maple`) or the env var `MESHSMITH_THEME`; unknown names fall back to Maple. `app.ACTIVE_THEME` drives the per-theme card layout (`build_ui(theme)`) and `progress_html`. Tests (outside the repo) were run for both themes: stub wiring, Chromium mock page, contrast audit. Not yet seen in real Gradio for the SAO look. Tag `maple-theme-v1` (commit a38276e) exists only locally in the sandbox; push it with `git tag maple-theme-v1 a38276e && git push origin maple-theme-v1` if wanted. Branch `theme-sao` can be deleted once merged.
- Look (main branch): cream panels with brown outlines, orange banner and buttons, sky-to-grass background, rounded Fredoka font loaded from Google Fonts (falls back to system fonts offline). Only the general fantasy-RPG style is borrowed; no official fonts, art or logos.
- Width: app column capped at 1120 px and centered; preview cards 190 px so images are not surrounded by empty space.
- Bug fixed on the way: the background-removal model was cached as one global, so switching Model in the same session kept using the first model. Now cached per model. A run that cannot import rembg no longer leaves an empty output folder.
- Logic lives in plain functions (`layout_for`, `add_images`, `process_files`, `RunTracker`, `progress_html`, ...); Gradio code is only in `build_ui()`. css/js are passed to `gr.Blocks(...)` or to `launch(...)`, whichever the installed Gradio accepts (`ui_theme.style_args`).
- Verified without real Gradio: all logic, the progress/estimate maths with a fake clock, the threaded handler, event wiring order (against a stub that rejects events outside the Blocks context), tooltip script and CSS in headless Chromium on a stand-in page.
- NOT verified in real Gradio: `gr.skip()`, `show_progress="hidden"` on a generator handler, `gr.HTML(value=..., visible=...)` and `gr.Column(visible=...)` as updates (the minimize toggle), `elem_id` / `elem_classes` landing on the elements the CSS and tips target (e.g. that the id of a Dropdown or Slider is on its outer wrapper), CSS selectors against Gradio's real markup (`.gradio-container`, `.block`, `button.primary`), the css/js placement on the user's Gradio version. If something looks off, those are the places to check.
- Ideas not built: run background removal at load time and cache it so Process is instant and cutouts show first; per-image override for a view that is cropped or has a prop that changes its height; a mask-roughness flag (needs real examples to set a threshold).

### Step 0 "Generate images" + figurine_views (2026-12-06, branch `figurine-views-step`; NOT run on the GPU or in real Gradio yet)
- Optional step ABOVE Preprocess in Meshsmith, closed until Open is pressed, so the existing flow looks the same. Flow: describe a character, make N candidates (SDXL, optional OpenPose ControlNet with a built-in A/T-pose skeleton), click favourites in the gallery (or type ids and press Enter), "Make views and score the picks" (Zero123++ v1.2 gives 6 views of 320 px per pick, then DINOv2 consistency scoring), choose a set in the dropdown, "Send to Preprocess" adds the source (file named `*_front.png`, so labeled Front) plus its 6 views to the Step 1 cards. The views are left unlabeled because Zero123++ azimuths (30/90/150/210/270/330) are relative to the source and do not map exactly onto left/back/right.
- Files: `generate_step.py` (plain functions + `build_panel(gr)`; app.py calls it and wires only the Send button), `figurine_views/` (package: generate.py, multiview.py, consistency.py, pipeline.py, run.py manifest, pose.py, imaging.py, cli.py; README inside), tests in `tests/`. `ui_theme.py` got the panel frame, title and tooltips for both themes.
- Naming (after merging with step 2): Step 0 owns the element ids `img-*` and `step0-*` and the variable `imgs` in `build_ui`; step 2 owns `gen-*` and the module alias `gen` (`import generate as gen`). Never reuse an id: duplicate HTML ids silently break tooltips and CSS. Step 0's buttons share the queue slot `process` (limit 1) with step 1 and step 2, so only one GPU job runs at a time.
- Runs live in `outputs/generate/<run>/` with a manifest.json, so every stage can resume; "Load run" reloads one. Models load one at a time and unload after each stage (16 GB VRAM). Low VRAM mode = CPU offload.
- Packages are only imported when a Step 0 button needs them: `pip install -r figurine_views/requirements.txt` (torch deliberately not listed, to protect the ROCm build). Without them Meshsmith still starts and the buttons show the install hint.
- IMPORTANT: `generate_step.py` must NOT use `from __future__ import annotations`. Gradio only passes the click event to `on_select(run_name, evt: gr.SelectData)` if the hint is a real class; with string hints the click does nothing (the first standalone UI hit exactly this). app.py does use the future import, which is fine because it has no SelectData handlers.
- Fixed `.gitignore`: it had `outputs/inputs/*` on one line, so `outputs/` was NOT ignored although these notes said so. Now `outputs/` and `inputs/*` are separate lines.
- Verified without GPU or real Gradio: all logic (tests/), the whole `build_ui()` against a strict stand-in Gradio (every event's inputs/outputs are real components, handler return lengths match outputs), the full generate -> pick -> views -> score -> send flow with fake models, type hints resolve. NOT verified: SDXL / ControlNet / Zero123++ / DINOv2 on the RX 7800 XT under ROCm (the Zero123++ custom pipeline is the likeliest to break), gallery click-to-pick and `allow_preview=False` in the user's Gradio, how the new panel looks in each theme, the score ordering on real sets (calibrate once there are examples), and the Zero123++ azimuth/elevation list (written from memory of the model card).

## Printer
- FDM, H2C
- Nozzles: one 0.2 mm, four 0.4 mm, one 0.6 mm
- Plan: `repair.py` enforces minimum wall/feature thickness based on the chosen nozzle (0.2 for fine detail on smaller figures, 0.4 default, 0.6 for large figures and terrain)

## Decisions so far
- Language: Python 3.12 in a venv
- Local-first generation on the user's AMD GPU, as long as the chosen model runs on ROCm under Windows
- Input design: treat input as a list of images; a single view is a list of one. A router picks the single-view or multi-view generation path.
- Build order: get single-view working end to end first, then add multi-view
- Build the plain-function pipeline and get one figurine printed before adding the agent layer
- UI: basic local web UI with Gradio (`app.py`): image upload, height and nozzle settings, Generate button, 3D preview, STL/3MF download. Added after the first successful generation; it calls the same plain functions.
- Terrain gets its own module (heightmap to printable mesh), added after the figurine pipeline works

## Open questions
- Does Hunyuan3D 2 shape generation (`hy3dgen`) really run on the RX 7800 XT under Windows ROCm? First real test: install per the generate.py section, run `python generate.py` on a step-1 folder, report the terminal output.
- Printer build volume versus the 30 cm upper size (check before relying on full-size prints)

## Tech stack options
- Background removal: rembg or SAM
- Image-to-3D (local): TripoSR, InstantMesh, Hunyuan3D, TRELLIS (each needs a ROCm compatibility check)
- Image-to-3D (hosted APIs): Meshy, Tripo, Rodin (fallback if local models do not run on AMD)
- Multi-view: models/APIs that accept several views, or photogrammetry (COLMAP, Meshroom) for large photo sets
- Mesh repair: trimesh, PyMeshLab, optionally Blender's Python API
- Slicing (optional, later): PrusaSlicer, Bambu Studio, CuraEngine CLI
- UI: Gradio
- Agent layer: Claude API tool use or Claude Agent SDK

## Planned file layout
1. `preprocess.py`: background removal, crop and center, consistent framing across views
2. `generate_single.py`: single-image generation (model or API)
3. `generate_multi.py`: multi-view generation
4. `repair.py`: watertight mesh, fix normals, remove fragments, flatten bottom into a base, scale to target size, enforce minimum thickness for the chosen nozzle
5. `preview.py`: render the mesh from several angles
6. `app.py`: Gradio UI
7. `terrain.py`: heightmap/elevation data to printable terrain mesh (later)
8. `agent.py`: routes by image count, calls the steps as tools, inspects previews and mesh stats, then retries, repairs, or accepts

## Milestones and rough timeline
1. Plain-function pipeline producing one printable STL: weekend to 1 week
2. Test prints and tuning for consistent figurine quality: 1-3 weeks
3. Agent layer with preview-based quality checks and retries: 2-5 days
4. Optional UI polish, terrain module, job queue, error handling: 1-3 weeks

Overall: about 1-2 weeks for a working prototype, 3-6 weeks for a reliable tool.

## Known risks
- Single-view generation guesses the back and underside of the figure
- Thin parts (swords, hair, fingers) break or print poorly on FDM
- Some image-to-3D models include CUDA-only custom code that will not build or run on AMD without a workaround
- Fine detail may fall below printer resolution, especially at the small end of the size range
- Multi-view input gives much better geometry than a single image
- AMD's ROCm PyTorch on Windows is newer and less widely tested than the NVIDIA path

## Next steps
1. ~~Write `preprocess.py` and push it~~ done and confirmed on real images; preprocessing UI done (Maple default, SAO optional). NEXT (new thread): mesh generation, starting with the ROCm check below
2. ~~Pick a model~~ Hunyuan3D 2 (multi-view default, mini for single view); `generate.py` and the Step 2 panel written 2026-12-02. NEXT: user installs Hunyuan3D, runs it, reports what breaks; tune the detail presets to the real VRAM and speed
3. `repair.py` and a Step 3 panel: watertight check, fix normals, drop fragments, flatten the base, scale to the target height (10-30 cm), enforce the nozzle's minimum feature size
4. Test on one sample, then do a test print
