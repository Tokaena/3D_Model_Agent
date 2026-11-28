# Project Context: Image-to-3D-Printable Figurine Agent

## Goal
Build a Python pipeline, orchestrated by a Claude-powered agent, that turns images of a character into a 3D-printable figurine file (STL/3MF). Later, extend it to terrain and landscapes.

## Scope
- Object type: figurines (organic character shapes), 10-30 cm tall
- Input: either a single image or multiple view images (front/side/back) of one character, simple background
- Output: watertight, printable STL/3MF with a flat base, scaled to a target size
- Later: terrain/landscapes, generated from a heightmap or elevation data (separate module, not image-to-3D)

## Status
Development environment is working. No pipeline code written yet.

## Environment (working as of 2026-11-28)
- OS: Windows. Project folder: `P:\3D_Model_Agent`, opened in VS Code (Python + Pylance extensions)
- Python 3.12.10 in a venv at `.venv`. 3.12 is required because AMD's Windows PyTorch wheels are built for it.
- GPU: AMD Radeon RX 7800 XT (gfx1101), graphics driver 26.11.2
- PyTorch 2.9.1 with ROCm 7.2.1, installed from AMD's wheels (repo.radeon.com). `torch.cuda.is_available()` returns True and reports the RX 7800 XT. On AMD, PyTorch uses the `cuda` device name.
- Workflow: Claude writes code into the GitHub repo (Tokaena/3D_Model_Agent, private); the user runs `git pull` in VS Code to get changes and tests locally.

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
- Which image-to-3D model runs on AMD ROCm under Windows? Check each candidate's dependencies for CUDA-only custom kernels before installing.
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
1. Write `preprocess.py` and push it
2. Check which image-to-3D models run on the RX 7800 XT with ROCm on Windows, then pick one
3. Draft a single-view `generate_single.py` and a minimal `app.py`
4. Test on one sample image, then do a test print
