# Project Context: Image-to-3D-Printable Figurine Agent

## Goal
Build a Python pipeline, orchestrated by a Claude-powered agent, that turns images of a character into a 3D-printable figurine file (STL/3MF).

## Scope
- Object type: figurines (organic character shapes)
- Input: either a single image or multiple view images (front/side/back) of one character, simple background
- Output: watertight, printable STL/3MF with a flat base, scaled to a target size

## Status
Planning stage. No code written yet.

## Decisions so far
- Language: Python (3.10 or 3.11) in a venv or conda environment
- Editor: VS Code (Python + Pylance extensions, optionally Jupyter and Remote-SSH)
- Input design: treat input as a list of images; a single view is a list of one. A router picks the single-view or multi-view generation path.
- Build order: get single-view working end to end first, then add multi-view
- Build the plain-function pipeline and get one figurine printed before adding the agent layer

## Open questions
- GPU available? (decides local models vs. hosted APIs)
- Printer type: resin (SLA) or filament (FDM)?
- Coding experience with Python
- Target figurine height (affects minimum feature size)

## Tech stack options
- Background removal: rembg or SAM
- Image-to-3D (local): TripoSR, InstantMesh, Hunyuan3D, TRELLIS
- Image-to-3D (hosted APIs): Meshy, Tripo, Rodin
- Multi-view: models/APIs that accept several views, or photogrammetry (COLMAP, Meshroom) for large photo sets
- Mesh repair: trimesh, PyMeshLab, optionally Blender's Python API
- Slicing (optional, later): PrusaSlicer, Bambu Studio, CuraEngine CLI
- Agent layer: Claude API tool use or Claude Agent SDK

## Planned file layout
1. `preprocess.py`: background removal, crop and center, consistent framing across views
2. `generate_single.py`: single-image generation (model or API)
3. `generate_multi.py`: multi-view generation
4. `repair.py`: watertight mesh, fix normals, remove fragments, flatten bottom into a base, scale to target size
5. `preview.py`: render the mesh from several angles
6. `agent.py`: routes by image count, calls the steps as tools, inspects previews and mesh stats, then retries, repairs, or accepts

## Milestones and rough timeline
1. Plain-function pipeline producing one printable STL: weekend to 1 week
2. Test prints and tuning for consistent figurine quality: 1-3 weeks
3. Agent layer with preview-based quality checks and retries: 2-5 days
4. Optional UI, job queue, error handling: 1-3 weeks

Overall: about 1-2 weeks for a working prototype, 3-6 weeks for a reliable tool.

## Known risks
- Single-view generation guesses the back and underside of the figure
- Thin parts (swords, hair, fingers) break or print poorly, especially on FDM
- Local CUDA and dependency setup can take a lot of time
- Fine detail may fall below printer resolution at 5-10 cm height
- Multi-view input gives much better geometry than a single image

## Next steps
1. Answer the open questions
2. Pick local vs. API generation
3. Draft `preprocess.py` and a single-view `generate_single.py`
4. Test on one sample image, then do a test print
