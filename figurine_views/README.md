# figurine_views

Text prompt -> candidate images -> you pick favourites -> a set of views for each pick -> consistency scores -> you choose the best set.

It is used from Meshsmith's **0 · Generate images** step (`python app.py`, press Open on that step) and also has a command line.

## Install

In the project venv (keep your ROCm PyTorch; `requirements.txt` leaves torch out on purpose):

```
pip install -r figurine_views/requirements.txt
```

First runs download roughly: SDXL ~7 GB, OpenPose ControlNet ~2.5 GB, Zero123++ a few GB, DINOv2-base ~350 MB. Meshsmith starts fine without these packages; the buttons in Step 0 tell you if they are missing.

## Where things go

Everything for one character is a "run" in `outputs/generate/<run name>/` (git-ignored):

```
01_candidates/   one image per seed
03_views/        the views of each picked candidate, plus a sheet.png
send/            files copied to Step 1 when you press Send to Preprocess
05_final/        only from the CLI export command
manifest.json    prompt, seeds, models, picks, scores; every stage resumes from it
```

## Command line (same steps, same runs folder)

```
python -m figurine_views generate knight --prompt "armoured knight with a red cape" -n 12
python -m figurine_views pick knight 2 5 9
python -m figurine_views views knight
python -m figurine_views score knight
python -m figurine_views export knight 5
python -m figurine_views calibrate --good good1 good2 --bad bad1
```

## Notes

- The prompt gets "full body, A-pose, plain light gray background, even lighting" appended. `--no-scaffold` turns that off.
- Pose guide: built-in A-pose or T-pose skeleton through the OpenPose SDXL ControlNet, so all candidates share a pose. `--pose none` skips it.
- Another SDXL-style model: `--model-id` (CLI) or the "Image model" box (Step 0): a Hugging Face repo id or a local `.safetensors` file. A new model family is one class in `generate.py` plus an entry in `GENERATORS`. A new multi-view backend is one class in `multiview.py` plus an entry in `BACKENDS`.
- Multi-view is Zero123++ v1.2: 6 views of 320 px at azimuths 30/90/150/210/270/330 relative to the source image. These are not strict front/side/back, so Send to Preprocess labels only the source as Front and leaves the views unlabeled. Step 2 (mesh generation) ignores unlabeled views and needs Front plus Left and/or Back, so label two of them by hand there.
- Consistency score (higher is better): DINOv2 similarity between neighbouring views, an outlier flag per view, colour-palette match, similarity to the source, and a scale check. It sorts the sets; judge the top ones by eye. `calibrate` suggests a cutoff from sets you have judged.
- Background masking assumes a plain background. Busy or gradient backgrounds weaken the scores.
- Tests for everything that does not need a model: `python tests/test_figurine_views.py` and `python tests/test_generate_step.py`.
