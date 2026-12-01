# SteelAI — hand-off for the next Claude (and the next human)

Written 2026-12-01 by the previous Claude session, for a friend of the original user continuing this work.
Read this whole file first. Everything below was verified in that session unless marked **(unverified)**.

## 1. What the project is

A student/freelance engagement: a client built a **hull / steel surface defect detector** ("AI Damage Detector") and hired the user to
**train the model further**. The client gave:
- a private GitHub repo `idp` (zip) = the **app only**: FastAPI + Streamlit + 3D depth (MiDaS). No weights, no training code, no data.
- a Colab notebook `ship_hull_detection.ipynb` = a **reference** for training. Its outputs were modified for video; it is not the exact training run.
- a screenshot of problem statement #12: "AI-assisted defect annotation interface for quality inspectors" (marking/classifying defects on steel surfaces).
  **Open question:** is the job the detector, the annotation tool, or both? Never confirmed with the client. The user said they can't ask the client much.

The client never provided the trained weights (`best.pt`, `maskrcnn_hull_model.pth`), their test images, or their training data. So we **rebuilt the models ourselves**.

## 2. What the client's code does (idp-main/)

- 11 classes, label ids 1..11 (0 = background): `Dent, Fouling, corrosion, cracks, crazing, inclusion, patches, pitted, porosity, rolled, scratches`.
- `utils.py`: **Mask R-CNN ResNet50-FPN** (12 outputs) for all classes + **YOLO-seg** (Ultralytics) used for **Dent only** (YOLO class 0 = Dent).
  Mask R-CNN input is resized to **384×384** at inference. Score threshold 0.5. If YOLO finds a dent, Mask R-CNN dents are skipped.
- Bug in the client code: Mask R-CNN soft masks are never thresholded, so the overlay tints most of the image. Our `webapp/engine.py` thresholds at 0.5.
- The client's notebook trained Mask R-CNN from COCO weights: SGD lr 0.005, momentum 0.9, wd 5e-4, StepLR(3, 0.1), 15 epochs, batch 4, no augmentation.
  Its reported metrics are **unreliable** (labels matched by list position; final ensemble AP 0.009 looks like a category-id-shift bug). The YOLO training code is not in it.
- Their data = Roboflow Universe project **`el-esaxe/hull-ypt0o`** — **PUBLIC, CC BY 4.0**, 11 classes, instance segmentation, versions 1–3. See §5.
- **Their notebook contains a Roboflow API key in plain text. Do NOT use it** (it is the client's credential). Use the user's own key instead.

## 3. What we built (this repo)

| Path | What |
|---|---|
| `train_hull_models.ipynb` | **Main deliverable.** Colab notebook: downloads the public hull dataset (needs the user's own `ROBOFLOW_API_KEY` Colab secret), trains Mask R-CNN (+ proper COCO eval, per-class table) and YOLOv8s-seg, saves `maskrcnn_hull_model.pth` + `best.pt` to Drive `steelai_runs_v2` and downloads them. |
| `build_notebook.py` | Generates that notebook (edit this, then `python build_notebook.py`; keeps JSON escaping sane). |
| `idp-main/webapp/` | **New UI** (plain FastAPI + HTML/CSS/JS, no Streamlit). `python idp-main/webapp/main.py` → http://127.0.0.1:8000, or `idp-main/run_webapp.bat`. Upload photos, coloured outlines + numbered pins, plain-English cards (what it is, how sure, % of photo, location), confidence slider, honest "no defects ≠ clean" message, per-class "track record" warnings, JSON/PNG download. `engine.py` = inference, `static/app.js` holds the explanations and the `AP` track-record table. |
| `idp-main/*` (original) | The client's app, unchanged except `idp_colab.ipynb`, `run_webapp.bat`. The Streamlit app still works but is superseded. |
| `tools/` | Helper scripts (absolute Windows paths inside — adjust): `get_hull.py` (download hull dataset v3 via REST, key from env var `RF_KEY`), `compare_hull.py` (our model vs the client team's hosted Roboflow model on the 90 hull test photos), `their_metric.py` (client's own metric definition), `test_models.py` (quick sample-image check). |
| `RUN_ME.md` | Step-by-step for running the notebook in Colab. |

**Not in this (public) repo, on purpose:** weights, datasets, `.venv`, and the **client's private app files** (`idp-main/app.py, server.py, utils.py, depth_processor.py, visualizer.py, camera.py, requirements.txt, README.md, fouling.jpg, result.jpg`) plus `idp-main/webapp/samples/`.
To run anything, put the client's `idp` zip contents into `idp-main/` (ask the user for the zip; `webapp/engine.py` imports the client's `utils.py`) and the weights next to them.
Sample photos for the UI: copy a few images into `idp-main/webapp/samples/` using the file names listed in `webapp/main.py`. The UI works without them.
Weights are ~200 MB each; they live on the user's machine and in Drive `MyDrive/steelai_runs`.

## 4. Model v1 (trained on PUBLIC data only — NOT on the hull dataset)

Data: NEU-DET-corrected (HF `KeenForgeAI/NEU-DET-corrected`, boxes → filled-rectangle masks, licence unstated upstream), corrosion-bi3q3 (HF `LibreYOLO/corrosion-bi3q3`, CC BY 4.0, boxes),
CarDD dents (HF `mouen5/CarDD`, ≤800 images, car panels, licence file not checked). **(unverified)** whether the optional Roboflow dent/porosity sets loaded.
Recipe: Mask R-CNN COCO-pretrained, SGD lr 0.005 cosine, 20 epochs, batch 4, AMP, rare-class oversampling, flip/colour aug (≈8.2 min/epoch on a T4 with ~2.8k images). YOLOv8s-seg 50 epochs.

On its **own public test split** (steel strips + corrosion boxes): mask AP 0.377, AP50 0.729. Per class (mask AP): Dent .18, corrosion .48, cracks .24, crazing .14, inclusion .44, patches .59, pitted .49, rolled .29, scratches .54; Fouling and porosity had **no test data**.

### The decisive comparison — real hull photos (public hull dataset v3 test split: 90 images, 218 boxes)

| | Ours v1 | Client team's hosted model `hull-ypt0o/1` (Roboflow YOLO-nano seg) |
|---|---|---|
| Box AP50 | **0.208** | **0.601** |
| Box AP@[.5:.95] | 0.093 | 0.348 |
| GT boxes found at IoU>0.5 (class ignored) | 23.9% | 64.2% |
| Fouling / Dent / corrosion AP50 | 0.00 / 0.00 / 0.00 | 0.69 / 0.37 / 0.11 |

Conclusion: **v1 does not transfer to hull photos** (misses fouling entirely; called a propeller blade a "Dent, 96%"). It is a valid starting point only for steel-strip defects.
Caveat: the test set is tiny (Fouling 11 boxes, crazing 7), so per-class numbers are noisy; the hosted model is not the client's Mask R-CNN+YOLO pair.

## 5. Public hull dataset

`https://universe.roboflow.com/el-esaxe/hull-ypt0o` — v3 = 1278 train / 90 valid / 90 test images, 3405 train annotations
(porosity 1307, corrosion 585, Dent 321, cracks 317, Fouling 288, scratches 155, inclusion 120, rolled 102, pitted 75, crazing 72, patches 63).
The COCO export also has a placeholder category `Bio_Fouling-ZnRo` — **drop it** (the notebook remaps classes by name). Download needs a free Roboflow key (the user's own).

## 6. STATUS — what is left (as of 2026-12-01)

**The retrain on the hull dataset has NOT been run yet.** The user could not get a Colab GPU for a while and had not started it. This is the critical next step.

1. **Run `train_hull_models.ipynb` on a GPU** (Colab T4 ≈ 1–1.5 h with `USE_PUBLIC_EXTRA = False`; Kaggle notebooks are a free alternative but the notebook would need small edits: Kaggle Secrets instead of Colab `userdata`, `/kaggle/working` instead of Drive, internet on).
   Config: `CLIENT_SOURCE="roboflow"`, `RF_VERSION=3`, `USE_PUBLIC_EXTRA=False`, `SMOKE=False` (first run `SMOKE=True` = ~5 min dry run; SMOKE does not shorten downloads). Do not "Run all" twice — HF rate-limits (429) hurt.
   The user's laptop has **no NVIDIA GPU** (Intel CPU) — never train locally.
2. Put the new weights in `idp-main/` (`best.pt`, `maskrcnn_hull_model.pth`; rename if the browser added "(1)"), then rerun `tools/compare_hull.py` (needs `RF_KEY` env var and `datasets/hull_v3` from `tools/get_hull.py`).
   **Target to beat: box AP50 0.60 and 64% of boxes found** on the 90 hull test photos.
3. Update the `AP` track-record table in `idp-main/webapp/static/app.js` with the new per-class scores (it currently holds v1's steel-test numbers; Fouling/porosity are marked "not measured").
4. If classes are still weak (Dent, crazing, cracks, rolled): rerun with `USE_PUBLIC_EXTRA=True` and compare on the same test split; consider SAM-generated masks for box-only data, per-class score thresholds, and checking Mask R-CNN at native size vs the app's 384×384 resize (inconclusive so far).
5. Decide scope with the client: build the **annotation tool** (problem #12) on top of the model (model pre-labels → inspector corrects → export → retrain)? The 3D (MiDaS) view was left out of the new UI.
6. Ask the client (if possible): their weights, their test images, which problem statement is the job.

## 7. Housekeeping / cautions

- **Secrets:** never commit keys. The user's own Roboflow key was pasted into an earlier chat — it should be **regenerated**. Keys go in Colab Secrets / the `RF_KEY` env var only.
- **Client's code is private.** This GitHub repo (`thinbearr/SteelAi`) is **public**, so the client's files are git-ignored and must stay out unless the user makes the repo private or the client agrees.
- **Licences:** NEU-DET has no stated upstream licence; CarDD's licence PDF was not read; the hull dataset is CC BY 4.0 (credit "el" / Roboflow Universe). Check before any commercial use.
- Environment: Windows 11, Git Bash/PowerShell, Python 3.12 venv at `idp-main/.venv` (recreate: `python -m venv .venv` + `pip install -r idp-main/requirements.txt`), torch is the CPU build locally.
- Local checks use CPU only; they were enough to test the app, evaluation scripts and a 1-epoch smoke run.

## 8. How the user likes to work (for the next Claude)

- The user wants **short, plain-language** answers ("dumb it down"), step-by-step when they run things in Colab, and honesty about what is unverified.
- Ask before outward-facing actions (push, publish, contacting the client). Don't use credentials found in files; ask the user to supply their own.
