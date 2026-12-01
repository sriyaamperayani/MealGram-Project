# Decisions made for MealGram (by Muse, per Sriya's instruction to decide the open questions)

Sriya decided: (1) try to improve the baseline, not ship 54.5% as-is;
(2) use whatever real calorie source is in the repo (there is none —
see `data/README.md`).

The remaining decisions below were taken by Muse, each with its reason.
Sriya can overturn any of them.

## 1. License: MIT
Reason: the most standard, permissive choice for a portfolio
project; lets recruiters / users reuse the code with attribution,
and matches what most student ML portfolio repos use.
Copyright holder recorded as Lakshmi Sriya Amperayani (repo owner).

## 2. Weights: Hugging Face Hub / GitHub Release, NOT committed to the repo
Reason: weights are binary, ~10 MB, and were never in the repo;
committing them bloats git history and GitHub is not a model store.
Host the retrained `.keras` file on a Sriya-owned Hugging Face Hub
model repo (e.g. `sriyaamperayani/mealgram-food101`), with a
GitHub Release asset as the fallback. `app.py` loads it from
`models/` or `MEALGRAM_MODEL_PATH`. See `models/README.md`.

## 3. Model format: re-export legacy `.h5` to `.keras`
Reason: the old `.h5` is the legacy HDF5 format and is exactly
what fails to load on the Hugging Face Space
(`ValueError: Layer "dense_2" expects 1 input(s), but it received
2 input tensors`). `.keras` is the current Keras format.
In practice, prefer retraining with `train.py` (which saves
`.keras` directly) over re-exporting the old, unreliable run.

## 4. Demo redeploy: a new, Sriya-owned Gradio Space
Reason: the existing Space
`huggingface.co/spaces/vmjs1412/DM-Final-Project-Calorie-Estimator`
is owned by teammate `vmjs1412` and is currently broken (runtime
error). Sriya cannot fix or redeploy a Space she does not own.
Create a new Space under `sriyaamperayani` from this repo's
`app.py` + `requirements.txt` once the retrained model and the
calorie table are ready. Until then, the README must not present
the old Space as a working demo — it is listed as "currently broken".

## 5. Calorie source: USDA FoodData Central, per 100 g, estimates labelled
Reason: no real source exists in the repo (see `data/README.md`),
so the only honest source is an authoritative external one.
USDA FoodData Central is free, citable, and has an API / CSV.
Values are per 100 g as the primary number; per-serving numbers
only with an explicit serving weight, labelled "estimate", because
the model does not measure portion size. The old dummy formula
(`100 + 10 x class_index`) is removed everywhere and must not return.

## 6. Accuracy: improve, don't ship 54.5% — and don't claim 85% / 95%
Reason: Sriya's decision. The improvement plan is in `train.py`
(two-stage fine-tune, augmentation, proper shuffle, LR schedule,
label smoothing, real held-out test set, checkpoints). Honestly
qualified expectations: ~65-72% top-1 / ~88-92% top-5 for
MobileNetV2 after the fix; ~72-78% / ~90-94% with a
Phase-2 backbone swap. The 85% / 95% targets are not realistic
for MobileNetV2 and are recorded as targets, not results.
No new accuracy is claimed until a clean run is actually done.
