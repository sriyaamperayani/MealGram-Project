# MealGram — Food Calorie Estimator

![Python](https://img.shields.io/badge/python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17.1-orange)
![Gradio](https://img.shields.io/badge/Gradio-5.9.1-green)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

> **One-line pitch:** Upload a photo of a dish and MealGram identifies
> it (101 Food-101 dishes) and estimates its calories.

A CNN food-image classifier — MobileNetV2 (ImageNet-pretrained)
+ Global Average Pooling + Dense 256 (ReLU) + Dropout 0.5 +
Dense 101 (softmax) — trained on Food-101 (101 classes,
101,000 images). Team project: **Resilient Routes** —
Lakshmi Sriya Amperayani, Jayasurya Murali,
Veera Venkata Vijaya Subhash, guided by Prof. Vijay Eranti.

## Results — honest baseline

| Metric | Baseline (original run) | Target |
|---|---|---|
| Top-1 accuracy | **54.5%** | 85% |
| Top-5 accuracy | **81.4%** | 95% |
| Test loss | 2.47 | — |

These are the stored notebook outputs (test loss 2.4710,
test accuracy 0.5451, test top-5 0.8140) and the numbers
reported in the project report (p.1, Experiments & Results).
The report's Introduction wrongly presents the 85% / 95%
**targets** as if achieved — they were not.

**Caveat:** the baseline itself is unreliable. The original
training had no data augmentation, no shuffling in the data
pipeline, no LR schedule, no label smoothing, no checkpoints,
and no held-out test set — the 25,250-image TFDS "validation"
split was used as both validation and test. Best validation
accuracy during training was 66.3%, yet evaluation on the
same split reported 54.5%. Treat 54.5% / 81.4% as an
approximate baseline, not a clean single-run record.

**Current work:** `train.py` is an improved two-stage
fine-tune (head warm-up, then low-LR fine-tune, augmentation,
proper shuffle, LR schedule, label smoothing, real held-out
test set, checkpoints, `.keras` saves). Honestly qualified
expectations, not promises: ~65–72% top-1 / ~88–92% top-5
for MobileNetV2; ~72–78% / ~90–94% with a Phase-2 backbone
swap (EfficientNetV2-B0 / ConvNeXt-Tiny). The 85% / 95%
targets are not realistic for MobileNetV2. New numbers will
replace this table only after a clean run is actually done.

## Demo

* **Gradio app:** `python app.py` (see Quickstart below).
* **Hugging Face Space (old):**
  https://huggingface.co/spaces/vmjs1412/DM-Final-Project-Calorie-Estimator
  — **currently broken** (runtime error loading the legacy
  `.h5` model) and owned by teammate `vmjs1412`.
  A new Space under `sriyaamperayani` will replace it once
  the retrained model is ready. Do not treat the old link
  as a working demo.
* **Video demo:** https://youtu.be/eL6LcxXEnBg
* **Report:** `docs/report/MealGram-Project-Report.pdf`
* **Slides:** `docs/presentation/MEAL-GRAM.pptx`

## Quickstart

```bash
git clone https://github.com/sriyaamperayani/MealGram-Project.git
cd MealGram-Project
pip install -r requirements.txt

# Get the model weights (not committed to the repo — see models/README.md):
# download food_classification_model.keras from the Hugging Face Hub
# model repo into models/, or set MEALGRAM_MODEL_PATH.

python app.py
# open http://127.0.0.1:7860
```

## Retraining

```bash
# Colab T4, ~1.5–2.5 h for both stages + eval, plus ~10–20 min
# first-time Food-101 download (~4.65 GiB via TFDS).
python train.py --backbone mobilenetv2 --epochs-a 10 --epochs-b 20 \
    --batch 64 --unfreeze-from block_13 --label-smoothing 0.1 \
    --out runs/mv2_v1
```

See `train.py` for the full plan: Stage A head-only warm-up
(frozen backbone, Adam 1e-3), Stage B partial fine-tune
(unfreeze from `block_13`, Adam 2e-5, cosine / plateau LR),
augmentation, label smoothing 0.1, checkpoints + early
stopping, and a true held-out test split (12,625 images).

## Calories — what they are (and aren't)

* Calorie values are **estimates** from USDA FoodData Central,
  per 100 g (see `data/calories.json` and `data/README.md`).
* The model **does not estimate portion size** — a per-serving
  figure is only shown when a serving weight is recorded, and
  is labelled as an estimate.
* The original notebook's calorie values were dummy:
  `100 + 10 × class_index`. Those have been removed. Until
  `data/calories.json` is filled from USDA, the app shows no
  calorie number and says so honestly.

## Repo structure

```
MealGram-Project/
├── app.py                 # Gradio demo (PIL fix, real calorie lookup)
├── train.py               # Improved two-stage training
├── requirements.txt       # Pinned: TF 2.17.1, Gradio 5.9.1, ...
├── LICENSE                # MIT
├── .gitignore
├── data/
│   ├── food_classes.json  # 101 Food-101 labels, TFDS order
│   ├── calories.json      # USDA table (template until filled)
│   └── README.md          # Calorie-source verdict
├── models/
│   └── README.md          # Where weights live (not in the repo)
├── notebooks/             # Original Colab notebooks (archival)
├── assets/inference/      # Inference screenshots
├── docs/
│   ├── presentation/      # MEAL-GRAM.pptx
│   └── report/            # Final project report (PDF)
└── tests/
    └── test_predict.py    # Smoke tests (no model needed)
```

See `RESTRUCTURE.md` for the rename plan from the old
ALL-CAPS folder names, and `DECISIONS.md` for the decisions
behind the license, weights hosting, model format, demo
redeploy, and calorie source.

## Limitations

* Baseline accuracy is well below the original targets; the
  improved training in `train.py` has not been run yet.
* Calorie values are estimates per 100 g; portion size is
  not measured from the photo.
* Food-101 training images contain label noise (by design);
  test images were manually reviewed.
* The old Hugging Face demo is broken and teammate-owned.

## Contributors

Lakshmi Sriya Amperayani, Jayasurya Murali,
Veera Venkata Vijaya Subhash.
