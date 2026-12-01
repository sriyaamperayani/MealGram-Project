# Model weights

Model weights are **not committed to this repo** — the trained model
is ~9-10 MB for MobileNetV2 and GitHub is the wrong place for
binary weights, and the old repo never contained them at all
(the notebook only saved `food_classification_model.h5` to local
Colab storage).

## Where the weights live

* **Hugging Face Hub (recommended):** upload the retrained
  `food_classification_model.keras` to a model repo owned by
  **sriyaamperayani** (not the old teammate-owned Space
  `vmjs1412/DM-Final-Project-Calorie-Estimator`), e.g.
  `sriyaamperayani/mealgram-food101`.
* **Alternative:** a GitHub Release asset attached to a tagged
  release of this repo.

## How to get a working model file

1. Run the improved training (see `train.py`):
   `python train.py --backbone mobilenetv2 --epochs-a 10 --epochs-b 20 --batch 64 --out runs/mv2_v1`
   This saves `runs/mv2_v1/best.keras` — already in `.keras` format.
2. Upload `best.keras` to the Hub / Release above.
3. Download it into this folder as `models/food_classification_model.keras`,
   or set `MEALGRAM_MODEL_PATH` to its location, then run `python app.py`.

## Re-exporting the OLD model (do not use for the new demo)

The original notebook saved a legacy HDF5 file,
`food_classification_model.h5`. That format is exactly what
fails to load on the Hugging Face Space
(`ValueError: Layer "dense_2" expects 1 input(s), but it received
2 input tensors`). If you ever need the old weights again:

```python
import tensorflow as tf
model = tf.keras.models.load_model("food_classification_model.h5")
model.save("food_classification_model.keras")  # .keras, not .h5
```

Prefer retraining with `train.py` instead — the old run's
evaluation is unreliable (see README.md, "Results — honest baseline").
