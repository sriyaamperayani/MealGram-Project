"""
MealGram — Gradio demo app (DRAFT, not yet pushed to GitHub).

Extracted from the Gradio code in
`MAIN GOOGLE COLAB FILES/calorie_estimator_final_submission.ipynb`
(cells 39, 41-42), with the bugs fixed:

* PIL input is converted to an RGB numpy array before
  ``tf.image.resize`` — the notebook passed a PIL Image straight
  to ``tf.image.resize``, which is not a supported input type.
  ``.convert("RGB")`` also fixes grayscale / RGBA uploads.
* Class names come from ``data/food_classes.json`` — the notebook
  re-downloaded the whole Food-101 dataset (TFDS, ~5 GB) just
  to get the label list.
* Calories come from ``data/calories.json`` — the notebook used
  dummy values ``{i: 100 + i * 10 for i in range(101)}``.
  That file is now filled from USDA FoodData Central (92 of 101
  entries, 2026-12-01; 9 unmatched left null). Entries still
  null are never shown as a calorie number.
* The model is loaded from ``models/food_classification_model.keras``
  (see ``models/README.md``). The legacy ``.h5`` file from the
  notebook must be re-exported to ``.keras`` first — the ``.h5``
  is what fails to load on the Hugging Face Space.

Usage:
    pip install -r requirements.txt
    python app.py
    # then open http://127.0.0.1:7860

Set MODEL_PATH to point at a locally downloaded model file.
Model weights are NOT committed to the repo (see models/README.md).
"""

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get(
    "MEALGRAM_MODEL_PATH", str(ROOT / "models" / "food_classification_model.keras")
)
CLASSES_PATH = ROOT / "data" / "food_classes.json"
CALORIES_PATH = ROOT / "data" / "calories.json"
IMG_SIZE = 224


def load_classes() -> list[str]:
    with open(CLASSES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    classes = data["classes"]
    assert len(classes) == 101, f"expected 101 classes, got {len(classes)}"
    return classes


def load_calories() -> dict[int, dict]:
    """Return {class_index: entry} for entries with a real kcal value.

    Entries with kcal_per_100g == null (the template state) are
    deliberately excluded — the app must never show a dummy number.
    """
    with open(CALORIES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for entry in data.get("entries", []):
        if entry.get("kcal_per_100g") is not None:
            out[int(entry["index"])] = entry
    return out


CLASS_NAMES = load_classes()
CALORIES = load_calories()


def load_model():
    # Imported lazily so `python app.py --help`-style checks and the
    # smoke tests (which do not need a model) stay fast.
    import tensorflow as tf

    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Download it as described in models/README.md "
            "(Hugging Face Hub / GitHub Release) and place it in models/, "
            "or set MEALGRAM_MODEL_PATH."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def predict_calories(image):
    """Predict the dish and, if a verified calorie value exists, its estimate.

    ``image`` is a PIL Image (gr.Image type="pil").
    """
    import tensorflow as tf

    # --- FIX: PIL -> RGB numpy array before any TF op. ---
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 2:  # grayscale
            image = np.stack([image] * 3, axis=-1)
        if image.shape[-1] == 4:  # RGBA
            image = image[:, :, :3]

    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    image = np.expand_dims(image, axis=0)

    model = predict_calories._model  # set in main()
    prediction = model.predict(image, verbose=0)[0]
    top3 = np.argsort(prediction)[::-1][:3]
    predicted_class = int(top3[0])
    confidence = float(prediction[predicted_class])
    food = CLASS_NAMES[predicted_class].replace("_", " ").title()

    lines = [f"Predicted food: {food} ({confidence:.1%} confidence)"]
    lines.append("Top 3:")
    for idx in top3:
        lines.append(
            f"  - {CLASS_NAMES[int(idx)].replace('_', ' ').title()}: "
            f"{float(prediction[int(idx)]):.1%}"
        )

    entry = CALORIES.get(predicted_class)
    if entry is None:
        lines.append("")
        lines.append(
            "Calorie estimate: not available yet — the calorie table "
            "is still being filled from USDA FoodData Central "
            "(see data/README.md). No dummy value is shown."
        )
    else:
        kcal100 = entry["kcal_per_100g"]
        lines.append("")
        lines.append(f"Estimated calories: ~{kcal100} kcal per 100 g (estimate)")
        if entry.get("serving_g") and entry.get("serving_kcal"):
            lines.append(
                f"Typical serving ({entry['serving_g']} g): "
                f"~{entry['serving_kcal']} kcal (estimate — "
                "portion size is not measured from the photo)"
            )
        lines.append("Source: USDA FoodData Central (see data/calories.json)")
    return "\n".join(lines)


predict_calories._model = None  # type: ignore[attr-defined]


def main():
    predict_calories._model = load_model()  # type: ignore[attr-defined]
    iface = gr.Interface(
        fn=predict_calories,
        inputs=gr.Image(type="pil", label="Upload a food photo"),
        outputs=gr.Textbox(label="Prediction"),
        title="MealGram — Food Calorie Estimator",
        description=(
            "MobileNetV2 image classifier trained on Food-101 (101 dishes). "
            "Calorie values are estimates from USDA FoodData Central, "
            "per 100 g; the model does not estimate portion size."
        ),
    )
    iface.launch()


if __name__ == "__main__":
    main()
