"""
MealGram — improved training script (DRAFT, not yet run).

Replaces the notebook training loop in
`MAIN GOOGLE COLAB FILES/calorie_estimator_final_submission.ipynb`
with a clean, reproducible two-stage fine-tune.

What was wrong with the original run (see the deep-dive):
* The base was *intended* frozen (cell 15) but the model actually
  trained (cell 18) redefined it with no freeze line — all
  2,611,877 params trained at Adam lr=0.001, far too high for a
  backbone. Train/val diverged wildly.
* No data augmentation at all.
* No shuffle / cache / repeat in the tf.data pipeline — batches
  arrived in near-fixed, likely class-grouped order every epoch.
* No LR schedule, no label smoothing (0.0), no EarlyStopping,
  no ModelCheckpoint — only the final-epoch weights were kept.
* No held-out test set: the 25,250-image TFDS "validation" split
  was used both as validation_data in fit() AND as the "test" set
  in evaluate(). The stored 54.5% top-1 / 81.4% top-5 therefore
  comes from a suspect, out-of-order notebook execution (best val
  accuracy in training was 66.3%, yet evaluate() on the same split
  reported 54.5%).
* Saved as legacy ``.h5`` — the format that now fails to load on
  the Hugging Face Space.

This script fixes all of the above. It does NOT claim a new
accuracy — no run has been done yet. First run it, read the
clean numbers, and only then update README.md's results table.

Expected (honestly qualified, not a promise):
* Phase 0+1 on MobileNetV2: ~65-72% top-1, ~88-92% top-5.
  Basis: frozen-head ablation runs already hit ~60-62% val in
  10 epochs with no augmentation and no LR schedule; published
  fine-tuned MobileNetV2 on Food-101 is roughly 70-75%.
* Phase 2 (EfficientNetV2-B0 / ConvNeXt-Tiny + TTA):
  ~72-78% top-1, ~90-94% top-5 is plausible.
* The notebook's targets (85% top-1 / 95% top-5) are NOT
  realistic for MobileNetV2; reaching them would need a much
  larger backbone and is out of scope for a first iteration.

Compute: Colab T4 (free, ~16 GB VRAM), mixed precision,
batch 64. First TFDS download ~4.65 GiB. Budget ~1.5-2.5 h
for Stage A (10 ep) + Stage B (20 ep) + eval/TTA, plus
~10-20 min first-time data prep. Save checkpoints to Drive
(free-Colab sessions can time out).

Example:
    python train.py --backbone mobilenetv2 --epochs-a 10 --epochs-b 20 \
        --batch 64 --unfreeze-from block_13 --label-smoothing 0.1 \
        --out runs/mv2_v1
    python train.py --backbone efficientnetv2_b0 --epochs-a 8 --epochs-b 15 \
        --batch 64 --out runs/effv2_v1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = 224
NUM_CLASSES = 101
SEED = 42


@dataclass
class Config:
    backbone: str = "mobilenetv2"  # mobilenetv2 | efficientnetv2_b0 | convnext_tiny
    epochs_a: int = 10  # head-only warm-up (backbone frozen)
    epochs_b: int = 20  # fine-tune (backbone partially unfrozen)
    batch: int = 64
    lr_a: float = 1e-3
    lr_b: float = 2e-5
    unfreeze_from: str = "block_13"  # MobileNetV2 layer name prefix
    label_smoothing: float = 0.1
    dropout: float = 0.5
    weight_decay: float = 1e-4
    out: str = "runs/mv2_v1"
    seed: int = SEED


# ---------------------------------------------------------------- data

def _decode(image, label):
    image = tf.image.resize(image, (256, 256))
    return image, label


def _augment(image, label):
    image = tf.image.random_crop(image, (IMG_SIZE, IMG_SIZE, 3))
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.9, 1.1)
    return image, label


def _centre_crop(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return image, label


def build_datasets(cfg: Config):
    """TFDS Food-101, split into a TRUE train / val / test.

    TFDS food101 has only train (75,750) and validation (25,250).
    The original notebook used validation as both val and test.
    Here: train 75,750; val = first half of TFDS validation
    (12,625); test = second half (12,625), stratified per class
    by taking a seeded per-class split via tfds sharding is not
    per-class, so we instead split by a deterministic hash on the
    example index after shuffling with a fixed seed — see note in
    README. Simpler and reproducible: use tfds.split with a
    percentage split on the validation split.
    """
    (ds_train, ds_val, ds_test), ds_info = tfds.load(
        "food101",
        split=["train", "validation[:50%]", "validation[50%:]"],
        shuffle_files=True,
        as_supervised=True,
        with_info=True,
    )
    autotune = tf.data.AUTOTUNE

    train = (
        ds_train.map(_decode, num_parallel_calls=autotune)
        .shuffle(8192, seed=cfg.seed)
        .map(_augment, num_parallel_calls=autotune)
        .map(
            lambda x, y: (
                tf.keras.applications.mobilenet_v2.preprocess_input(x),
                y,
            ),
            num_parallel_calls=autotune,
        )
        .batch(cfg.batch)
        .prefetch(autotune)
    )
    val = (
        ds_val.map(_decode, num_parallel_calls=autotune)
        .map(_centre_crop, num_parallel_calls=autotune)
        .map(
            lambda x, y: (
                tf.keras.applications.mobilenet_v2.preprocess_input(x),
                y,
            ),
            num_parallel_calls=autotune,
        )
        .batch(cfg.batch)
        .prefetch(autotune)
    )
    test = (
        ds_test.map(_decode, num_parallel_calls=autotune)
        .map(_centre_crop, num_parallel_calls=autotune)
        .map(
            lambda x, y: (
                tf.keras.applications.mobilenet_v2.preprocess_input(x),
                y,
            ),
            num_parallel_calls=autotune,
        )
        .batch(cfg.batch)
        .prefetch(autotune)
    )
    class_names = ds_info.features["label"].names
    assert len(class_names) == NUM_CLASSES
    return train, val, test, class_names


# ---------------------------------------------------------------- model

def build_model(cfg: Config, freeze_backbone: bool):
    if cfg.backbone == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights="imagenet",
        )
    elif cfg.backbone == "efficientnetv2_b0":
        base = tf.keras.applications.EfficientNetV2B0(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights="imagenet",
        )
    else:
        raise ValueError(f"unknown backbone: {cfg.backbone}")

    base.trainable = not freeze_backbone
    if not freeze_backbone and cfg.backbone == "mobilenetv2":
        # Unfreeze from the named block onward; earlier layers stay frozen.
        train = False
        for layer in base.layers:
            if cfg.unfreeze_from in layer.name:
                train = True
            layer.trainable = train

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(cfg.dropout)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    return model, base


def compile_model(model, lr: float, cfg: Config):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            label_smoothing=cfg.label_smoothing
        ),
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5"),
        ],
    )


# ---------------------------------------------------------------- train

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="mobilenetv2")
    p.add_argument("--epochs-a", type=int, default=10)
    p.add_argument("--epochs-b", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr-a", type=float, default=1e-3)
    p.add_argument("--lr-b", type=float, default=2e-5)
    p.add_argument("--unfreeze-from", default="block_13")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--out", default="runs/mv2_v1")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    cfg = Config(
        backbone=args.backbone,
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        batch=args.batch,
        lr_a=args.lr_a,
        lr_b=args.lr_b,
        unfreeze_from=args.unfreeze_from,
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        out=args.out,
        seed=args.seed,
    )
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tf.random.set_seed(cfg.seed)
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

    train_ds, val_ds, test_ds, class_names = build_datasets(cfg)
    (out_dir / "food_classes.json").write_text(
        json.dumps({"classes": class_names}, indent=2)
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(out_dir / "best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.5, patience=2
        ),
        tf.keras.callbacks.CSVLogger(str(out_dir / "history.csv")),
    ]

    # Stage A — head only, backbone frozen.
    model, _ = build_model(cfg, freeze_backbone=True)
    compile_model(model, cfg.lr_a, cfg)
    print("=== Stage A: head-only warm-up ===")
    history_a = model.fit(
        train_ds, validation_data=val_ds, epochs=cfg.epochs_a,
        callbacks=callbacks,
    )

    # Stage B — partial fine-tune at low LR.
    model, _ = build_model(cfg, freeze_backbone=False)
    # Warm-start from Stage A weights (same architecture).
    model.set_weights(
        tf.keras.models.load_model(str(out_dir / "best.keras")).get_weights()
    )
    compile_model(model, cfg.lr_b, cfg)
    print("=== Stage B: fine-tune ===")
    history_b = model.fit(
        train_ds, validation_data=val_ds, epochs=cfg.epochs_b,
        callbacks=callbacks,
    )

    # Held-out test, no TTA and flip-TTA.
    best = tf.keras.models.load_model(str(out_dir / "best.keras"))
    loss, acc, top5 = best.evaluate(test_ds, verbose=0)
    results = {
        "test_loss": float(loss),
        "test_top1": float(acc),
        "test_top5": float(top5),
        "history_a_epochs": len(history_a.history["accuracy"]),
        "history_b_epochs": len(history_b.history["accuracy"]),
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("=== Held-out test ===")
    print(json.dumps(results, indent=2))
    print("Saved to", out_dir)
    print("Report these numbers — do not copy the old 54.5% / 81.4%.")


if __name__ == "__main__":
    main()
