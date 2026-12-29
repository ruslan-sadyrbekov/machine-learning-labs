"""Classify six hand signs, keeping each distinct RGB image in just one split."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import h5py
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
SEED = 42


def read(split):
    with h5py.File(HERE / "datasets" / f"{split}_signs.h5", "r") as source:
        x = source[f"{split}_set_x"][:]
        y = source[f"{split}_set_y"][:].reshape(-1)
    if x.shape != (len(y), 64, 64, 3) or x.dtype != np.uint8 or set(y) != set(range(6)):
        raise ValueError("Expected 64×64 RGB images (uint8) and labels 0…5")
    return x, y


def split_labels(y):
    rng = np.random.default_rng(SEED)
    valid = []
    for label in range(6):
        group = np.flatnonzero(y == label)
        valid.extend(rng.permutation(group)[:len(group) // 5])
    return np.setdiff1d(np.arange(len(y)), valid), np.array(valid)


def remove_duplicates(x, y, xt, yt, train, val):
    """Keep the original test examples first, then validation, then training."""
    seen = {}

    def keep(images, labels, indices):
        result = []
        for i in indices:
            pixels = images[i].tobytes()
            if pixels in seen:
                if seen[pixels] != labels[i]:
                    raise ValueError("The same image has conflicting labels")
                continue
            seen[pixels] = labels[i]
            result.append(i)
        return np.array(result, dtype=int)

    test_ids = keep(xt, yt, range(len(yt)))
    val_ids = keep(x, y, val)
    train_ids = keep(x, y, train)
    return train_ids, val_ids, test_ids


def prepare():
    x, y = read("train")
    xt, yt = read("test")
    train, val = split_labels(y)
    test_pixels = {p.tobytes() for p in xt}
    audit = {
        "original_sizes": [len(train), len(val), len(yt)],
        "test_matches_in_train": len(test_pixels & {x[i].tobytes() for i in train}),
        "test_matches_in_validation": len(test_pixels & {x[i].tobytes() for i in val}),
    }
    train, val, test = remove_duplicates(x, y, xt, yt, train, val)
    for targets in (y[train], y[val], yt[test]):
        if set(targets) != set(range(6)):
            raise ValueError("Each split needs examples of all six signs after deduplication")
    audit["unique_sizes"] = [len(train), len(val), len(test)]
    audit["removed"] = sum(audit["original_sizes"]) - sum(audit["unique_sizes"])
    xf = x.astype("float32") / 255
    xtf = xt[test].astype("float32") / 255
    return (xf[train], y[train]), (xf[val], y[val]), (xtf, yt[test]), audit


def build_model():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(64, 64, 3)),
        layers.Conv2D(8, 4, padding="same", activation="relu"),
        layers.MaxPooling2D(4),
        layers.Conv2D(16, 2, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(6, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main(check=False):
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    (x, y), validation, (xt, yt), audit = prepare()
    print(audit, flush=True)
    model = build_model()
    if check:
        loss, _ = model.train_on_batch(x[:8], y[:8])
        probabilities = model(validation[0][:8], training=False).numpy()
        assert np.isfinite(loss) and np.allclose(probabilities.sum(axis=1), 1)
        print("One batch and validation inference passed.")
        return

    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    hist = model.fit(x, y, validation_data=validation, epochs=35,
                     batch_size=32, callbacks=[stop], verbose=0).history
    # Also restore the best epoch when training reaches the 35-epoch limit.
    if stop.best_weights is not None:
        model.set_weights(stop.best_weights)
    pred = np.argmax(model(xt, training=False).numpy(), axis=1)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (yt, pred), 1)
    majority = int(np.bincount(y).argmax())
    report = {
        "audit": audit, "train": len(y), "validation": len(validation[1]), "test": len(yt),
        "seed": SEED, "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
        "epochs": len(hist["loss"]), "validation_loss": float(min(hist["val_loss"])),
        "correct": int((pred == yt).sum()), "test_accuracy": float((pred == yt).mean()),
        "majority_class": majority, "majority_accuracy": float((yt == majority).mean()),
        "matrix_true_by_predicted": cm.tolist(), "tensorflow": tf.__version__,
    }
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Audit splits and run one batch without saving")
    main(parser.parse_args().check)
