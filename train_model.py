"""
Train a TensorFlow classifier on the collected ISL landmark CSV files.

Each file dataset/<LABEL>.csv contains rows of 63 floats.
Output:
  model/isl_model.h5
  model/labels.txt
"""

import glob
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

DATASET_DIR = "dataset"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "isl_model.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")


def load_dataset():
    files = sorted(glob.glob(os.path.join(DATASET_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found in {DATASET_DIR}/. "
                         f"Run collect_dataset.py first.")

    X, y, labels = [], [], []
    for idx, path in enumerate(files):
        label = os.path.splitext(os.path.basename(path))[0]
        labels.append(label)
        df = pd.read_csv(path, header=None)
        X.append(df.values.astype(np.float32))
        y.append(np.full(len(df), idx, dtype=np.int64))
        print(f"[INFO] {label}: {len(df)} samples")

    X = np.concatenate(X)
    y = np.concatenate(y)
    return X, y, labels


def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    X, y, labels = load_dataset()
    print(f"[INFO] Dataset: {X.shape}, classes={len(labels)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = build_model(X.shape[1], len(labels))
    model.summary()

    cb = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=120, batch_size=32, callbacks=cb, verbose=2,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[RESULT] Test accuracy: {acc*100:.2f}%")

    model.save(MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))
    print(f"[INFO] Saved model -> {MODEL_PATH}")
    print(f"[INFO] Saved labels -> {LABELS_PATH}")


if __name__ == "__main__":
    main()
