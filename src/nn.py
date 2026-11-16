"""Keras helpers shared by every neural-network experiment (Geron ch. 10-11).

Imported only by the methods that need it, so the scikit-learn experiments never pay
TensorFlow's start-up time.

Training recipe (same for every network, so results are comparable):
  1. Train on the TRAINING split, watching loss on the VALIDATION split; early stopping
     finds the epoch where validation loss is lowest.
  2. Re-seed, rebuild, and retrain from scratch on train + validation (train_full) for
     exactly that many epochs, like every scikit-learn model in this project.
  The test set is never seen during either phase.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's info messages

import keras  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def seed_keras(seed: int) -> None:
    """Seeds Python, NumPy and the backend in one call, and asks TensorFlow for
    deterministic ops so a rerun with the same seed gives the same numbers."""
    keras.utils.set_random_seed(seed)
    if keras.backend.backend() == "tensorflow":
        import tensorflow as tf
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass


def mlp(n_inputs: int, n_outputs: int = 1, hidden=(128, 64), dropout=0.1,
        lr=1e-3, task="regression") -> keras.Model:
    """Fully connected network: Dense -> ReLU -> Dropout per hidden layer.
    He initialization suits ReLU (Geron ch. 11, 'Glorot and He Initialization').
    Regression: one linear output, MSE loss. Classification: softmax output,
    sparse categorical cross-entropy (labels given as integers)."""
    layers = [keras.Input((n_inputs,))]
    for h in hidden:
        layers += [keras.layers.Dense(h, activation="relu", kernel_initializer="he_normal"),
                   keras.layers.Dropout(dropout)]
    if task == "regression":
        layers.append(keras.layers.Dense(n_outputs))
        loss = "mse"
    else:
        layers.append(keras.layers.Dense(n_outputs, activation="softmax"))
        loss = "sparse_categorical_crossentropy"
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss)
    return model


def train_two_phase(build, X_train, y_train, X_val, y_val, X_full, y_full, seed,
                    max_epochs=200, batch_size=512, patience=15, sample_weight_full=None,
                    sample_weight_train=None, sample_weight_val=None):
    """The recipe in the module docstring. `build()` must return a fresh compiled model.
    Optional sample weights (e.g. balanced class weights) apply to each phase's
    training data and to the validation loss used for early stopping.
    Returns (final model, info dict with best_epoch and the phase-1 loss history)."""
    seed_keras(seed)
    model = build()
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    val = (X_val, y_val) if sample_weight_val is None else (X_val, y_val, sample_weight_val)
    hist = model.fit(X_train, y_train, validation_data=val,
                     epochs=max_epochs, batch_size=batch_size, callbacks=[stop],
                     sample_weight=sample_weight_train, verbose=0, shuffle=True)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1

    seed_keras(seed)
    final = build()
    final.fit(X_full, y_full, epochs=best_epoch, batch_size=batch_size,
              sample_weight=sample_weight_full, verbose=0, shuffle=True)
    info = {"best_epoch": best_epoch, "max_epochs": max_epochs, "batch_size": batch_size,
            "patience": patience, "history": hist.history}
    return final, info


def save_learning_curve(history: dict, best_epoch: int, title: str, path,
                        ylabel: str = "loss (MSE, normalized power)") -> None:
    """Training vs validation loss per epoch (the spec's 'learning curve').
    The gap between the two lines shows over-fitting; the dashed line marks the
    epoch early stopping chose."""
    fig = Figure(figsize=(6.5, 4))
    ax = fig.subplots()
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="training loss")
    ax.plot(epochs, history["val_loss"], label="validation loss")
    ax.axvline(best_epoch, color="grey", ls="--", lw=1, label=f"best epoch = {best_epoch}")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
