# src/plots.py

import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (10, 4)


def _maybe_mkdir(save_path: str | None):
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)


# =========================================================
# 1. Training curves for BOTH models
# =========================================================

def plot_loss_curves(
    rnn_train_losses,
    rnn_val_losses,
    patch_train_losses,
    patch_val_losses,
    save_path=None,
):
    """
    Plot training & validation loss for RNN and PatchTST on one figure.
    """
    _maybe_mkdir(save_path)

    epochs_rnn = range(1, len(rnn_train_losses) + 1)
    epochs_patch = range(1, len(patch_train_losses) + 1)

    plt.figure()

    # RNN
    plt.plot(epochs_rnn, rnn_train_losses, label="RNN Train MSE", linestyle="-")
    plt.plot(epochs_rnn, rnn_val_losses, label="RNN Val MSE", linestyle="--")

    # PatchTST
    plt.plot(epochs_patch, patch_train_losses, label="PatchTST Train MSE", linestyle="-")
    plt.plot(epochs_patch, patch_val_losses, label="PatchTST Val MSE", linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training & Validation Loss (RNN vs PatchTST)")
    plt.legend()
    plt.grid(True)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# =========================================================
# 2. Example 24-hour forecast (True vs RNN vs PatchTST vs Naive)
# =========================================================

def plot_example_forecast(
    horizons,
    true_24h,
    rnn_pred,
    patch_pred,
    naive_pred=None,
    save_path=None,
):
    """
    Plot one example 24-hour forecast for all models.

    Args:
        horizons:   array-like, e.g. np.arange(24)
        true_24h:   (24,)
        rnn_pred:   (24,)
        patch_pred: (24,)
        naive_pred:(24,) or None
    """
    _maybe_mkdir(save_path)

    plt.figure()
    plt.plot(horizons, true_24h, marker="o", label="True load (kW)")
    plt.plot(horizons, rnn_pred, marker="x", label="RNN forecast")
    plt.plot(horizons, patch_pred, marker="s", label="PatchTST forecast")

    if naive_pred is not None:
        plt.plot(horizons, naive_pred, marker="^", label="Naive (last value)")

    plt.xlabel("Forecast horizon (hours ahead)")
    plt.ylabel("Global active power (kW)")
    plt.title("24-hour ahead forecast: True vs Models")
    plt.legend()
    plt.grid(True)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# =========================================================
# 3. MAE per forecast horizon (1–24 hours)
# =========================================================

def plot_horizon_mae(
    horizons,
    rnn_mae_h,
    patch_mae_h,
    naive_mae_h=None,
    save_path=None,
):
    """
    Plot MAE for each forecast horizon for all models.
    """
    _maybe_mkdir(save_path)

    plt.figure()
    plt.plot(horizons, rnn_mae_h, marker="o", label="RNN MAE")
    plt.plot(horizons, patch_mae_h, marker="s", label="PatchTST MAE")

    if naive_mae_h is not None:
        plt.plot(horizons, naive_mae_h, marker="^", label="Naive MAE")

    plt.xlabel("Forecast horizon (hours ahead)")
    plt.ylabel("MAE (kW)")
    plt.title("MAE per Forecast Horizon (1–24 hours)")
    plt.grid(True)
    plt.legend()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# =========================================================
# 4. Scatter: True vs Predicted for RNN & PatchTST
# =========================================================

def plot_scatter_true_vs_pred(
    rnn_trues,
    rnn_preds,
    patch_trues,
    patch_preds,
    save_path=None,
):
    """
    Scatter plots of True vs Predicted for RNN and PatchTST.
    """
    _maybe_mkdir(save_path)

    # Flatten
    rnn_true_flat = rnn_trues.flatten()
    rnn_pred_flat = rnn_preds.flatten()
    patch_true_flat = patch_trues.flatten()
    patch_pred_flat = patch_preds.flatten()

    # Common axis range
    all_true = np.concatenate([rnn_true_flat, patch_true_flat])
    all_pred = np.concatenate([rnn_pred_flat, patch_pred_flat])
    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max())

    plt.figure(figsize=(10, 4))

    # RNN
    plt.subplot(1, 2, 1)
    plt.scatter(rnn_true_flat, rnn_pred_flat, s=5, alpha=0.3)
    plt.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
    plt.xlabel("True Global Active Power (kW)")
    plt.ylabel("Predicted (kW)")
    plt.title("RNN: True vs Predicted")
    plt.grid(True)

    # PatchTST
    plt.subplot(1, 2, 2)
    plt.scatter(patch_true_flat, patch_pred_flat, s=5, alpha=0.3)
    plt.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
    plt.xlabel("True Global Active Power (kW)")
    plt.ylabel("Predicted (kW)")
    plt.title("PatchTST: True vs Predicted")
    plt.grid(True)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
