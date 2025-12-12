# src/models/baselines.py

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ..config import OUTPUT_WINDOW

def compute_naive_baseline(
    test_scaled,
    target_idx,
    input_window,
    output_window,
    target_mean,
    target_std,
):
    """
    Naive baseline: for each sample, predict that the next 24 hours
    are equal to the last observed hour in the input window.
    """
    num_timesteps = test_scaled.shape[0]
    num_samples = num_timesteps - input_window - output_window + 1

    naive_trues_scaled = []
    naive_preds_scaled = []

    for start in range(num_samples):
        end = start + input_window
        out_end = end + output_window

        window = test_scaled[start:end]              # [input_window, features]
        future = test_scaled[end:out_end]            # [output_window, features]

        last_val_scaled = window[-1, target_idx]     # scalar
        y_true_scaled = future[:, target_idx]        # [output_window]
        y_pred_scaled = np.full_like(y_true_scaled, last_val_scaled)

        naive_trues_scaled.append(y_true_scaled)
        naive_preds_scaled.append(y_pred_scaled)

    naive_trues_scaled = np.stack(naive_trues_scaled).astype(np.float32)
    naive_preds_scaled = np.stack(naive_preds_scaled).astype(np.float32)

    # Unscale
    naive_trues = naive_trues_scaled * target_std + target_mean
    naive_preds = naive_preds_scaled * target_std + target_mean

    mse = mean_squared_error(naive_trues.flatten(), naive_preds.flatten())
    mae = mean_absolute_error(naive_trues.flatten(), naive_preds.flatten())

    # Horizon-wise MAE
    naive_mae_h = []
    for h in range(output_window):
        naive_mae_h.append(mean_absolute_error(naive_trues[:, h], naive_preds[:, h]))

    naive_mae_h = np.array(naive_mae_h, dtype=np.float32)

    return mse, mae, naive_preds, naive_trues, naive_mae_h
