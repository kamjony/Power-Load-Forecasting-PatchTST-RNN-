# src/evaluation.py

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch

# ============================
# 9. Evaluation & benchmarking
# ============================

def evaluate_model(model, data_loader, target_mean, target_std, device):
    """
    Returns:
      mse, mae, preds_unscaled, trues_unscaled
      where preds/trues are shape [num_samples, OUTPUT_WINDOW]
    """
    model.eval()
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(X_batch)  # [batch, OUTPUT_WINDOW]

            # move to CPU NumPy
            all_preds.append(y_pred.cpu().numpy())
            all_trues.append(y_batch.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    trues = np.concatenate(all_trues, axis=0)

    # inverse scaling for the target
    preds_unscaled = preds * target_std + target_mean
    trues_unscaled = trues * target_std + target_mean

    mse = mean_squared_error(trues_unscaled.flatten(), preds_unscaled.flatten())
    mae = mean_absolute_error(trues_unscaled.flatten(), preds_unscaled.flatten())

    return mse, mae, preds_unscaled, trues_unscaled