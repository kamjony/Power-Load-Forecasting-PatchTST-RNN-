# src/preprocessing.py
# Split, Scale, Sliding windows

# ============================================
# Train/val/test split & normalization
# ============================================

import numpy as np
from sklearn.preprocessing import StandardScaler

from .config import INPUT_WINDOW, OUTPUT_WINDOW, FEATURE_COLS, TARGET_COL

def train_val_test_split(values, train_ratio=0.7, val_ratio=0.15):
    n_total = len(values)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_vals = values[:n_train]
    val_vals = values[n_train:n_train + n_val]
    test_vals = values[n_train + n_val:]

    print("Train/Val/Test lengths:", len(train_vals), len(val_vals), len(test_vals))
    return train_vals, val_vals, test_vals

def scale_data(train_vals, val_vals, test_vals):
    # Scale features using StandardScaler fitted only on TRAIN set
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_vals)
    val_scaled = scaler.transform(val_vals)
    test_scaled = scaler.transform(test_vals)

    target_idx = FEATURE_COLS.index(TARGET_COL)
    # We'll need the target mean & std for inverse-transforming predictions
    target_mean = scaler.mean_[target_idx]
    target_std = scaler.scale_[target_idx]

    return (
        train_scaled,
        val_scaled,
        test_scaled,
        target_idx,
        target_mean,
        target_std,
        scaler,
    )

# ==========================================
# Sliding window 
# ==========================================

def create_sequences(data, input_len, output_len, target_col_index):
    """
    data: 2D numpy array [time, features], already scaled
    Returns:
      X: [num_samples, input_len, num_features]
      y: [num_samples, output_len]  (only target feature)
    """
    X, y = [], []
    num_timesteps = len(data)

    for start in range(num_timesteps - input_len - output_len + 1):
        end = start + input_len
        out_end = end + output_len

        x_seq = data[start:end]                        # [input_len, features]
        y_seq = data[end:out_end, target_col_index]    # [output_len]

        X.append(x_seq)
        y.append(y_seq)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y