# main.py
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

from src.config import (
    FEATURE_COLS,
    TARGET_COL,
    INPUT_WINDOW,
    OUTPUT_WINDOW,
    NUM_EPOCHS_RNN,
    NUM_EPOCHS_PATCH,
    LEARNING_RATE_RNN,
    LEARNING_RATE_PATCH,
    get_device_and_seed,
)
from src.data_loading import load_raw_uci, build_hourly_features
from src.preprocessing import (
    train_val_test_split,
    scale_data,
    create_sequences,
)

from src.plots import (
    plot_loss_curves,
    plot_example_forecast,
    plot_horizon_mae,
    plot_scatter_true_vs_pred,
)


from src.dataset import create_dataloaders
from src.models.rnn import RNNModel
from src.models.patchtst import PatchTST
from src.models.baselines import compute_naive_baseline
from src.training import train_model
from src.evaluation import evaluate_model

def main():
    device = get_device_and_seed()

    # 1. Data
    df_raw = load_raw_uci()
    df_hourly = build_hourly_features(df_raw)
    values = df_hourly.values

    # 2. Split + scale
    train_vals, val_vals, test_vals = train_val_test_split(values)
    (
        train_scaled,
        val_scaled,
        test_scaled,
        target_idx,
        target_mean,
        target_std,
        scaler,
    ) = scale_data(train_vals, val_vals, test_vals)

    # 3. Sequences
    X_train, y_train = create_sequences(train_scaled, INPUT_WINDOW, OUTPUT_WINDOW, target_idx)
    X_val, y_val = create_sequences(val_scaled, INPUT_WINDOW, OUTPUT_WINDOW, target_idx)
    X_test, y_test = create_sequences(test_scaled, INPUT_WINDOW, OUTPUT_WINDOW, target_idx)

    # 4. Dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    num_features = len(FEATURE_COLS)

    # 5. RNN baseline
    rnn_model = RNNModel(input_size=num_features)
    rnn_model, rnn_train_losses, rnn_val_losses = train_model(
        rnn_model,
        train_loader,
        val_loader,
        num_epochs=NUM_EPOCHS_RNN,
        lr=LEARNING_RATE_RNN,
        device=device,
        weight_decay=1e-3,
    )

    # 6. PatchTST model
    patch_model = PatchTST(input_size=num_features)
    patch_model, patch_train_losses, patch_val_losses = train_model(
        patch_model,
        train_loader,
        val_loader,
        num_epochs=NUM_EPOCHS_PATCH,
        lr=LEARNING_RATE_PATCH,
        device=device,
        weight_decay=1e-4,
    )

    # ---- Plot training curves for both models ----
    plot_loss_curves(
        rnn_train_losses, rnn_val_losses,
        patch_train_losses, patch_val_losses
    )

    # 7. Evaluation on test set
    rnn_mse, rnn_mae, rnn_preds, rnn_trues = evaluate_model(
        rnn_model, test_loader, target_mean, target_std, device
    )
    patch_mse, patch_mae, patch_preds, patch_trues = evaluate_model(
        patch_model, test_loader, target_mean, target_std, device
    )

    # ---- Naive baseline ----
    naive_mse, naive_mae, naive_preds, naive_trues, naive_mae_h = compute_naive_baseline(
        test_scaled,
        target_idx,
        INPUT_WINDOW,
        OUTPUT_WINDOW,
        target_mean,
        target_std,
    )

    import pandas as pd
    results = pd.DataFrame(
        {
            "Model": ["Naive (last value)", "RNN", "PatchTST"],
            "Test_MSE": [naive_mse, rnn_mse, patch_mse],
            "Test_MAE": [naive_mae, rnn_mae, patch_mae],
        }
    )
    print("=== Test set performance (24-step ahead) ===")
    print(results)

    # 1) Example 24-hour forecast 
    sample_idx = 10
    time_axis = np.arange(OUTPUT_WINDOW)  # 0..23

    true_24h = rnn_trues[sample_idx]      # same as patch_trues[sample_idx] & naive_trues[sample_idx]
    rnn_24h = rnn_preds[sample_idx]
    patch_24h = patch_preds[sample_idx]
    naive_24h = naive_preds[sample_idx]

    plot_example_forecast(
        horizons=time_axis,
        true_24h=true_24h,
        rnn_pred=rnn_24h,
        patch_pred=patch_24h,
        naive_pred=naive_24h,
    )

    # 2) MAE per forecast horizon
    horizons = np.arange(1, OUTPUT_WINDOW + 1)

    # compute RNN/Transformer horizon MAE:
    rnn_mae_h = [
        mean_absolute_error(rnn_trues[:, h], rnn_preds[:, h])
        for h in range(OUTPUT_WINDOW)
    ]
    patch_mae_h = [
        mean_absolute_error(patch_trues[:, h], patch_preds[:, h])
        for h in range(OUTPUT_WINDOW)
    ]

    plot_horizon_mae(
        horizons=horizons,
        rnn_mae_h=rnn_mae_h,
        patch_mae_h=patch_mae_h,
        naive_mae_h=naive_mae_h,
    )

    # 3) Scatter plot
    plot_scatter_true_vs_pred(
        rnn_trues=rnn_trues,
        rnn_preds=rnn_preds,
        patch_trues=patch_trues,
        patch_preds=patch_preds,
    )


if __name__ == "__main__":
    main()
