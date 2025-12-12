# src/training.py

import torch
import torch.nn as nn

# =======================
# Training
# =======================

def train_model(model, train_loader, val_loader, num_epochs, lr, device, weight_decay=0.0):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_state_dict = None

    for epoch in range(num_epochs):
        # ---- Training ----
        model.train()
        running_train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * X_batch.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        # ---- Validation ----
        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                running_val_loss += loss.item() * X_batch.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        scheduler.step(epoch_val_loss)
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        print(
            f"Epoch {epoch+1:02d}/{num_epochs} | "
            f"Train MSE: {epoch_train_loss:.5f} | "
            f"Val MSE: {epoch_val_loss:.5f}"
        )

        # 🔹 Track the best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state_dict = model.state_dict()

    # Load the best weights before returning
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, train_losses, val_losses
