# src/dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
from .config import BATCH_SIZE

# ===========================
# Dataset
# ===========================

class SequenceDataset(Dataset):
    """
    Simple PyTorch Dataset for (X, y) time-series sequences.
    X: [num_samples, input_len, num_features]
    y: [num_samples, output_len]
    """
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)   # convert to tensors
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
# ===========================
# Dataloader
# ===========================
    
def create_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test):
    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)
    test_ds = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                            shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE,
                             shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader