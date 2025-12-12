# src/config.py
# Constants

import torch
import numpy as np
import random

SEED = 42

# ----------------
# Global settings
# ----------------
INPUT_WINDOW = 168   # how many past hours you look at -- 168 hrs (1 week) -Only PatchTST
OUTPUT_WINDOW = 24   # how many future hours you predict (next day/predict next 24 hrs)
BATCH_SIZE = 64
NUM_EPOCHS_RNN = 200        
NUM_EPOCHS_PATCH = 200     
LEARNING_RATE_RNN = 5e-4
LEARNING_RATE_PATCH = 1e-4

# Features: target + other power variables + time encodings
FEATURE_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

# Target: total active power
TARGET_COL = "Global_active_power"

def get_device_and_seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    return device