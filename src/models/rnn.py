# src/models/rnn.py

# ===========================
# 6. RNN (LSTM)
# ===========================

import torch.nn as nn
from ..config import OUTPUT_WINDOW

class RNNModel(nn.Module):

    """
    Simple many-to-one LSTM:
      Input: sequence of shape [batch, input_len, num_features]
      Output: vector of length OUTPUT_WINDOW (next 24 hours)
    We take the last hidden state and feed it through a linear layer.
    """
    def __init__(self, input_size, hidden_size = 16, num_layers = 1, 
                 output_size=OUTPUT_WINDOW):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(0.2) # dropout on hidden before fc
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        out, _= self.lstm(x)
        # out: [batch, seq_len, hidden_size]
        # we take the last time step output
        last_hidden = out[:, -1, :]     # [batch, hidden_size]
        last_hidden = self.dropout(last_hidden)
        predictions = self.fc(last_hidden)  # [batch, output_size]
        return predictions

