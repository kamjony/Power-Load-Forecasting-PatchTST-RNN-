# src/models/patchtst.py

import torch
import torch.nn as nn
from ..config import OUTPUT_WINDOW, INPUT_WINDOW

# ===========================================
# 7. Patch-based Transformer (PatchTST)
# ===========================================

class PatchTST(nn.Module):
    """
    Patch-based Transformer model inspired by PatchTST (multivariate version).

    Input:  x of shape [B, L, C]
              B = batch size
              L = input_len (e.g., 168 hours)
              C = number of features (e.g., 13)

    Steps:
      1) InstanceNorm over time for each feature.
      2) Split the sequence into overlapping patches along the time dimension.
      3) Flatten each patch [patch_len, C] → vector of size patch_len * C.
      4) Linear projection to d_model → patch tokens.
      5) Add learnable positional embeddings over patches.
      6) Transformer encoder over patch tokens.
      7) Mean-pool over patches.
      8) Linear head → next OUTPUT_WINDOW steps for the target.
    """
    def __init__(
        self,
        input_size,      # C: num features
        input_len=INPUT_WINDOW,       # L: input window length
        patch_len=12,    # patch length along time
        stride=6,       # stride between patches (12 => 50% overlap)
        d_model=128,     # embedding dimension
        n_heads=4,
        num_layers=2,
        dropout=0.1,
        output_size=OUTPUT_WINDOW,  # forecasting horizon
        use_instancenorm=True,
        dim_feedforward=256,
    ):
        super().__init__()
        self.input_size = input_size
        self.input_len = input_len
        self.patch_len = patch_len
        self.stride = stride

        # 1. Optional InstanceNorm1d over time, per feature
        #    We'll apply this to [B, C, L].
        self.use_instancenorm = use_instancenorm
        if use_instancenorm:
            self.inst_norm = nn.InstanceNorm1d(input_size, affine=False)
        else:
            self.inst_norm = None

        # 2. Compute number of patches
        #    num_patches = floor((L - patch_len) / stride) + 1
        self.num_patches = 1 + (input_len - patch_len) // stride

        # 3. Patch projection: flatten [patch_len, C] -> patch_len * C
        patch_dim = patch_len * input_size
        self.patch_proj = nn.Linear(patch_dim, d_model)

         # 4. Learnable positional embeddings for each patch position
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.num_patches, d_model)
        )

        # 5. Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 6. Forecasting head
        self.head = nn.Linear(d_model, output_size)

        # 7. Nice initializations
        nn.init.xavier_uniform_(self.patch_proj.weight)
        nn.init.zeros_(self.patch_proj.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """
        x: [B, L, C]
        returns: [B, output_size]
        """
        B, L, C = x.shape
        assert L == self.input_len
        assert C == self.input_size

        # 1. Optional InstanceNorm over time per feature
        if self.use_instancenorm:
            # [B, L, C] -> [B, C, L]
            x = x.permute(0, 2, 1)
            x = self.inst_norm(x)       # [B, C, L]
            x = x.permute(0, 2, 1)      # back to [B, L, C]

        # 2. Extract patches along the time dimension
        patches = []
        for start in range(0, L - self.patch_len + 1, self.stride):
            end = start + self.patch_len
            p = x[:, start:end, :]           # [B, patch_len, C]
            p = p.reshape(B, -1)             # [B, patch_len * C]
            patches.append(p)

        # Stack patches along patch dimension: [B, num_patches, patch_len * C]
        patches = torch.stack(patches, dim=1)
        # 3. Linear projection to d_model
        tokens = self.patch_proj(patches)    # [B, num_patches, d_model]

        # 4. Add positional embeddings
        tokens = tokens + self.pos_embedding[:, :self.num_patches, :]

        # 5. Transformer encoder
        encoded = self.transformer(tokens)   # [B, num_patches, d_model]

        # 6. Mean-pool over patch tokens
        pooled = encoded.mean(dim=1)         # [B, d_model]

        # 7. Prediction head
        out = self.head(pooled)              # [B, output_size]
        return out
