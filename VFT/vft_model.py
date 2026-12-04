# vft_model.py - Vision Field Transformer (VFT)
from __future__ import annotations
import torch
import torch.nn as nn


# =========================================================
# VFTransformer (two-layer Transformer encoder)
# =========================================================
class VFTransformer(nn.Module):
    """
    Vision Field Transformer (SI Note S6).
    
    Input:  B×3×65×65  (VF normal patch)
    Output: B×P×P      (EA logits, P=100)
    
    Architecture:
    1. Patch embedding: the 65×65 patch is split into 13×13 = 169 patches (5×5 each)
    2. Token embedding: each patch is embedded as a d_model-dimensional vector
    3. Transformer encoder: stacked self-attention layers let the tokens interact
    4. Center token: the central token is taken as the local geometric feature f(u)
    5. Direction decoding: direction codes c_k give the visibility of each direction
    
    Interpretability:
    - the attention weights show which neighbourhood positions the model attends to
    - the direction codes c_k relate each direction to the local geometric feature
    
    Equations (SI Note S6):
    - f(u) = Transformer output at center token
    - EA_k(u) = sigmoid(c_k^T f(u))
    """

    def __init__(
        self,
        phi_num: int = 100,
        in_ch: int = 3,
        d_model: int = 128,      # feature dimension
        n_heads: int = 4,
        n_layers: int = 2,       # two encoder layers
        patch_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.P = int(phi_num)
        self.d_model = d_model
        self.patch_size = patch_size
        
        # number of patches: 65 // 5 = 13, 13×13 = 169 tokens
        self.n_patches = (65 // patch_size) ** 2  # 169
        self.grid_size = 65 // patch_size  # 13
        self.center_idx = (self.grid_size // 2) * self.grid_size + (self.grid_size // 2)  # index of the central token
        
        # Patch embedding as a Conv2d
        # input (B, 3, 65, 65) -> (B, d_model, 13, 13) -> (B, 169, d_model)
        self.patch_embed = nn.Conv2d(in_ch, d_model, kernel_size=patch_size, stride=patch_size)
        
        # positional encoding (learned)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Transformer encoder (interaction between the tokens)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        
        # Layer Norm
        self.norm = nn.LayerNorm(d_model)
        
        # direction codes c_k (learned): (P*P, d_model)
        # one d_model-dimensional code vector per direction
        self.direction_codes = nn.Parameter(torch.zeros(self.P * self.P, d_model))
        nn.init.trunc_normal_(self.direction_codes, std=0.02)
        
        # output projection of the central token
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialise the weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, 65, 65)
        return: (B, P, P) logits
        """
        B = x.shape[0]
        
        # 1. Patch Embedding
        # (B, 3, 65, 65) -> (B, d_model, 13, 13) -> (B, d_model, 169) -> (B, 169, d_model)
        tokens = self.patch_embed(x)  # (B, d_model, 13, 13)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, 169, d_model)
        
        # 2. Add the positional encoding
        tokens = tokens + self.pos_embed
        
        # 3. Transformer Encoder
        tokens = self.transformer(tokens)  # (B, 169, d_model)
        tokens = self.norm(tokens)
        
        # 4. Central token as the local geometric feature f(u)
        # f(u) = attention summary
        center_feat = tokens[:, self.center_idx, :]  # (B, d_model)
        center_feat = self.out_proj(center_feat)  # (B, d_model)
        
        # 5. Visibility logits of every direction
        # EA_k(u) = sigmoid(c_k^T f(u))
        # logits = c_k^T f(u), shape: (B, P*P)
        logits = torch.matmul(center_feat, self.direction_codes.T)  # (B, P*P)
        
        return logits.view(B, self.P, self.P)
