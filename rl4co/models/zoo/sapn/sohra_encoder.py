"""Second-Order Hub-Routed Attention (SOHRA) Encoder.

Core idea: Extract second-order topological paths from standard MHA's
attention weights — no extra Q/K/V, no extra softmax, no gate.

Within each standard MHA:
  A = softmax(QK^T/√d)              # standard attention [B, H, N, N]
  A_to_hub   = A[:,:,:,hub_idx]     # [B, H, N, L]
  A_from_hub = A[:,:,hub_idx,:]     # [B, H, L, N]
  A_topo = A_to_hub @ A_from_hub    # [B, H, N, N] second-order path via hubs
  A_final = (1-λ) * A + λ * A_topo  # blend at attention level, BEFORE applying to V
  out = A_final @ V

λ is a fixed hyperparameter (not learned), so:
  - Zero extra parameters vs standard AM
  - Gradient flows directly through A_topo → A → QK (no gate bottleneck)
  - A_topo modifies WHAT the model attends to, not a separate output path

This is structurally dual to topo_dist(i,j) = min_k{d(i,hub_k)+d(hub_k,j)}:
  - topo_dist: min-sum in distance space
  - A_topo: sum-product in probability space
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class SOHRALayer(nn.Module):
    """MHA with second-order hub-routed attention blending."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance", topo_lambda=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.embed_dim = embed_dim
        self.topo_lambda = topo_lambda

        # Standard MHA projections (same as AM)
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        # Standard QKV
        qkv = self.Wqkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)  # [B, H, N, d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard attention weights
        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)  # [B, H, N, N]

        # Second-order hub-routed path
        A_to_hub = A[:, :, :, hub_idx]      # [B, H, N, L]
        A_from_hub = A[:, :, hub_idx, :]     # [B, H, L, N]
        A_topo = A_to_hub @ A_from_hub       # [B, H, N, N]

        # Row-normalize A_topo
        A_topo = A_topo / (A_topo.sum(dim=-1, keepdim=True) + 1e-8)

        # Blend at attention level — gradient flows directly to QK
        lam = self.topo_lambda
        A_final = (1 - lam) * A + lam * A_topo

        out = (A_final @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)

        h = self.attn_norm(h + out)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class SOHRAEncoder(nn.Module):
    """Second-Order Hub-Routed Attention Encoder.

    Drop-in replacement for AM encoder. Zero extra parameters.
    """

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None, topo_lambda=0.2):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SOHRALayer(embed_dim, num_heads, ff_hidden, normalization,
                       topo_lambda=topo_lambda)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        hub_idx = (td["floor_id"][0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_idx)

        return h, init_h
