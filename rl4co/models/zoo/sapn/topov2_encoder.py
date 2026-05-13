"""Topology-Aware Attention Encoder V2 — Parameter-Efficient.

Same core idea as Topo V1 (dual-space: euclidean + topological, gate fusion),
but with parameter budget matched to POMO-floor (~1.29M).

Changes from V1:
  1. FFN hidden: 512 → 384 (saves 196K across 6 layers)
  2. Gate: Linear(2D,D) → scalar per-head gate (saves 192K across 6 layers)
     gate_h = σ(α_h)  where α_h is a learnable scalar per head
     This is simpler but sufficient — the gate just needs to learn
     "how much topo info to mix in" per head, not per-token.
  3. Topo V: full Linear(D,D) → low-rank Linear(D,r) + Linear(r,D) (saves ~65K)

Total savings: ~453K → brings 1.59M down to ~1.29M.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


def compute_topo_distance(td):
    """Precompute topology distance matrix [B, N, N]."""
    locs = td["locs"]
    floor_id = td["floor_id"]
    B, N, _ = locs.shape

    euc_dist = (locs.unsqueeze(2) - locs.unsqueeze(1)).norm(dim=-1)

    hub_mask = (floor_id == 0)
    L = hub_mask[0].sum().item()
    hub_locs = locs[hub_mask].reshape(B, L, 2)

    d_to_hub = (locs.unsqueeze(2) - hub_locs.unsqueeze(1)).norm(dim=-1)
    d_from_hub = d_to_hub.transpose(1, 2)
    topo_dist = (d_to_hub.unsqueeze(-1) + d_from_hub.unsqueeze(1)).min(dim=2).values

    same_floor = (floor_id.unsqueeze(2) == floor_id.unsqueeze(1))
    return torch.where(same_floor, euc_dist, topo_dist)


class TopoV2Layer(nn.Module):
    """Topo layer with parameter-efficient gate and low-rank topo V."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=384,
                 topo_rank=32, normalization="instance"):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Standard MHA (euclidean space)
        self.euc_attn = MultiHeadAttention(embed_dim, num_heads)

        # Topo attention: low-rank V projection
        self.topo_v_down = nn.Linear(embed_dim, topo_rank, bias=False)
        self.topo_v_up = nn.Linear(topo_rank, embed_dim, bias=False)
        self.tau = nn.Parameter(torch.tensor(1.0))

        # Per-head scalar gate (just num_heads params!)
        self.gate_logit = nn.Parameter(torch.zeros(num_heads))

        self.attn_norm = Normalization(embed_dim, normalization)

        # Smaller FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, topo_dist: Tensor) -> Tensor:
        B, N, D = h.shape
        H = self.num_heads
        d = self.head_dim

        # Euclidean attention
        h_euc = self.euc_attn(h)  # [B, N, D]

        # Topo attention (no Q/K projection, just distance-based weights)
        tau = self.tau.clamp(min=0.01)
        topo_weights = torch.softmax(-topo_dist / tau, dim=-1)  # [B, N, N]
        v_topo = self.topo_v_up(self.topo_v_down(h))  # [B, N, D] (low-rank)
        h_topo = torch.matmul(topo_weights, v_topo)  # [B, N, D]

        # Per-head scalar gate
        gate = torch.sigmoid(self.gate_logit)  # [H]
        gate = gate.view(1, 1, H, 1)  # broadcast: [1, 1, H, 1]

        h_euc_heads = h_euc.view(B, N, H, d)
        h_topo_heads = h_topo.view(B, N, H, d)
        h_fused = ((1 - gate) * h_euc_heads + gate * h_topo_heads).view(B, N, D)

        h = self.attn_norm(h + h_fused)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class TopoV2Encoder(nn.Module):
    """Parameter-efficient topology-aware encoder (~1.29M params)."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=384, topo_rank=32,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            TopoV2Layer(embed_dim, num_heads, ff_hidden, topo_rank, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        topo_dist = compute_topo_distance(td)

        h = init_h
        for layer in self.layers:
            h = layer(h, topo_dist)

        return h, init_h
