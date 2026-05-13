"""Topology-Aware Dual-Space Attention Encoder.

Core idea: two parallel attention mechanisms in different metric spaces,
fused via a learned gate.

Space 1 (Euclidean): standard MHA — captures spatial proximity
Space 2 (Topological): attention weights derived from topology distance matrix
    d_topo(i,j) = min_k { dist(i, hub_k) + dist(hub_k, j) }
    Only V projection is learned; Q/K are replaced by the topo distance matrix.

Each layer:
    h_euc = MHA(h)                          # standard
    h_topo = softmax(-d_topo / τ) · V_t(h)  # topo-guided
    gate = σ(W_g · [h_euc; h_topo])
    h = norm(h + gate * h_topo + (1-gate) * h_euc)
    h = norm(h + FFN(h))
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


def compute_topo_distance(td):
    """Precompute topology distance matrix from td.

    d_topo(i, j) = min_k { dist(i, hub_k) + dist(hub_k, j) }

    For same-floor nodes: d_topo = euclidean distance (direct path).
    For cross-floor nodes: must go through an elevator.

    Returns: [B, N, N] float tensor
    """
    locs = td["locs"]          # [B, N, 2]
    floor_id = td["floor_id"]  # [B, N]
    B, N, _ = locs.shape

    # Euclidean distance matrix
    diff = locs.unsqueeze(2) - locs.unsqueeze(1)  # [B, N, N, 2]
    euc_dist = diff.norm(dim=-1)  # [B, N, N]

    # Identify hub (elevator) nodes: floor_id == 0
    hub_mask = (floor_id == 0)  # [B, N]

    # For each node, distance to each hub
    # hub_locs: gather hub locations
    hub_indices = hub_mask.nonzero(as_tuple=False)  # [total_hubs, 2]
    L = hub_mask[0].sum().item()  # num hubs per instance (homogeneous)

    hub_locs = locs[hub_mask].reshape(B, L, 2)  # [B, L, 2]

    # dist(i, hub_k): [B, N, L]
    d_to_hub = (locs.unsqueeze(2) - hub_locs.unsqueeze(1)).norm(dim=-1)

    # dist(hub_k, j): [B, L, N]
    d_from_hub = d_to_hub.transpose(1, 2)  # [B, L, N]

    # d_topo(i, j) = min_k { d_to_hub(i,k) + d_from_hub(k,j) }
    # [B, N, L] + [B, L, N] → need [B, N, L, 1] + [B, 1, L, N] → [B, N, L, N]
    topo_via_hub = d_to_hub.unsqueeze(-1) + d_from_hub.unsqueeze(1)  # [B, N, L, N]
    topo_dist = topo_via_hub.min(dim=2).values  # [B, N, N]

    # Same floor: use euclidean (direct path is shorter)
    same_floor = (floor_id.unsqueeze(2) == floor_id.unsqueeze(1))
    d_topo = torch.where(same_floor, euc_dist, topo_dist)

    return d_topo


class TopoAttnLayer(nn.Module):
    """One layer of Topology-Aware Dual-Space Attention."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Space 1: standard MHA
        self.euc_attn = MultiHeadAttention(embed_dim, num_heads)

        # Space 2: topo attention (only V projection, Q/K from topo distance)
        self.topo_v = nn.Linear(embed_dim, embed_dim)
        self.tau = nn.Parameter(torch.tensor(1.0))  # learnable temperature

        # Gate fusion
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, topo_dist: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            topo_dist: [B, N, N] precomputed topology distance
        """
        # Space 1: standard MHA
        h_euc = self.euc_attn(h)

        # Space 2: topo-guided attention
        # Attention weights from topology distance (no Q/K projection needed)
        tau = self.tau.clamp(min=0.01)
        topo_logits = -topo_dist / tau  # [B, N, N]
        topo_weights = torch.softmax(topo_logits, dim=-1)  # [B, N, N]

        v_topo = self.topo_v(h)  # [B, N, D]
        h_topo = torch.matmul(topo_weights, v_topo)  # [B, N, D]

        # Gate fusion
        gate = self.gate(torch.cat([h_euc, h_topo], dim=-1))
        h_fused = gate * h_topo + (1 - gate) * h_euc

        h = self.attn_norm(h + h_fused)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class TopoAttnEncoder(nn.Module):
    """Encoder with topology-aware dual-space attention."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            TopoAttnLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        topo_dist = compute_topo_distance(td)

        h = init_h
        for layer in self.layers:
            h = layer(h, topo_dist)

        return h, init_h
