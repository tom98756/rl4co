"""Dual-Granularity Encoder v2 — Interleaved Region Injection.

Instead of two parallel streams fused at the end, region information
is injected into the node stream at every layer:

    For each layer:
        h = MHA(h)              # standard full attention
        r = RegionPool(h)       # per-floor pooling + transit aggregation
        h = h + gate * r        # inject region info via learned gate

This way region context participates in node representations from layer 1,
enabling faster convergence than the parallel dual-stream design.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class RegionInjectionLayer(nn.Module):
    """One transformer layer with region injection after MHA.

    1. Standard MHA + norm
    2. Region pooling: per-floor mean → transit cross-attn → per-node region repr
    3. Gated injection: h = h + gate(h, r) * r
    4. FFN + norm
    """

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        # Standard MHA
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # Region pooling
        self.floor_proj = nn.Linear(embed_dim, embed_dim)
        self.transit_attn = nn.MultiheadAttention(
            embed_dim, num_heads=4, batch_first=True
        )

        # Gated injection
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.inject_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, floor_id: Tensor, transit_mask: Tensor,
                max_floor: int, num_transit: int) -> Tensor:
        B, N, D = h.shape

        # 1. Standard MHA
        h = self.attn_norm(h + self.attn(h))

        # 2. Region pooling
        # Per-floor mean (vectorised)
        floor_sums = torch.zeros(B, max_floor + 1, D, device=h.device)
        floor_cnts = torch.zeros(B, max_floor + 1, 1, device=h.device)
        # Exclude transit nodes from floor pools
        pool_fid = floor_id.clone()
        pool_fid[transit_mask] = 0  # transit → floor 0 (will be overwritten)
        for f in range(1, max_floor + 1):
            mask_f = (pool_fid == f).float().unsqueeze(-1)  # [B, N, 1]
            floor_sums[:, f] = (h * mask_f).sum(dim=1)
            floor_cnts[:, f] = mask_f.sum(dim=1)
        floor_cnts = floor_cnts.clamp(min=1)
        floor_reprs = self.floor_proj(floor_sums / floor_cnts)  # [B, K+1, D]

        # Transit nodes aggregate floor representations
        L = num_transit
        transit_h = h[transit_mask].reshape(B, L, D)
        transit_agg, _ = self.transit_attn(transit_h, floor_reprs, floor_reprs)
        global_repr = transit_agg.mean(dim=1, keepdim=True)  # [B, 1, D]

        # Per-node region repr: own floor repr + global
        floor_idx = floor_id.clamp(0, max_floor).unsqueeze(-1).expand(B, N, D)
        node_floor = floor_reprs.gather(1, floor_idx)  # [B, N, D]
        region_repr = node_floor + global_repr.expand(B, N, D)

        # 3. Gated injection
        gate = self.gate(torch.cat([h, region_repr], dim=-1))
        h = self.inject_norm(h + gate * region_repr)

        # 4. FFN
        h = self.ffn_norm(h + self.ffn(h))

        return h


class InterleavedDualEncoder(nn.Module):
    """Encoder with interleaved region injection at every layer."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            RegionInjectionLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]  # [B, N]
        transit_mask = (floor_id == 0)  # [B, N]
        max_floor = floor_id.max().item()
        num_transit = transit_mask[0].sum().item()

        h = init_h
        for layer in self.layers:
            h = layer(h, floor_id, transit_mask, max_floor, num_transit)

        return h, init_h
