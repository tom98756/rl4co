"""Dual-Granularity Embedding Encoder — minimal version.

Two parallel streams:
  Stream 1 (node-level): standard full MHA (same as AM/POMO)
  Stream 2 (region-level): per-floor pooling → transit aggregation → broadcast

Final node representation = project(concat(h_node, h_region))
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.graph.attnnet import GraphAttentionNetwork
from rl4co.models.nn.ops import Normalization


class RegionStream(nn.Module):
    """Lightweight region-level stream.

    Per layer:
      1. Pool nodes within each floor → floor representation
      2. Transit nodes aggregate all floor representations (cross-attn)
      3. Each node gets: own floor repr + transit-aggregated global repr
    """

    def __init__(self, embed_dim, num_layers=6, normalization="instance"):
        super().__init__()
        self.num_layers = num_layers
        self.floor_proj = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(num_layers)
        ])
        self.transit_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
            for _ in range(num_layers)
        ])
        self.combine = nn.ModuleList([
            nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU())
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            Normalization(embed_dim, normalization) for _ in range(num_layers)
        ])

    def forward(self, h: Tensor, floor_id: Tensor, transit_mask: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            floor_id: [B, N] long
            transit_mask: [B, N] bool — True for elevator nodes
        """
        B, N, D = h.shape
        device = h.device

        max_floor = floor_id.max().item()
        K = max_floor + 1  # number of floor slots (0..max_floor)
        L = transit_mask[0].sum().item()  # num transit nodes (homogeneous)

        for layer_idx in range(self.num_layers):
            # 1. Per-floor mean pooling — vectorised, no Python loop
            # Build [B, K, D] floor representations
            floor_one_hot = torch.zeros(B, N, K, device=device)
            # Exclude transit nodes from floor pools; floor 0 slot stays zero
            pool_mask = ~transit_mask  # [B, N]
            fid_clamped = floor_id.clone()
            fid_clamped[~pool_mask] = -1  # will not scatter
            for f in range(1, K):
                mask_f = (fid_clamped == f).float()  # [B, N]
                floor_one_hot[:, :, f] = mask_f

            # [B, K, D] = [B, K, N] @ [B, N, D]
            floor_sums = torch.bmm(floor_one_hot.transpose(1, 2), h)
            floor_cnts = floor_one_hot.transpose(1, 2).sum(dim=-1, keepdim=True).clamp(min=1)
            floor_reprs = self.floor_proj[layer_idx](floor_sums / floor_cnts)  # [B, K, D]

            # 2. Transit nodes aggregate floor representations via cross-attn
            transit_h = h[transit_mask].reshape(B, L, D)
            transit_agg, _ = self.transit_attn[layer_idx](
                transit_h, floor_reprs, floor_reprs
            )  # [B, L, D]

            global_repr = transit_agg.mean(dim=1, keepdim=True)  # [B, 1, D]

            # 3. Gather per-node floor repr + global repr → region info
            floor_idx = floor_id.clamp(0, max_floor).unsqueeze(-1).expand(B, N, D)
            node_floor_repr = floor_reprs.gather(1, floor_idx)  # [B, N, D]

            region_info = self.combine[layer_idx](
                torch.cat([node_floor_repr, global_repr.expand(B, N, D)], dim=-1)
            )
            h = self.norms[layer_idx](h + region_info)

        return h


class DualGranularityEncoder(nn.Module):
    """Dual-stream encoder: node-level (full attn) + region-level (pooling).

    Output = project(concat(h_node, h_region))
    """

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.init_embedding = init_embedding

        # Stream 1: standard full attention (same as AM)
        self.node_stream = GraphAttentionNetwork(
            num_heads=num_heads, embed_dim=embed_dim, num_layers=num_layers,
            normalization=normalization, feedforward_hidden=ff_hidden,
        )

        # Stream 2: region-level
        self.region_stream = RegionStream(
            embed_dim=embed_dim, num_layers=num_layers,
            normalization=normalization,
        )

        # Fusion
        self.fusion = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        transit_mask = (floor_id == 0)

        h_node = self.node_stream(init_h)
        h_region = self.region_stream(init_h, floor_id, transit_mask)

        h = self.fusion(torch.cat([h_node, h_region], dim=-1))
        return h, init_h
