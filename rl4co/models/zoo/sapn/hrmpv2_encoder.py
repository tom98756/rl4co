"""Hub-Routed Message Passing v2 (HRMPv2) Encoder.

Key insight from all previous experiments:
  - Softmax over L=3~4 hubs always collapses to uniform → no discriminability
  - TopoV2 succeeds because it never does softmax over hubs

HRMPv2 combines the HRMP framework (Gather-Exchange-Scatter) with
edge embeddings, avoiding softmax entirely in the hub routing path.

  Step 1 — Edge: e(i,k) = h_i ⊙ h_hub_k              # per (node,hub) pair
  Step 2 — Exchange: e'(i,k) = e(i,k) + MLP(Σ_j e(i,j))  # hub-dim info mixing
  Step 3 — Aggregate: h_topo_i = W_up(Σ_k e'(i,k))    # sum over hubs, project

No softmax over hubs anywhere. Gradient flows directly:
  loss → h_topo → W_up → e' → MLP → e → h_i, h_hub_k

Each layer: h → MHA → h' → HubRoute(h') → h'' → FFN → h_out
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HubRoute(nn.Module):
    """Edge-based hub routing without softmax.

    Step 1: Edge embeddings via element-wise product
    Step 2: Exchange info across hub dimension
    Step 3: Aggregate back to node embeddings
    """

    def __init__(self, embed_dim, hub_dim=32):
        super().__init__()
        self.embed_dim = embed_dim
        self.hub_dim = hub_dim

        # Project edge embeddings to compact space
        self.edge_down = nn.Linear(embed_dim, hub_dim, bias=False)

        # Exchange: mix info across hub dimension
        # Input: hub_dim per hub, concatenated → L * hub_dim
        # We use a shared MLP that processes each edge + global context
        self.exchange = nn.Sequential(
            nn.Linear(hub_dim * 2, hub_dim),
            nn.ReLU(),
            nn.Linear(hub_dim, hub_dim),
        )

        # Aggregate: project back to embed_dim
        self.agg_up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            hub_idx: [L] hub node indices
        Returns:
            h_topo: [B, N, D] topological update
        """
        B, N, D = h.shape
        L = hub_idx.shape[0]
        hd = self.hub_dim

        h_hub = h[:, hub_idx, :]  # [B, L, D]

        # Step 1: Edge embeddings
        # e(i,k) = h_i ⊙ h_hub_k → project down
        # h: [B, N, 1, D], h_hub: [B, 1, L, D]
        edges = h.unsqueeze(2) * h_hub.unsqueeze(1)  # [B, N, L, D]
        edges = self.edge_down(edges)  # [B, N, L, hd]

        # Step 2: Exchange — each edge gets global hub context
        # Global context per node: mean over all hubs
        hub_ctx = edges.mean(dim=2)  # [B, N, hd]
        # Broadcast to each edge and concatenate
        hub_ctx_expanded = hub_ctx.unsqueeze(2).expand_as(edges)  # [B, N, L, hd]
        exchange_input = torch.cat([edges, hub_ctx_expanded], dim=-1)  # [B, N, L, 2*hd]
        edges = edges + self.exchange(exchange_input)  # [B, N, L, hd]

        # Step 3: Aggregate — sum over hubs, project up
        h_topo = edges.sum(dim=2)  # [B, N, hd]
        h_topo = self.agg_up(h_topo)  # [B, N, D]

        return h_topo


class HRMPv2Layer(nn.Module):
    """Standard MHA + Edge-based Hub Route + FFN."""

    def __init__(self, embed_dim, num_heads=8, hub_dim=32,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Standard MHA (spatial)
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.mha_norm = Normalization(embed_dim, normalization)

        # Hub Route (topological)
        self.hub_route = HubRoute(embed_dim, hub_dim)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        # Standard MHA
        h = self.mha_norm(h + self.mha(h))
        # Hub Route
        h = self.hub_norm(h + self.hub_route(h, hub_idx))
        # FFN
        h = self.ffn_norm(h + self.ffn(h))
        return h


class HRMPv2Encoder(nn.Module):
    """Hub-Routed Message Passing v2 Encoder."""

    def __init__(self, embed_dim=128, num_heads=8, hub_dim=32,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPv2Layer(embed_dim, num_heads, hub_dim, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        hub_idx = (td["floor_id"][0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_idx)

        return h, init_h
