"""Hub-Routed Message Passing (HRMP) Encoder.

Inspired by real-world hub networks (airline hubs, network switches):
  - Standard MHA handles direct spatial associations
  - Hub Route handles cross-region topological associations

Hub Route simulates real hub transit in three steps:
  Step 1 — Gather: each hub collects info from its service region (same floor)
  Step 2 — Exchange: hubs exchange info with each other (small self-attention)
  Step 3 — Scatter: hubs distribute aggregated info back to all nodes

Each layer: h → MHA → h' → HubRoute(h') → h'' → FFN → h_out

Key design choices:
  - Gather uses hard floor assignment (structural prior, zero params)
  - Exchange uses lightweight self-attention among L hubs (tiny: L=3~4)
  - Scatter uses low-rank cross-attention from nodes to hubs
  - All hub ops use reduced dim (hub_dim=32) to control params
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HubExchange(nn.Module):
    """Lightweight self-attention among hub messages in reduced dim."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Project down → attend → project up
        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, m_hub: Tensor) -> Tensor:
        """m_hub: [B, L, D] → [B, L, D]"""
        B, L, D = m_hub.shape
        H, d = self.num_heads, self.head_dim

        x = self.down(m_hub)  # [B, L, hub_dim]
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return m_hub + self.up(out)


class HubScatter(nn.Module):
    """Low-rank cross-attention: nodes query hub messages."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Node queries (project down from D to hub_dim)
        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        # Hub keys/values (project down)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        # Project back up
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h: Tensor, m_hub: Tensor) -> Tensor:
        """h: [B, N, D], m_hub: [B, L, D] → [B, N, D]"""
        B, N, D = h.shape
        L = m_hub.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h).reshape(B, N, H, d).transpose(1, 2)       # [B, H, N, d]
        k = self.W_k(m_hub).reshape(B, L, H, d).transpose(1, 2)   # [B, H, L, d]
        v = self.W_v(m_hub).reshape(B, L, H, d).transpose(1, 2)   # [B, H, L, d]

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPLayer(nn.Module):
    """Standard MHA + Hub-Routed Message Passing + FFN."""

    def __init__(self, embed_dim, num_heads=8, hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Standard MHA (spatial associations)
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.mha_norm = Normalization(embed_dim, normalization)

        # Hub Route (topological associations) — all in reduced dim
        self.hub_exchange = HubExchange(embed_dim, hub_dim, hub_heads)
        self.hub_scatter = HubScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor) -> Tensor:
        """Gather: each hub collects mean of nodes on its floor.

        Args:
            h: [B, N, D]
            floor_id: [B, N] floor assignment (0 = hub floor)
            hub_idx: [L] hub node indices
        Returns:
            m_hub: [B, L, D] hub messages
        """
        B, N, D = h.shape
        L = hub_idx.shape[0]

        # Group nodes by floor (excluding floor 0 which is hubs)
        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        m_hub = torch.zeros(B, L, D, device=h.device, dtype=h.dtype)

        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            mask = (floor_id == floor_val)  # [B, N]
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            m_hub[:, hub_i] = m_hub[:, hub_i] + floor_mean

        # Add hub's own embedding
        h_hub = h[:, hub_idx, :]
        m_hub = m_hub + h_hub

        return m_hub

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor) -> Tensor:
        # Step 1: Standard MHA (spatial)
        h = self.mha_norm(h + self.mha(h))

        # Step 2: Hub Route (topological)
        m_hub = self._gather(h, floor_id, hub_idx)
        m_hub = self.hub_exchange(m_hub)
        h_topo = self.hub_scatter(h, m_hub)
        h = self.hub_norm(h + h_topo)

        # Step 3: FFN
        h = self.ffn_norm(h + self.ffn(h))
        return h


class HRMPEncoder(nn.Module):
    """Hub-Routed Message Passing Encoder."""

    def __init__(self, embed_dim=128, num_heads=8, hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPLayer(embed_dim, num_heads, hub_dim, hub_heads,
                      ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, floor_id, hub_idx)

        return h, init_h
