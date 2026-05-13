"""Hub-Routed Message Passing with Topology-Guided Flow (HRMP-Topo).

Combines HRMP's three-step hub routing framework with precomputed
topological distances to guide information flow.

  Step 1 — Gather: each hub collects from ALL nodes, weighted by
           topo distance (closer nodes contribute more, NO softmax)
           m_hub_k = Σ_i exp(-d_topo(i, hub_k) / τ_g) · W_down(h_i)

  Step 2 — Exchange: hubs exchange info via small self-attention
           (unchanged from HRMP v1)

  Step 3 — Scatter: nodes receive from hubs via distance-modulated attention
           score(i,k) = q_i · k_hub_k + λ · (-d_topo(i, hub_k))
           α(i,k) = softmax(score(i,k))
           h_topo_i = Σ_k α(i,k) · v_hub_k

Key differences from TopoV2:
  - TopoV2: distance directly modulates N×N attention weights (one step)
  - HRMP-Topo: distance guides three-step hub routing (structured process)
  - Exchange step (hub↔hub info sharing) has no equivalent in TopoV2

Key differences from HRMP v1:
  - Gather: soft distance-weighted (differentiable) instead of hard floor assignment
  - Scatter: distance-modulated attention instead of pure dot-product attention
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization
from .topov2_encoder import compute_topo_distance


class TopoGather(nn.Module):
    """Distance-weighted gather: each hub collects from all nodes."""

    def __init__(self, embed_dim, hub_dim=32):
        super().__init__()
        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)
        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, h: Tensor, hub_idx: Tensor, d_to_hub: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            hub_idx: [L]
            d_to_hub: [B, N, L] distance from each node to each hub
        Returns:
            m_hub: [B, L, D]
        """
        tau = self.tau.clamp(min=0.01)
        # Distance-based weights (no softmax, just exp decay)
        w = torch.exp(-d_to_hub / tau)  # [B, N, L]
        # Normalize so weights sum to 1 per hub (stable, but not softmax over hubs)
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)  # [B, N, L] norm over N dim

        # Project nodes down, weighted aggregate per hub
        h_down = self.down(h)  # [B, N, hub_dim]
        m_hub = torch.bmm(w.transpose(1, 2), h_down)  # [B, L, hub_dim]
        m_hub = self.up(m_hub)  # [B, L, D]

        # Add hub's own embedding
        m_hub = m_hub + h[:, hub_idx, :]
        return m_hub


class HubExchangeLight(nn.Module):
    """Lightweight self-attention among hub messages."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, m_hub: Tensor) -> Tensor:
        """m_hub: [B, L, D] → [B, L, D]"""
        B, L, D = m_hub.shape
        H, d = self.num_heads, self.head_dim

        x = self.down(m_hub)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return m_hub + self.up(out)


class TopoScatter(nn.Module):
    """Distance-modulated cross-attention: nodes query hub messages."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

        # Learnable weight for distance modulation
        self.dist_lambda = nn.Parameter(torch.tensor(0.5))

    def forward(self, h: Tensor, m_hub: Tensor, d_to_hub: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            m_hub: [B, L, D] hub messages after exchange
            d_to_hub: [B, N, L] distance from each node to each hub
        Returns:
            h_update: [B, N, D]
        """
        B, N, D = h.shape
        L = m_hub.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h).reshape(B, N, H, d).transpose(1, 2)       # [B, H, N, d]
        k = self.W_k(m_hub).reshape(B, L, H, d).transpose(1, 2)   # [B, H, L, d]
        v = self.W_v(m_hub).reshape(B, L, H, d).transpose(1, 2)   # [B, H, L, d]

        # Semantic score
        score = q @ k.transpose(-2, -1) * self.scale  # [B, H, N, L]

        # Distance modulation: closer hub → higher score
        dist_bias = -d_to_hub.unsqueeze(1) * self.dist_lambda  # [B, 1, N, L]
        score = score + dist_bias

        A = torch.softmax(score, dim=-1)  # [B, H, N, L]
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPTopoLayer(nn.Module):
    """Standard MHA + Topo-guided Hub Route + FFN."""

    def __init__(self, embed_dim, num_heads=8, hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.mha_norm = Normalization(embed_dim, normalization)

        self.gather = TopoGather(embed_dim, hub_dim)
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = TopoScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_idx: Tensor, d_to_hub: Tensor) -> Tensor:
        # Standard MHA (spatial)
        h = self.mha_norm(h + self.mha(h))

        # Hub Route (topological)
        m_hub = self.gather(h, hub_idx, d_to_hub)
        m_hub = self.exchange(m_hub)
        h_topo = self.scatter(h, m_hub, d_to_hub)
        h = self.hub_norm(h + h_topo)

        # FFN
        h = self.ffn_norm(h + self.ffn(h))
        return h


class HRMPTopoEncoder(nn.Module):
    """Hub-Routed Message Passing with Topology-Guided Flow."""

    def __init__(self, embed_dim=128, num_heads=8, hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPTopoLayer(embed_dim, num_heads, hub_dim, hub_heads,
                          ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)

        # Precompute distances
        locs = td["locs"]
        floor_id = td["floor_id"]
        hub_mask = (floor_id == 0)
        hub_idx = hub_mask[0].nonzero(as_tuple=True)[0]  # [L]

        B, N, _ = locs.shape
        L = hub_idx.shape[0]
        hub_locs = locs[:, hub_idx, :]  # [B, L, 2]
        d_to_hub = (locs.unsqueeze(2) - hub_locs.unsqueeze(1)).norm(dim=-1)  # [B, N, L]

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_idx, d_to_hub)

        return h, init_h
