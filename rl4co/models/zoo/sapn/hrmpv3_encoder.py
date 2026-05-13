"""Hub-Routed Message Passing v3 (HRMP-v3).

Takes the best from HRMP v1 and HRMP-Topo:
  - Gather: HRMP v1's hard floor assignment (clear grouping, zero params)
  - Exchange: lightweight hub self-attention (unchanged)
  - Scatter: floor-aware attention — same-floor hub gets a learnable bonus

Key insight from all experiments:
  - Distance-based soft weighting fails (distances too similar in [0,1])
  - Softmax over L=3~4 hubs collapses to uniform
  - Hard floor assignment in Gather works (HRMP v1 was best non-precompute)
  - Scatter needs a structural bias to break uniformity

Scatter design:
  score(i,k) = q_i · k_hub_k + bonus_h * same_floor(i, hub_k)
  where bonus_h is a learnable scalar per head (like TopoV2's gate)
  This gives same-floor hub a head start in attention competition.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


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
        B, L, D = m_hub.shape
        H, d = self.num_heads, self.head_dim

        x = self.down(m_hub)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return m_hub + self.up(out)


class FloorAwareScatter(nn.Module):
    """Cross-attention from nodes to hubs with floor-aware bonus."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

        # Learnable floor bonus per head: same-floor hub gets this added to score
        self.floor_bonus = nn.Parameter(torch.ones(num_heads) * 2.0)

    def forward(self, h: Tensor, m_hub: Tensor,
                floor_id: Tensor, hub_floor_assignment: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            m_hub: [B, L, D]
            floor_id: [B, N] floor of each node
            hub_floor_assignment: [L] which floor each hub serves
        Returns:
            h_update: [B, N, D]
        """
        B, N, D = h.shape
        L = m_hub.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h).reshape(B, N, H, d).transpose(1, 2)
        k = self.W_k(m_hub).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(m_hub).reshape(B, L, H, d).transpose(1, 2)

        score = q @ k.transpose(-2, -1) * self.scale  # [B, H, N, L]

        # Floor-aware bonus: node i on floor f, hub k serves floor f → bonus
        # hub_floor_assignment: [L], floor_id: [B, N]
        # same_floor[b, i, k] = (floor_id[b, i] == hub_floor_assignment[k])
        same_floor = (floor_id.unsqueeze(-1) == hub_floor_assignment.unsqueeze(0).unsqueeze(0))  # [B, N, L]
        bonus = same_floor.float().unsqueeze(1) * self.floor_bonus.view(1, H, 1, 1)  # [B, H, N, L]
        score = score + bonus

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPv3Layer(nn.Module):
    """Standard MHA + Hub Route (hard gather + floor-aware scatter) + FFN."""

    def __init__(self, embed_dim, num_heads=8, hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.mha_norm = Normalization(embed_dim, normalization)

        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = FloorAwareScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor):
        """Hard floor assignment gather + return hub-floor mapping."""
        B, N, D = h.shape
        L = hub_idx.shape[0]

        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        m_hub = torch.zeros(B, L, D, device=h.device, dtype=h.dtype)
        hub_floor_assignment = torch.zeros(L, device=h.device, dtype=floor_id.dtype)

        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            hub_floor_assignment[hub_i] = floor_val
            mask = (floor_id == floor_val)
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            m_hub[:, hub_i] = m_hub[:, hub_i] + floor_mean

        h_hub = h[:, hub_idx, :]
        m_hub = m_hub + h_hub

        return m_hub, hub_floor_assignment

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor) -> Tensor:
        h = self.mha_norm(h + self.mha(h))

        m_hub, hub_floor_assign = self._gather(h, floor_id, hub_idx)
        m_hub = self.exchange(m_hub)
        h_topo = self.scatter(h, m_hub, floor_id, hub_floor_assign)
        h = self.hub_norm(h + h_topo)

        h = self.ffn_norm(h + self.ffn(h))
        return h


class HRMPv3Encoder(nn.Module):
    """HRMP v3: hard gather + floor-aware scatter."""

    def __init__(self, embed_dim=128, num_heads=8, hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPv3Layer(embed_dim, num_heads, hub_dim, hub_heads,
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
