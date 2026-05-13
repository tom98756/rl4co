"""Hub-Routed Message Passing v4 (HRMP-v4).

Improvement over v3: Gather uses attention pooling instead of mean pooling.

  - Gather: hub embedding as query, same-floor nodes as key/value
            → hub selectively attends to important nodes on its floor
  - Exchange: lightweight hub self-attention (unchanged)
  - Scatter: floor-aware attention with learnable bonus (from v3)

Gather attention pooling:
  q = W_gq(h_hub_k)                         # hub as query
  k = W_gk(h_floor_nodes)                   # same-floor nodes as keys
  v = W_gv(h_floor_nodes)                   # same-floor nodes as values
  α = softmax(q · k^T / √d)                # over N_floor nodes (5~10)
  m_hub_k = Σ α_i · v_i                    # weighted aggregation

Key: softmax is over N_floor ≈ 5~10 nodes (not over L=3 hubs),
so no uniformity collapse.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class AttnGather(nn.Module):
    """Attention pooling gather: hub queries same-floor nodes."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor):
        """
        Returns:
            m_hub: [B, L, D]
            hub_floor_assignment: [L]
        """
        B, N, D = h.shape
        L = hub_idx.shape[0]
        H, d = self.num_heads, self.head_dim

        h_hub = h[:, hub_idx, :]  # [B, L, D]

        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        # Hub queries
        q = self.W_q(h_hub).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]

        # All node keys/values
        k_all = self.W_k(h).reshape(B, N, H, d).transpose(1, 2)  # [B, H, N, d]
        v_all = self.W_v(h).reshape(B, N, H, d).transpose(1, 2)  # [B, H, N, d]

        # Build mask: hub k can only attend to nodes on its assigned floor
        # mask[k, i] = True if node i is on hub k's floor
        hub_floor_assignment = torch.zeros(L, device=h.device, dtype=floor_id.dtype)
        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            hub_floor_assignment[hub_i] = floor_val

        # attn_mask: [L, N] — True means CAN attend
        can_attend = torch.zeros(L, N, device=h.device, dtype=torch.bool)
        for k in range(L):
            floor_val = hub_floor_assignment[k]
            can_attend[k] = (floor_id[0] == floor_val)
            # Hub can also attend to itself
            can_attend[k, hub_idx[k]] = True

        # Convert to float mask: 0 = attend, -inf = block
        float_mask = torch.where(can_attend, 0.0, float('-inf'))  # [L, N]
        float_mask = float_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, N]

        # Attention: each hub queries all nodes, masked to its floor
        score = q @ k_all.transpose(-2, -1) * self.scale  # [B, H, L, N]
        score = score + float_mask
        A = torch.softmax(score, dim=-1)  # [B, H, L, N]

        out = (A @ v_all).transpose(1, 2).reshape(B, L, -1)  # [B, L, hub_dim]
        m_hub = self.up(out) + h_hub  # residual with hub embedding

        return m_hub, hub_floor_assignment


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

        self.floor_bonus = nn.Parameter(torch.ones(num_heads) * 2.0)

    def forward(self, h: Tensor, m_hub: Tensor,
                floor_id: Tensor, hub_floor_assignment: Tensor) -> Tensor:
        B, N, D = h.shape
        L = m_hub.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h).reshape(B, N, H, d).transpose(1, 2)
        k = self.W_k(m_hub).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(m_hub).reshape(B, L, H, d).transpose(1, 2)

        score = q @ k.transpose(-2, -1) * self.scale

        same_floor = (floor_id.unsqueeze(-1) == hub_floor_assignment.unsqueeze(0).unsqueeze(0))
        bonus = same_floor.float().unsqueeze(1) * self.floor_bonus.view(1, H, 1, 1)
        score = score + bonus

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPv4Layer(nn.Module):
    """MHA + AttnGather + Exchange + FloorAwareScatter + FFN."""

    def __init__(self, embed_dim, num_heads=8, hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.mha_norm = Normalization(embed_dim, normalization)

        self.gather = AttnGather(embed_dim, hub_dim, hub_heads)
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = FloorAwareScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor) -> Tensor:
        h = self.mha_norm(h + self.mha(h))

        m_hub, hub_floor_assign = self.gather(h, floor_id, hub_idx)
        m_hub = self.exchange(m_hub)
        h_topo = self.scatter(h, m_hub, floor_id, hub_floor_assign)
        h = self.hub_norm(h + h_topo)

        h = self.ffn_norm(h + self.ffn(h))
        return h


class HRMPv4Encoder(nn.Module):
    """HRMP v4: attention gather + floor-aware scatter."""

    def __init__(self, embed_dim=128, num_heads=8, hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPv4Layer(embed_dim, num_heads, hub_dim, hub_heads,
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
