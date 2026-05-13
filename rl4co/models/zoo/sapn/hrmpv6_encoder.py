"""Hub-Routed Message Passing v6 (HRMP-v6) — Pure Dual Embedding.

Ablation of HRMPv5-nb: removes TopoV2 distance-gated attention entirely.
Only keeps standard MHA + dual embedding hub route (no floor bonus, no topo distance).

This isolates the contribution of the dual embedding + hub route framework.
If v6 ≈ v5nb, then hub route is doing the heavy lifting and TopoV2 is redundant.
If v6 << v5nb, then TopoV2's distance info is still needed.

Architecture per layer:
  h_node → MHA(h_node) → h_node'
  h_route → Gather(h_node' → h_route) → Exchange(h_route) → h_route'
  h_node' → Scatter(h_node' ← h_route') → h_node''
  h_node'' → FFN → h_out

No precomputed distance. No floor bonus. Pure structure.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HubExchangeLight(nn.Module):
    """Lightweight self-attention among route embeddings."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_route: Tensor) -> Tensor:
        B, L, D = h_route.shape
        H, d = self.num_heads, self.head_dim

        x = self.down(h_route)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return h_route + self.up(out)


class PureScatter(nn.Module):
    """Pure cross-attention from nodes to route embeddings."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_node: Tensor, h_route: Tensor) -> Tensor:
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_node).reshape(B, N, H, d).transpose(1, 2)
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)

        score = q @ k.transpose(-2, -1) * self.scale
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPv6Layer(nn.Module):
    """Pure dual-embedding layer: standard MHA + hub route. No topo distance."""

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # --- Standard MHA (on h_node) ---
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # --- Hub route (on h_route) ---
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = PureScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        # --- FFN ---
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h_node: Tensor, h_route: Tensor,
                floor_id: Tensor, hub_idx: Tensor):
        """Update route embeddings with fresh floor info from h_node."""
        B, N, D = h_node.shape
        L = hub_idx.shape[0]

        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        floor_info = torch.zeros(B, L, D, device=h_node.device, dtype=h_node.dtype)

        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            mask = (floor_id == floor_val)
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h_node * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            floor_info[:, hub_i] = floor_info[:, hub_i] + floor_mean

        h_route = h_route + floor_info
        return h_route

    def forward(self, h_node: Tensor, h_route: Tensor,
                floor_id: Tensor, hub_idx: Tensor) -> tuple:
        # --- Step 1: Standard MHA ---
        h_node = self.attn_norm(h_node + self.mha(h_node))

        # --- Step 2-4: Hub Route ---
        h_route = self._gather(h_node, h_route, floor_id, hub_idx)
        h_route = self.exchange(h_route)
        h_topo_scatter = self.scatter(h_node, h_route)
        h_node = self.hub_norm(h_node + h_topo_scatter)

        # --- Step 5: FFN ---
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


class HRMPv6Encoder(nn.Module):
    """HRMP v6: pure dual embedding + hub route. No topo distance, no floor bonus."""

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPv6Layer(embed_dim, num_heads, hub_dim, hub_heads,
                        ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]

        h_node = init_h
        h_route = init_h[:, hub_idx, :].clone()

        for layer in self.layers:
            h_node, h_route = layer(h_node, h_route, floor_id, hub_idx)

        return h_node, init_h
