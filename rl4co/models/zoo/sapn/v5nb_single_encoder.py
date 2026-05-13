"""HRMPv5nb-single — Single Embedding ablation.

Same as v5nb (TopoV2 + hub route, no floor bonus) but WITHOUT dual embedding.
h_route is NOT independently maintained — each layer just uses h_node[hub_idx]
as the hub representation. This isolates the contribution of dual embedding.

If v5nb-single ≈ v5nb → dual embedding doesn't matter
If v5nb-single << v5nb → dual embedding is the key
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization
from .topov2_encoder import compute_topo_distance


class HubExchangeLight(nn.Module):
    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_route):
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
    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_node, h_route):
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


class V5nbSingleLayer(nn.Module):
    """Single-embedding version: h_route = h_node[hub_idx] each layer."""

    def __init__(self, embed_dim, num_heads=8, topo_rank=32,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=384, normalization="instance"):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Spatial path: MHA + TopoV2 gate
        self.euc_attn = MultiHeadAttention(embed_dim, num_heads)
        self.topo_v_down = nn.Linear(embed_dim, topo_rank, bias=False)
        self.topo_v_up = nn.Linear(topo_rank, embed_dim, bias=False)
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.gate_logit = nn.Parameter(torch.zeros(num_heads))
        self.attn_norm = Normalization(embed_dim, normalization)

        # Hub route (single embedding — no independent h_route)
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = PureScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather_single(self, h_node, floor_id, hub_idx):
        """Gather using h_node[hub_idx] + floor mean. No independent h_route."""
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

        # Single embedding: hub representation = hub's own embedding + floor info
        h_route = h_node[:, hub_idx, :] + floor_info
        return h_route

    def forward(self, h_node, floor_id, hub_idx, topo_dist):
        B, N, D = h_node.shape
        H, d = self.num_heads, self.head_dim

        # TopoMHA
        h_euc = self.euc_attn(h_node)
        tau = self.tau.clamp(min=0.01)
        topo_weights = torch.softmax(-topo_dist / tau, dim=-1)
        v_topo = self.topo_v_up(self.topo_v_down(h_node))
        h_topo_attn = torch.matmul(topo_weights, v_topo)
        gate = torch.sigmoid(self.gate_logit).view(1, 1, H, 1)
        h_euc_heads = h_euc.view(B, N, H, d)
        h_topo_heads = h_topo_attn.view(B, N, H, d)
        h_fused = ((1 - gate) * h_euc_heads + gate * h_topo_heads).view(B, N, D)
        h_node = self.attn_norm(h_node + h_fused)

        # Hub route (single embedding)
        h_route = self._gather_single(h_node, floor_id, hub_idx)
        h_route = self.exchange(h_route)
        h_scatter = self.scatter(h_node, h_route)
        h_node = self.hub_norm(h_node + h_scatter)

        # FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))
        return h_node


class V5nbSingleEncoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=8, topo_rank=32,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=384,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            V5nbSingleLayer(embed_dim, num_heads, topo_rank, hub_dim, hub_heads,
                            ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]
        topo_dist = compute_topo_distance(td)

        h_node = init_h
        for layer in self.layers:
            h_node = layer(h_node, floor_id, hub_idx, topo_dist)

        return h_node, init_h
