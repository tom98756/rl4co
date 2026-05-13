"""Hub-Routed Message Passing v5 (HRMP-v5) — Dual Embedding.

Key insight: hub nodes have two roles in reality:
  1. Physical node: occupies a location, vehicle visits it
  2. Router: connects floors, decides how cross-floor info flows

Previous versions used a single embedding for both roles.
v5 gives hubs a separate "route embedding" (h_route) that only
participates in HubRoute, while the physical embedding (h_node)
participates in standard MHA as before.

  h_node[i]  — all nodes (incl. hubs): physical position & demand
  h_route[k] — hub-only: routing table, cross-floor connectivity

Flow per layer:
  1. MHA(h_node)           — spatial attention, hub as normal node
  2. Gather(h_node → h_route)  — update route table from floor info
  3. Exchange(h_route)     — routers exchange info
  4. Scatter(h_node ← h_route) — nodes query routers
  5. FFN(h_node)           — final transform

h_route is initialized from h_node[hub_idx] (copy, then evolves independently).
h_route is updated every layer via Gather (absorbs new floor info).

Additionally, MHA uses TopoV2-style distance-gated topo attention
to give the spatial path some topology awareness too.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization
from .topov2_encoder import compute_topo_distance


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


class FloorAwareScatter(nn.Module):
    """Nodes query route embeddings with floor-aware bonus."""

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

    def forward(self, h_node: Tensor, h_route: Tensor,
                floor_id: Tensor, hub_floor_assignment: Tensor) -> Tensor:
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_node).reshape(B, N, H, d).transpose(1, 2)
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)

        score = q @ k.transpose(-2, -1) * self.scale

        same_floor = (floor_id.unsqueeze(-1) == hub_floor_assignment.unsqueeze(0).unsqueeze(0))
        bonus = same_floor.float().unsqueeze(1) * self.floor_bonus.view(1, H, 1, 1)
        score = score + bonus

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HRMPv5Layer(nn.Module):
    """Dual-embedding layer: MHA on h_node + HubRoute on h_route."""

    def __init__(self, embed_dim, num_heads=8, topo_rank=32,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=384, normalization="instance"):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # --- Spatial path (on h_node) ---
        self.euc_attn = MultiHeadAttention(embed_dim, num_heads)

        # Topo attention (TopoV2-style, distance-gated)
        self.topo_v_down = nn.Linear(embed_dim, topo_rank, bias=False)
        self.topo_v_up = nn.Linear(topo_rank, embed_dim, bias=False)
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.gate_logit = nn.Parameter(torch.zeros(num_heads))

        self.attn_norm = Normalization(embed_dim, normalization)

        # --- Hub route path (on h_route) ---
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = FloorAwareScatter(embed_dim, hub_dim, hub_heads)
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
        hub_floor_assignment = torch.zeros(L, device=h_node.device, dtype=floor_id.dtype)

        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            hub_floor_assignment[hub_i] = floor_val
            mask = (floor_id == floor_val)
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h_node * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            floor_info[:, hub_i] = floor_info[:, hub_i] + floor_mean

        # Update route embedding: absorb floor info (residual)
        h_route = h_route + floor_info

        return h_route, hub_floor_assignment

    def forward(self, h_node: Tensor, h_route: Tensor,
                floor_id: Tensor, hub_idx: Tensor,
                topo_dist: Tensor) -> tuple:
        B, N, D = h_node.shape
        H = self.num_heads
        d = self.head_dim

        # --- Step 1: Spatial MHA + Topo gate (on h_node) ---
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

        # --- Step 2-4: Hub Route (on h_route) ---
        h_route, hub_floor_assign = self._gather(h_node, h_route, floor_id, hub_idx)
        h_route = self.exchange(h_route)
        h_topo_scatter = self.scatter(h_node, h_route, floor_id, hub_floor_assign)
        h_node = self.hub_norm(h_node + h_topo_scatter)

        # --- Step 5: FFN ---
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


class HRMPv5Encoder(nn.Module):
    """HRMP v5: dual embedding + TopoV2 spatial + hub route."""

    def __init__(self, embed_dim=128, num_heads=8, topo_rank=32,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=384,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HRMPv5Layer(embed_dim, num_heads, topo_rank, hub_dim, hub_heads,
                        ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]
        topo_dist = compute_topo_distance(td)

        h_node = init_h
        # Initialize route embeddings from hub physical embeddings
        h_route = init_h[:, hub_idx, :].clone()  # [B, L, D]

        for layer in self.layers:
            h_node, h_route = layer(h_node, h_route, floor_id, hub_idx, topo_dist)

        return h_node, init_h
