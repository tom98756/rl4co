"""Topology-Aware Lite Encoder (TopoLite).

Lightweight combination of Way 2 + Way 3:
  - Way 2: Topo distance shapes both attention weights AND value space
  - Way 3: Independent topo embedding with cross-attention interaction

Key design choices for parameter efficiency:
  - Topo space uses small dimension (topo_dim=32, vs euc_dim=128)
  - Cross-modal: only topo→euc direction (topo enriches node embedding)
  - Auxiliary loss: topo embedding predicts pairwise topo distance (self-supervised)

Each layer:
  1. Node MHA (standard full attention)
  2. Topo update: h_topo += TopoAttn(h_topo, d_topo)
     - Q/K from h_topo + topo distance bias on logits
     - V = V(h_topo) + distance-weighted context
  3. Cross-modal: h_node += proj(CrossAttn(Q=h_node, KV=h_topo))
     - Topo knowledge flows into node space
  4. FFN for h_node

Auxiliary loss (self-supervised, no extra labels needed):
  After encoding, predict pairwise topo distance from h_topo.
  This forces h_topo to encode meaningful topological structure.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


def compute_topo_distance(td):
    """Precompute topology distance matrix.
    d_topo(i,j) = min_k { dist(i, hub_k) + dist(hub_k, j) }
    Same-floor: euclidean. Cross-floor: via best hub.
    Returns: [B, N, N]
    """
    locs = td["locs"]
    floor_id = td["floor_id"]
    B, N, _ = locs.shape

    euc_dist = (locs.unsqueeze(2) - locs.unsqueeze(1)).norm(dim=-1)

    hub_mask = (floor_id == 0)
    L = hub_mask[0].sum().item()
    hub_locs = locs[hub_mask].reshape(B, L, 2)

    d_to_hub = (locs.unsqueeze(2) - hub_locs.unsqueeze(1)).norm(dim=-1)  # [B, N, L]
    d_from_hub = d_to_hub.transpose(1, 2)  # [B, L, N]
    topo_dist = (d_to_hub.unsqueeze(-1) + d_from_hub.unsqueeze(1)).min(dim=2).values

    same_floor = (floor_id.unsqueeze(2) == floor_id.unsqueeze(1))
    return torch.where(same_floor, euc_dist, topo_dist)


class TopoAttnSmall(nn.Module):
    """Small-dim topo attention with distance bias + enriched V."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.Wqkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.tau = nn.Parameter(torch.ones(num_heads) * 0.5)
        self.topo_v = nn.Linear(dim, dim)

    def forward(self, x: Tensor, topo_dist: Tensor) -> Tensor:
        B, N, D = x.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.Wqkv(x).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        tau = self.tau.clamp(min=0.01).view(1, H, 1, 1)
        logits = logits + (-topo_dist.unsqueeze(1) / tau)

        attn = torch.softmax(logits, dim=-1)

        # Topo-enriched V
        topo_w = torch.softmax(-topo_dist / 0.3, dim=-1)  # [B, N, N]
        topo_ctx = torch.matmul(topo_w, self.topo_v(x))   # [B, N, D]
        topo_ctx = topo_ctx.reshape(B, N, H, d).transpose(1, 2)
        v = v + topo_ctx

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class TopoLiteLayer(nn.Module):
    """One layer: node MHA → topo update → cross-modal → FFN."""

    def __init__(self, euc_dim, topo_dim, num_heads=8, topo_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Step 1: Node MHA
        self.node_attn = MultiHeadAttention(euc_dim, num_heads)
        self.node_norm = Normalization(euc_dim, normalization)

        # Step 2: Topo update
        self.topo_attn = TopoAttnSmall(topo_dim, topo_heads)
        self.topo_norm = Normalization(topo_dim, normalization)

        # Step 3: Cross-modal (topo → node only)
        self.cross_q = nn.Linear(euc_dim, topo_dim)
        self.cross_k = nn.Linear(topo_dim, topo_dim)
        self.cross_v = nn.Linear(topo_dim, topo_dim)
        self.cross_proj = nn.Linear(topo_dim, euc_dim)
        self.cross_scale = (topo_dim // 4) ** -0.5
        self.cross_norm = Normalization(euc_dim, normalization)

        # Step 4: FFN (node only)
        self.ffn = MLP(euc_dim, euc_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(euc_dim, normalization)

    def forward(self, h_node, h_topo, topo_dist):
        # Step 1
        h_node = self.node_norm(h_node + self.node_attn(h_node))

        # Step 2
        h_topo = self.topo_norm(h_topo + self.topo_attn(h_topo, topo_dist))

        # Step 3: cross-modal (topo → node)
        q = self.cross_q(h_node)   # [B, N, Dt]
        k = self.cross_k(h_topo)   # [B, N, Dt]
        v = self.cross_v(h_topo)   # [B, N, Dt]
        cross_attn = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.cross_scale, dim=-1
        )
        cross_out = self.cross_proj(torch.matmul(cross_attn, v))  # [B, N, D]
        h_node = self.cross_norm(h_node + cross_out)

        # Step 4
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_topo


class TopoLiteEncoder(nn.Module):
    """Topology-Aware Lite Encoder.

    Args:
        euc_dim: node embedding dimension (128)
        topo_dim: topo embedding dimension (32, lightweight)
        aux_weight: weight for auxiliary topo distance prediction loss
    """

    def __init__(self, embed_dim=128, topo_dim=32, num_heads=8,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None, aux_weight=0.1):
        super().__init__()
        self.init_embedding = init_embedding
        self.topo_dim = topo_dim
        self.aux_weight = aux_weight

        # Project init embedding → topo space
        self.topo_proj = nn.Linear(embed_dim, topo_dim)

        self.layers = nn.ModuleList([
            TopoLiteLayer(embed_dim, topo_dim, num_heads, topo_heads=4,
                          ff_hidden=ff_hidden, normalization=normalization)
            for _ in range(num_layers)
        ])

        # Auxiliary head: predict pairwise topo distance from h_topo
        self.aux_head = nn.Sequential(
            nn.Linear(topo_dim * 2, topo_dim),
            nn.ReLU(),
            nn.Linear(topo_dim, 1),
        )

        # Store aux_loss for training
        self.aux_loss = torch.tensor(0.0)

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        topo_dist = compute_topo_distance(td)

        h_node = init_h
        h_topo = self.topo_proj(init_h)

        for layer in self.layers:
            h_node, h_topo = layer(h_node, h_topo, topo_dist)

        # Auxiliary loss: predict topo distance from h_topo
        if self.training:
            self.aux_loss = self._compute_aux_loss(h_topo, topo_dist)

        return h_node, init_h

    def _compute_aux_loss(self, h_topo, topo_dist):
        """Self-supervised: predict pairwise topo distance from topo embeddings."""
        B, N, D = h_topo.shape

        # Sample random pairs to avoid O(N^2) cost
        num_pairs = min(N * 2, N * N)
        idx_i = torch.randint(0, N, (B, num_pairs), device=h_topo.device)
        idx_j = torch.randint(0, N, (B, num_pairs), device=h_topo.device)

        hi = h_topo.gather(1, idx_i.unsqueeze(-1).expand(B, num_pairs, D))
        hj = h_topo.gather(1, idx_j.unsqueeze(-1).expand(B, num_pairs, D))

        pred = self.aux_head(torch.cat([hi, hj], dim=-1)).squeeze(-1)  # [B, P]

        # Target: actual topo distance
        target = topo_dist.gather(1, idx_i.unsqueeze(-1).expand(B, num_pairs, N))
        target = target.gather(2, idx_j.unsqueeze(-1)).squeeze(-1)  # [B, P]

        return self.aux_weight * nn.functional.mse_loss(pred, target)
