"""Dual-Space Cross-Modal Attention Encoder (DSCMA).

Combines:
  - Way 2: Topology distance shapes the VALUE space (not just attention weights)
  - Way 3: Two independent embedding spaces with cross-attention interaction

Architecture per layer:
  1. Euclidean MHA:  h_euc = MHA(h_euc)
  2. Topo Attention:  h_topo = TopoAttn(h_topo, d_topo)
     - Q/K from h_topo, but attention logits ADDED with -d_topo/τ
     - V = V_proj(h_topo) + topo_context(d_topo, h_topo)
  3. Cross-modal:    h_euc  += CrossAttn(Q=h_euc,  KV=h_topo)
                     h_topo += CrossAttn(Q=h_topo, KV=h_euc)
  4. FFN for both spaces

Output: h_euc (used by decoder, same interface as standard AM encoder)

Topology distance: d_topo(i,j) = min_k { dist(i,hub_k) + dist(hub_k,j) }
  - Same-floor: euclidean distance
  - Cross-floor: shortest path through any hub
  - Generic to MFPDP / Cluster-TSP / 2E-VRP / hub-and-spoke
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
    Same-floor pairs use euclidean distance directly.

    Returns: [B, N, N]
    """
    locs = td["locs"]          # [B, N, 2]
    floor_id = td["floor_id"]  # [B, N]
    B, N, _ = locs.shape

    # Euclidean distance
    euc_dist = (locs.unsqueeze(2) - locs.unsqueeze(1)).norm(dim=-1)  # [B, N, N]

    # Hub nodes (elevator): floor_id == 0
    hub_mask = (floor_id == 0)  # [B, N]
    L = hub_mask[0].sum().item()
    hub_locs = locs[hub_mask].reshape(B, L, 2)  # [B, L, 2]

    # dist to/from hubs
    d_to_hub = (locs.unsqueeze(2) - hub_locs.unsqueeze(1)).norm(dim=-1)  # [B, N, L]
    d_from_hub = d_to_hub.transpose(1, 2)  # [B, L, N]
    # min_k { d(i,k) + d(k,j) }  →  [B, N, L, 1] + [B, 1, L, N] → min over L
    topo_dist = (d_to_hub.unsqueeze(-1) + d_from_hub.unsqueeze(1)).min(dim=2).values

    # Same floor → euclidean; cross floor → topo
    same_floor = (floor_id.unsqueeze(2) == floor_id.unsqueeze(1))
    return torch.where(same_floor, euc_dist, topo_dist)


class TopoMHA(nn.Module):
    """Topology-aware MHA: learned Q/K + topo distance bias + topo-enriched V."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.Wqkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

        # Topo distance → per-head temperature
        self.tau = nn.Parameter(torch.ones(num_heads) * 0.5)

        # Topo context: distance-weighted neighbor aggregation → added to V
        self.topo_v_proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, topo_dist: Tensor) -> Tensor:
        B, N, D = x.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.Wqkv(x).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)  # [B, H, N, d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard attention logits + topo bias
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        # Topo bias: -d_topo / τ_h (per head)
        tau = self.tau.clamp(min=0.01).view(1, H, 1, 1)
        topo_bias = -topo_dist.unsqueeze(1) / tau  # [B, H, N, N]
        logits = logits + topo_bias

        attn = torch.softmax(logits, dim=-1)

        # Topo-enriched V: standard V + distance-weighted context
        topo_weights = torch.softmax(topo_bias.mean(dim=1), dim=-1)  # [B, N, N]
        topo_ctx = torch.matmul(topo_weights, self.topo_v_proj(x))  # [B, N, D]
        topo_ctx = topo_ctx.reshape(B, N, H, d).transpose(1, 2)     # [B, H, N, d]
        v = v + topo_ctx

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class LightCrossAttn(nn.Module):
    """Lightweight cross-attention: Q from one space, KV from the other."""

    def __init__(self, q_dim, kv_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = q_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.Wq = nn.Linear(q_dim, q_dim)
        self.Wk = nn.Linear(kv_dim, q_dim)
        self.Wv = nn.Linear(kv_dim, q_dim)
        self.out_proj = nn.Linear(q_dim, q_dim)

    def forward(self, q_input: Tensor, kv_input: Tensor) -> Tensor:
        B, Nq, D = q_input.shape
        H, d = self.num_heads, self.head_dim

        q = self.Wq(q_input).reshape(B, Nq, H, d).transpose(1, 2)
        k = self.Wk(kv_input).reshape(B, -1, H, d).transpose(1, 2)
        v = self.Wv(kv_input).reshape(B, -1, H, d).transpose(1, 2)

        attn = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1
        )
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Nq, D)
        return self.out_proj(out)


class DSCMALayer(nn.Module):
    """One layer of Dual-Space Cross-Modal Attention."""

    def __init__(self, euc_dim, topo_dim, euc_heads=8, topo_heads=4,
                 cross_heads=4, ff_hidden=512, normalization="instance"):
        super().__init__()
        # Step 1: Euclidean MHA
        self.euc_attn = MultiHeadAttention(euc_dim, euc_heads)
        self.euc_norm1 = Normalization(euc_dim, normalization)

        # Step 2: Topo MHA
        self.topo_attn = TopoMHA(topo_dim, topo_heads)
        self.topo_norm1 = Normalization(topo_dim, normalization)

        # Step 3: Cross-modal attention
        self.cross_e2t = LightCrossAttn(topo_dim, euc_dim, cross_heads)
        self.cross_t2e = LightCrossAttn(euc_dim, topo_dim, cross_heads)
        self.euc_norm2 = Normalization(euc_dim, normalization)
        self.topo_norm2 = Normalization(topo_dim, normalization)

        # Step 4: FFN
        self.euc_ffn = MLP(euc_dim, euc_dim, num_neurons=[ff_hidden],
                           hidden_act="ReLU")
        self.euc_norm3 = Normalization(euc_dim, normalization)
        self.topo_ffn = MLP(topo_dim, topo_dim, num_neurons=[ff_hidden // 2],
                            hidden_act="ReLU")
        self.topo_norm3 = Normalization(topo_dim, normalization)

    def forward(self, h_euc: Tensor, h_topo: Tensor,
                topo_dist: Tensor) -> tuple:
        # Step 1: Euclidean MHA
        h_euc = self.euc_norm1(h_euc + self.euc_attn(h_euc))

        # Step 2: Topo MHA
        h_topo = self.topo_norm1(h_topo + self.topo_attn(h_topo, topo_dist))

        # Step 3: Cross-modal
        h_euc = self.euc_norm2(h_euc + self.cross_t2e(h_euc, h_topo))
        h_topo = self.topo_norm2(h_topo + self.cross_e2t(h_topo, h_euc))

        # Step 4: FFN
        h_euc = self.euc_norm3(h_euc + self.euc_ffn(h_euc))
        h_topo = self.topo_norm3(h_topo + self.topo_ffn(h_topo))

        return h_euc, h_topo


class DSCMAEncoder(nn.Module):
    """Dual-Space Cross-Modal Attention Encoder.

    Args:
        euc_dim: dimension of euclidean space (main, used by decoder)
        topo_dim: dimension of topological space (auxiliary)
    """

    def __init__(self, euc_dim=128, topo_dim=64, euc_heads=8,
                 topo_heads=4, cross_heads=4, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.euc_dim = euc_dim
        self.topo_dim = topo_dim

        # Project init embedding to topo space
        self.topo_proj = nn.Linear(euc_dim, topo_dim)

        self.layers = nn.ModuleList([
            DSCMALayer(euc_dim, topo_dim, euc_heads, topo_heads,
                       cross_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        topo_dist = compute_topo_distance(td)

        h_euc = init_h
        h_topo = self.topo_proj(init_h)

        for layer in self.layers:
            h_euc, h_topo = layer(h_euc, h_topo, topo_dist)

        # Return euclidean embedding (decoder interface)
        return h_euc, init_h
