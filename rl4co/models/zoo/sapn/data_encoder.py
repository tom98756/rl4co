"""Depth-Adaptive Topology-Aware Attention (DATA) Encoder — Design B.

Three phases across L layers:
  Phase 1 (early layers):  Standard full MHA — learn spatial semantics
  Phase 2 (middle layers): Dual-Path Attention — learn topological reachability
    Path 1: Standard full MHA (preserve global spatial info)
    Path 2: Hub-Routed two-hop attention (info flows through hub nodes)
      h_routed[i] = Σ_k α(i,k) · Σ_j β(k,j) · V(h[j])
      where α = node-to-hub attention, β = hub-to-node attention
    Fusion: h = h_local + gate · h_routed
  Phase 3 (late layers):   Standard full MHA — fuse for global decision

Key insight: Phase 2's two-hop attention is structurally isomorphic to
  topo_dist(i,j) = min_k { dist(i,hub_k) + dist(hub_k,j) }
but learned end-to-end, no precomputed distances needed.

Supported by Probing NCO paper (NeurIPS 2025):
  early layers → spatial semantics, late layers → abstract decisions.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HubRoutedAttention(nn.Module):
    """One-hop hub-mediated attention.

    Core idea: A_route = A_hub · A_hub^T
    where A_hub[i,k] = softmax(Q(h_i) · K(h_hub_k)^T)

    If nodes i and j both have high affinity to the same hub,
    A_route[i,j] is high → they attend to each other.
    This implicitly captures topological reachability without
    precomputing any distances.

    Gradient path: loss → V_proj → A_route → Q/K_proj (only 2 hops)
    vs old design: loss → α → hub_vals → β → V (5 hops)
    """

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.embed_dim = embed_dim

        # Node → Hub affinity: Q for nodes, K for hubs
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)

        # Value projection (applied to all nodes)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, h: Tensor, hub_mask: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D] all node embeddings
            hub_mask: [B, N] bool, True for hub/elevator nodes
        Returns:
            h_routed: [B, N, D] hub-mediated representation
        """
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim
        L = hub_mask[0].sum().item()

        h_hub = h[hub_mask].reshape(B, L, D)  # [B, L, D]

        # Node-to-hub affinity
        q = self.W_q(h).reshape(B, N, H, d).transpose(1, 2)       # [B, H, N, d]
        k = self.W_k(h_hub).reshape(B, L, H, d).transpose(1, 2)   # [B, H, L, d]

        A_hub = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1
        )  # [B, H, N, L]

        # Hub-mediated routing: A_route = A_hub · A_hub^T → [B, H, N, N]
        A_route = torch.matmul(A_hub, A_hub.transpose(-2, -1))

        # Apply to values
        v = self.W_v(h).reshape(B, N, H, d).transpose(1, 2)  # [B, H, N, d]
        h_routed = torch.matmul(A_route, v)  # [B, H, N, d]
        h_routed = h_routed.transpose(1, 2).reshape(B, N, D)

        return self.out_proj(h_routed)


class DualPathLayer(nn.Module):
    """Phase 2 layer: standard MHA (Path 1) + Hub-Routed (Path 2) + gate."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        # Path 1: standard full MHA
        self.local_attn = MultiHeadAttention(embed_dim, num_heads)

        # Path 2: hub-routed two-hop attention
        self.routed_attn = HubRoutedAttention(embed_dim, num_heads)

        # Per-head learned gate — init positive to encourage hub-routed usage
        self.gate_logit = nn.Parameter(torch.ones(num_heads) * 0.5)

        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_mask: Tensor) -> Tensor:
        H = self.gate_logit.shape[0]
        d = h.shape[-1] // H
        B, N, D = h.shape

        h_local = self.local_attn(h)           # [B, N, D]
        h_routed = self.routed_attn(h, hub_mask)  # [B, N, D]

        # Per-head gate
        gate = torch.sigmoid(self.gate_logit).view(1, 1, H, 1)
        h_local_heads = h_local.view(B, N, H, d)
        h_routed_heads = h_routed.view(B, N, H, d)
        h_fused = ((1 - gate) * h_local_heads + gate * h_routed_heads).view(B, N, D)

        h = self.attn_norm(h + h_fused)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class StandardLayer(nn.Module):
    """Standard transformer layer (Phase 1 and Phase 3)."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_mask: Tensor = None) -> Tensor:
        h = self.attn_norm(h + self.attn(h))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class DATAEncoder(nn.Module):
    """Depth-Adaptive Topology-Aware Attention Encoder.

    Args:
        phase_config: tuple of (n_phase1, n_phase2, n_phase3) layers
            Default: (2, 2, 2) for 6 total layers
        ff_hidden: FFN hidden dim (can reduce to control params)
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 num_layers=6, phase_config=(2, 2, 2),
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        n1, n2, n3 = phase_config
        assert n1 + n2 + n3 == num_layers

        layers = []
        # Phase 1: standard layers
        for _ in range(n1):
            layers.append(StandardLayer(embed_dim, num_heads, ff_hidden, normalization))
        # Phase 2: dual-path layers
        for _ in range(n2):
            layers.append(DualPathLayer(embed_dim, num_heads, ff_hidden, normalization))
        # Phase 3: standard layers
        for _ in range(n3):
            layers.append(StandardLayer(embed_dim, num_heads, ff_hidden, normalization))

        self.layers = nn.ModuleList(layers)

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        hub_mask = (td["floor_id"] == 0)  # elevator nodes

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_mask)

        return h, init_h
