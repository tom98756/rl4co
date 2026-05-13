"""Edge-Augmented Hub Attention (EAHA) Encoder.

Core idea: Each (node, hub) pair has an independent edge embedding.
These edge embeddings are concatenated and projected into additional
Q/K dimensions, so hub-mediated associations emerge naturally from
the dot-product attention score.

Edge embedding (element-wise product, zero extra params):
  e(i, hub_k) = h_i ⊙ h_hub_k                    # [D]

Per-node topo representation (concatenate all edges):
  E_i = [e(i,hub_1); e(i,hub_2); ...; e(i,hub_L)] # [L*D]

Project to topo Q/K (low-rank):
  Q_topo_i = W_qe_up(W_qe_down(E_i))              # [d_topo]
  K_topo_j = W_ke_up(W_ke_down(E_j))              # [d_topo]

Concatenate with standard Q/K:
  Q_i = [Q_spatial_i; Q_topo_i]                    # [d_head + d_topo]
  K_j = [K_spatial_j; K_topo_j]

  score(i,j) = Q_i · K_j / √(d_head + d_topo)

This naturally decomposes into:
  (1) Q_spatial · K_spatial  — direct spatial association
  (2) Q_spatial · K_topo     — cross terms
  (3) Q_topo · K_topo        — hub-mediated indirect association

No softmax averaging over hubs → no information collapse.
No gate → no gradient bottleneck.
Edge embeddings are data-dependent → gradient has full signal.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class EAHALayer(nn.Module):
    """MHA with edge-augmented Q/K via concatenation."""

    def __init__(self, embed_dim, num_heads=8, num_hubs=3, ff_hidden=512,
                 normalization="instance", edge_rank=16, topo_per_head=4):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.topo_per_head = topo_per_head

        # Spatial head dim shrinks to make room for topo dims
        self.spatial_dim = embed_dim // num_heads  # 16
        self.total_head_dim = self.spatial_dim + topo_per_head  # 16 + 4 = 20
        self.scale = self.total_head_dim ** -0.5

        # Standard Q/K/V — V stays full dim, Q/K are spatial_dim per head
        self.W_q = nn.Linear(embed_dim, num_heads * self.spatial_dim)
        self.W_k = nn.Linear(embed_dim, num_heads * self.spatial_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Edge → topo Q/K (low-rank: L*D → edge_rank → num_heads*topo_per_head)
        edge_input_dim = num_hubs * embed_dim
        topo_output_dim = num_heads * topo_per_head
        self.W_qe_down = nn.Linear(edge_input_dim, edge_rank, bias=False)
        self.W_qe_up = nn.Linear(edge_rank, topo_output_dim, bias=False)
        self.W_ke_down = nn.Linear(edge_input_dim, edge_rank, bias=False)
        self.W_ke_up = nn.Linear(edge_rank, topo_output_dim, bias=False)

        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        B, N, D = h.shape
        H = self.num_heads
        ds = self.spatial_dim
        dt = self.topo_per_head

        # Standard Q/K
        q_spatial = self.W_q(h).reshape(B, N, H, ds)  # [B, N, H, ds]
        k_spatial = self.W_k(h).reshape(B, N, H, ds)
        v = self.W_v(h).reshape(B, N, H, D // H).transpose(1, 2)  # [B, H, N, dv]

        # Edge embeddings: e(i, hub_k) = h_i ⊙ h_hub_k
        h_hub = h[:, hub_idx, :]  # [B, L, D]
        edges = h.unsqueeze(2) * h_hub.unsqueeze(1)  # [B, N, L, D]
        E = edges.reshape(B, N, -1)  # [B, N, L*D]

        # Topo Q/K from edge embeddings
        q_topo = self.W_qe_up(self.W_qe_down(E)).reshape(B, N, H, dt)  # [B, N, H, dt]
        k_topo = self.W_ke_up(self.W_ke_down(E)).reshape(B, N, H, dt)

        # Concatenate: Q = [Q_spatial; Q_topo], K = [K_spatial; K_topo]
        q = torch.cat([q_spatial, q_topo], dim=-1).transpose(1, 2)  # [B, H, N, ds+dt]
        k = torch.cat([k_spatial, k_topo], dim=-1).transpose(1, 2)  # [B, H, N, ds+dt]

        # Attention
        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)  # [B, H, N, N]
        out = (A @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)

        h = self.attn_norm(h + out)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class EAHAEncoder(nn.Module):
    """Edge-Augmented Hub Attention Encoder."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None, edge_rank=16, topo_per_head=4,
                 num_hubs=3):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            EAHALayer(embed_dim, num_heads, num_hubs, ff_hidden,
                      normalization, edge_rank, topo_per_head)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        hub_idx = (td["floor_id"][0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_idx)

        return h, init_h
