"""Structure-Relation Attention Encoder.

Core idea: standard MHA + per-head learnable bias for structural relations.
No extra Q/K/V projections — just 3 scalar biases per head per layer.

Relation types (determined by floor_id):
  0: same-partition (same floor, neither is transit)
  1: cross-partition (different floor, neither is transit)
  2: transit-involved (at least one node is elevator)

This adds only num_heads * 3 * num_layers = 144 parameters to standard AM.
Total parameter count stays at ~1.19M (same as POMO-floor).

Difference from Heter-AM:
  - Heter-AM: different W_K/W_V per node TYPE (pickup vs delivery)
  - Ours: same W_QKV for all nodes, but different attention BIAS per structural RELATION
  - Heter-AM captures role heterogeneity; ours captures topology heterogeneity
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class StructRelationMHA(nn.Module):
    """Multi-Head Attention with per-head structural relation bias.

    Same Q/K/V projections as standard MHA.
    Adds a tiny learnable bias to attention logits based on relation type.
    """

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.scale = self.head_dim ** -0.5

        # Same as standard MHA — no extra projections
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Only addition: 3 bias scalars per head (same-part, cross-part, transit)
        # This is 3 * num_heads = 24 parameters total
        self.relation_bias = nn.Parameter(torch.zeros(num_heads, 3))

    def forward(self, x: Tensor, relation_type: Tensor) -> Tensor:
        """
        Args:
            x: [B, N, D]
            relation_type: [B, N, N] long in {0, 1, 2}
        """
        B, N, D = x.shape
        H = self.num_heads

        qkv = self.Wqkv(x).reshape(B, N, 3, H, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, d]
        q = q.transpose(1, 2)  # [B, H, N, d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard attention logits
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        # Add structural relation bias (only 24 extra params!)
        # relation_bias: [H, 3], relation_type: [B, N, N]
        bias = self.relation_bias[:, relation_type]  # [H, B, N, N]
        attn = attn + bias.permute(1, 0, 2, 3)  # [B, H, N, N]

        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, N, d]
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class StructRelationLayer(nn.Module):
    """Transformer layer with structure-relation attention."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        self.attn = StructRelationMHA(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, relation_type: Tensor) -> Tensor:
        h = self.attn_norm(h + self.attn(h, relation_type))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class StructRelationEncoder(nn.Module):
    """Encoder with structure-relation attention.

    Parameter count = standard AM encoder + 144 extra params (negligible).
    """

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            StructRelationLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        relation_type = self._build_relation_type(td)

        h = init_h
        for layer in self.layers:
            h = layer(h, relation_type)
        return h, init_h

    @staticmethod
    def _build_relation_type(td):
        """Build pairwise relation type from floor_id.

        Returns [B, N, N] long tensor:
            0 = same partition (same floor, neither is transit)
            1 = cross partition (different floor, neither is transit)
            2 = transit-involved (at least one is elevator/transit)
        """
        floor_id = td["floor_id"]  # [B, N]
        B, N = floor_id.shape

        transit = (floor_id == 0)  # [B, N] — elevator nodes have floor_id=0
        i_transit = transit.unsqueeze(2).expand(B, N, N)
        j_transit = transit.unsqueeze(1).expand(B, N, N)
        either_transit = i_transit | j_transit

        fi = floor_id.unsqueeze(2)
        fj = floor_id.unsqueeze(1)
        same_floor = (fi == fj)

        # Default: cross partition (1)
        rel = torch.ones(B, N, N, dtype=torch.long, device=floor_id.device)
        rel[same_floor] = 0           # same floor → 0
        rel[either_transit] = 2       # transit-involved → 2 (overrides)

        return rel
