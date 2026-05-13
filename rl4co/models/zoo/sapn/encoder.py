"""Structure-Aware Partition Network (SAPN) — Encoder v2.

Soft Partition Bias Attention:
  - Full attention (no masking) preserves global information flow
  - Learnable additive bias encodes partition structure:
      * same-partition pairs get one bias
      * cross-partition pairs get another
      * transit-involved pairs get a third
  - Per-head biases let different heads specialise (local vs global)
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class PartitionBiasAttention(nn.Module):
    """MHA with additive partition-structure bias on attention logits."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim

        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # 3 learnable bias scalars per head:
        #   [0] same partition, [1] cross partition, [2] transit-involved
        self.partition_bias = nn.Parameter(torch.zeros(num_heads, 3))

    def forward(self, x: Tensor, relation_type: Tensor) -> Tensor:
        """
        Args:
            x: [B, N, D]
            relation_type: [B, N, N] long tensor with values in {0, 1, 2}
                0 = same partition
                1 = cross partition (neither is transit)
                2 = transit-involved (at least one is transit)
        """
        B, N, D = x.shape
        H = self.num_heads

        qkv = self.Wqkv(x).reshape(B, N, 3, H, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, d]
        q = q.transpose(1, 2)  # [B, H, N, d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard attention logits
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, N, N]

        # Add partition bias: gather per-head bias for each (i,j) pair
        # partition_bias: [H, 3], relation_type: [B, N, N]
        bias = self.partition_bias[:, relation_type.long()]  # [H, B, N, N]
        bias = bias.permute(1, 0, 2, 3)  # [B, H, N, N]
        attn = attn + bias

        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, N, d]
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class PartitionBiasLayer(nn.Module):
    """Transformer layer with partition-bias attention."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        self.attn = PartitionBiasAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, relation_type: Tensor) -> Tensor:
        h = self.attn_norm(h + self.attn(h, relation_type))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class PartitionBiasNetwork(nn.Module):
    """Stack of PartitionBiasLayers."""

    def __init__(self, num_heads=8, embed_dim=128, num_layers=6,
                 normalization="instance", ff_hidden=512):
        super().__init__()
        self.layers = nn.ModuleList([
            PartitionBiasLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, x: Tensor, relation_type: Tensor) -> Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, relation_type)
        return h


class PartitionAttentionEncoder(nn.Module):
    """Encoder for SAPN v2.

    Full attention + learnable partition bias.
    Builds relation_type from td["floor_id"]:
        0 = same partition (same floor, neither is transit)
        1 = cross partition (different floor, neither is transit)
        2 = transit-involved (at least one node is transit/elevator)
    """

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.init_embedding = init_embedding
        self.net = PartitionBiasNetwork(
            num_heads, embed_dim, num_layers, normalization, ff_hidden
        )

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        relation_type = self._build_relation_type(td)
        h = self.net(init_h, relation_type)
        return h, init_h

    @staticmethod
    def _build_relation_type(td):
        """Build pairwise relation type from floor_id.

        Returns [B, N, N] long tensor:
            0 = same partition
            1 = cross partition
            2 = transit-involved
        """
        floor_id = td["floor_id"]  # [B, N]
        B, N = floor_id.shape

        transit = (floor_id == 0)  # [B, N]
        i_transit = transit.unsqueeze(2).expand(B, N, N)
        j_transit = transit.unsqueeze(1).expand(B, N, N)
        either_transit = i_transit | j_transit

        fi = floor_id.unsqueeze(2)
        fj = floor_id.unsqueeze(1)
        same_floor = (fi == fj)

        # Default: cross partition (1)
        rel = torch.ones(B, N, N, dtype=torch.long, device=floor_id.device)
        # Same floor → 0
        rel[same_floor] = 0
        # Transit-involved → 2 (overrides same/cross)
        rel[either_transit] = 2

        return rel
