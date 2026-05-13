"""DSAenc: Dual-Horizon Spatial Attention Encoder for DRL-SCFO.

Implements two masked self-attention branches (intra-floor + cross-floor) and
fuses their outputs via ``adaptive`` (learned per-dimension weights), ``equal``
(fixed 0.5/0.5), or ``concat`` (concat + linear).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from tensordict import TensorDict

from rl4co.models.nn.env_embeddings import env_init_embedding
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization, SkipConnection

from .pfim import PFIM


def _floor_attention_bias(floor_id_total: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive logits masks for intra / inter branches.

    intra: attend to same-floor nodes or elevator nodes (floor id 0, index != depot).
    inter: attend to nodes on a different floor id than the query node.
    """
    bsz, n = floor_id_total.shape
    device = floor_id_total.device
    fi = floor_id_total.unsqueeze(2)
    fj = floor_id_total.unsqueeze(1)
    idx_j = torch.arange(n, device=device).view(1, 1, n).expand(bsz, n, n)
    j_is_lift = (fj == 0) & (idx_j != 0)
    intra_ok = (fi == fj) | j_is_lift
    inter_ok = fi != fj
    neg = torch.finfo(torch.float32).min / 4
    intra_bias = torch.where(intra_ok, torch.zeros((), device=device, dtype=torch.float32), neg)
    inter_bias = torch.where(inter_ok, torch.zeros((), device=device, dtype=torch.float32), neg)
    return intra_bias, inter_bias


class _MaskedSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, bias: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        pair_bias: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B,N,D], pair_bias: [B,N,N] additive to scores, attn_bias: [B,H,N,N] optional PFIM."""
        bsz, n_nodes, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + pair_bias.unsqueeze(1)
        if attn_bias is not None:
            scores = scores + attn_bias
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_nodes, self.embed_dim)
        return self.out(out)


class _DSAAttentionLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        feedforward_hidden: int = 512,
        normalization: str | None = "batch",
    ):
        super().__init__()
        self.attn = _MaskedSelfAttention(embed_dim, num_heads)
        self.norm1 = Normalization(embed_dim, normalization)
        self.ffn_skip = SkipConnection(
            MLP(
                input_dim=embed_dim,
                output_dim=embed_dim,
                num_neurons=[feedforward_hidden] if feedforward_hidden > 0 else [],
                hidden_act="ReLU",
            )
        )
        self.norm2 = Normalization(embed_dim, normalization)

    def forward(self, x: torch.Tensor, pair_bias: torch.Tensor, attn_bias: torch.Tensor | None):
        x = x + self.attn(x, pair_bias=pair_bias, attn_bias=attn_bias)
        x = self.norm1(x)
        x = self.ffn_skip(x)
        x = self.norm2(x)
        return x


class DSAEncoder(nn.Module):
    """Dual-Horizon Spatial Attention Encoder (DSAenc) with configurable fusion."""

    def __init__(
        self,
        pfim: PFIM,
        embed_dim: int = 128,
        env_name: str = "mfpdp",
        num_heads: int = 8,
        num_layers: int = 2,
        normalization: str = "batch",
        feedforward_hidden: int = 512,
        fusion_mode: str = "adaptive",
        use_pfim_bias: bool = True,
    ):
        super().__init__()
        assert fusion_mode in ("adaptive", "equal", "concat")
        self.pfim = pfim
        self.fusion_mode = fusion_mode
        self.use_pfim_bias = use_pfim_bias
        self.init_embedding = env_init_embedding(env_name, {"embed_dim": embed_dim})

        self.intra_layers = nn.ModuleList(
            [
                _DSAAttentionLayer(embed_dim, num_heads, feedforward_hidden, normalization)
                for _ in range(num_layers)
            ]
        )
        self.inter_layers = nn.ModuleList(
            [
                _DSAAttentionLayer(embed_dim, num_heads, feedforward_hidden, normalization)
                for _ in range(num_layers)
            ]
        )

        if fusion_mode == "adaptive":
            self.beta = nn.Parameter(torch.zeros(embed_dim))
            self.gamma = nn.Parameter(torch.zeros(embed_dim))
        elif fusion_mode == "concat":
            self.fuse_proj = nn.Linear(2 * embed_dim, embed_dim)

    def forward(self, td: TensorDict, mask=None):
        del mask
        self.pfim.precompute(td)
        enc_bias = self.pfim.get_encoder_bias() if self.use_pfim_bias else None

        floor_id = td["floor_id_total"]
        intra_b, inter_b = _floor_attention_bias(floor_id)

        init_h = self.init_embedding(td)
        h_i = init_h
        h_t = init_h
        for lin, lnt in zip(self.intra_layers, self.inter_layers, strict=True):
            h_i = lin(h_i, intra_b, enc_bias)
            h_t = lnt(h_t, inter_b, enc_bias)

        if self.fusion_mode == "adaptive":
            w = torch.softmax(torch.stack([self.beta, self.gamma], dim=0), dim=0)
            h = w[0] * h_i + w[1] * h_t
        elif self.fusion_mode == "equal":
            h = 0.5 * h_i + 0.5 * h_t
        else:
            h = self.fuse_proj(torch.cat([h_i, h_t], dim=-1))

        return h, init_h
