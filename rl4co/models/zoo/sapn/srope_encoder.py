"""2D Structural RoPE Encoder (SRoPE).

Core idea: adapt Rotary Position Embedding from 1D sequences to 2D
spatial coordinates with floor-conditional modulation.

In standard Transformers, RoPE encodes sequential position into Q/K
so that attention scores naturally reflect positional distance.
We extend this to 2D coordinates:

  head_dim is split into two halves:
    - first half: rotated by x-coordinate × learnable frequencies
    - second half: rotated by y-coordinate × learnable frequencies

  q_i' · k_j' automatically contains cos(Δx·freq) and cos(Δy·freq) terms,
  making attention scores distance-aware WITHOUT precomputed distance matrices.

Floor-conditional modulation:
  - Same floor: RoPE active → attention reflects spatial distance
  - Diff floor: RoPE dampened → attention falls back to semantic similarity
    (because cross-floor coordinate difference ≠ actual movement cost)

  This is implemented as a learnable per-head cross-floor dampening factor.

Can be combined with hub route for hierarchical information flow.
"""

import torch
import torch.nn as nn
import math
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


def apply_rotary_2d(x: Tensor, cos_x: Tensor, sin_x: Tensor,
                    cos_y: Tensor, sin_y: Tensor) -> Tensor:
    """Apply 2D rotary embedding to tensor x.

    Args:
        x: [B, H, N, d] where d is split into two halves for x/y
        cos_x, sin_x: [B, 1, N, d//2] rotation for x-coordinate
        cos_y, sin_y: [B, 1, N, d//2] rotation for y-coordinate
    Returns:
        rotated x: [B, H, N, d]
    """
    d = x.shape[-1]
    d_half = d // 2

    # Split into x-part and y-part
    x1, x2 = x[..., :d_half], x[..., d_half:]

    # Rotate x-part by x-coordinate
    x1_pairs = x1.unflatten(-1, (-1, 2))  # [..., d_half//2, 2]
    x1_rot = torch.stack([
        x1_pairs[..., 0] * cos_x - x1_pairs[..., 1] * sin_x,
        x1_pairs[..., 0] * sin_x + x1_pairs[..., 1] * cos_x,
    ], dim=-1).flatten(-2)

    # Rotate y-part by y-coordinate
    x2_pairs = x2.unflatten(-1, (-1, 2))
    x2_rot = torch.stack([
        x2_pairs[..., 0] * cos_y - x2_pairs[..., 1] * sin_y,
        x2_pairs[..., 0] * sin_y + x2_pairs[..., 1] * cos_y,
    ], dim=-1).flatten(-2)

    return torch.cat([x1_rot, x2_rot], dim=-1)


class StructuralRoPE2D(nn.Module):
    """2D Structural Rotary Position Embedding.

    Computes rotation angles from node coordinates and applies
    to Q and K before attention score computation.
    """

    def __init__(self, head_dim, num_heads):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        d_half = head_dim // 2
        n_freq = d_half // 2  # number of frequency pairs per axis

        # Learnable frequencies for x and y axes
        # Initialize with geometric progression like standard RoPE
        init_freq = 1.0 / (10.0 ** (torch.arange(0, n_freq).float() / n_freq))
        self.freq_x = nn.Parameter(init_freq.clone())
        self.freq_y = nn.Parameter(init_freq.clone())

    def forward(self, coords: Tensor) -> tuple:
        """Compute rotation cos/sin from coordinates.

        Args:
            coords: [B, N, 2] — (x, y) coordinates
        Returns:
            cos_x, sin_x, cos_y, sin_y: each [B, 1, N, d_half//2]
        """
        x = coords[..., 0]  # [B, N]
        y = coords[..., 1]  # [B, N]

        # Scale coordinates by learnable frequencies
        # [B, N, 1] * [n_freq] → [B, N, n_freq]
        theta_x = x.unsqueeze(-1) * self.freq_x.unsqueeze(0).unsqueeze(0) * math.pi * 2
        theta_y = y.unsqueeze(-1) * self.freq_y.unsqueeze(0).unsqueeze(0) * math.pi * 2

        cos_x = theta_x.cos().unsqueeze(1)  # [B, 1, N, n_freq]
        sin_x = theta_x.sin().unsqueeze(1)
        cos_y = theta_y.cos().unsqueeze(1)
        sin_y = theta_y.sin().unsqueeze(1)

        return cos_x, sin_x, cos_y, sin_y


class FloorConditionedRoPEAttention(nn.Module):
    """Multi-head attention with 2D Structural RoPE and floor conditioning.

    Same-floor pairs: full RoPE (attention reflects spatial distance)
    Cross-floor pairs: dampened RoPE (falls back toward semantic attention)
    """

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim, num_heads)

        # Per-head learnable cross-floor dampening: σ(α) ∈ [0, 1]
        # 0 = no RoPE for cross-floor, 1 = full RoPE
        # Initialize near 0 (cross-floor RoPE dampened by default)
        self.cross_floor_logit = nn.Parameter(torch.full((num_heads,), -2.0))

    def forward(self, h: Tensor, coords: Tensor, floor_id: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            coords: [B, N, 2]
            floor_id: [B, N]
        Returns:
            output: [B, N, D]
        """
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)  # [B, H, N, d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Compute RoPE rotations from coordinates
        cos_x, sin_x, cos_y, sin_y = self.rope(coords)

        # Apply RoPE to Q and K
        q_rope = apply_rotary_2d(q, cos_x, sin_x, cos_y, sin_y)
        k_rope = apply_rotary_2d(k, cos_x, sin_x, cos_y, sin_y)

        # Scores with RoPE (spatial-aware)
        score_rope = q_rope @ k_rope.transpose(-2, -1) * self.scale

        # Scores without RoPE (pure semantic)
        score_sem = q @ k.transpose(-2, -1) * self.scale

        # Floor conditioning: blend RoPE and semantic scores
        # same_floor[b, i, j] = 1 if floor_id[b,i] == floor_id[b,j]
        same_floor = (floor_id.unsqueeze(-1) == floor_id.unsqueeze(-2)).float()  # [B, N, N]
        same_floor = same_floor.unsqueeze(1)  # [B, 1, N, N]

        # Cross-floor dampening per head
        damp = torch.sigmoid(self.cross_floor_logit).view(1, H, 1, 1)  # [1, H, 1, 1]

        # Blend: same_floor → full RoPE, cross_floor → dampened RoPE
        # rope_weight = same_floor + (1 - same_floor) * damp
        rope_weight = same_floor + (1 - same_floor) * damp

        score = rope_weight * score_rope + (1 - rope_weight) * score_sem

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class SRoPELayer(nn.Module):
    """Structural RoPE layer: floor-conditioned RoPE attention + FFN."""

    def __init__(self, embed_dim, num_heads=8,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.attn = FloorConditionedRoPEAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, coords: Tensor, floor_id: Tensor) -> Tensor:
        h = self.attn_norm(h + self.attn(h, coords, floor_id))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class SRoPEEncoder(nn.Module):
    """2D Structural RoPE encoder.

    Replaces standard MHA with floor-conditioned 2D RoPE attention.
    Coordinates are injected every layer through rotary encoding,
    preventing spatial information from being diluted.
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SRoPELayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        coords = td["locs"]       # [B, N, 2]
        floor_id = td["floor_id"]  # [B, N]

        h = init_h
        for layer in self.layers:
            h = layer(h, coords, floor_id)

        return h, init_h
