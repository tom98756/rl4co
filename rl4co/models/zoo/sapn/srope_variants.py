"""SRoPE variants for ablation and improvement.

SRoPE-pure: removes floor conditioning entirely. Pure 2D RoPE on all pairs.
  Hypothesis: floor conditioning hurts 3F because it over-dampens cross-floor
  attention. Coordinates alone may be enough — same-floor nodes naturally
  have similar coordinate patterns.

SRoPE-v2: higher frequency range for better resolution on [0,1] coordinates.
  Hypothesis: default frequencies (1/10^(i/n)) are too low for [0,1] range,
  causing poor distance discrimination. Higher frequencies (1/4^(i/n)) give
  more rotation per unit distance, improving spatial resolution.

SRoPE-v3: combines both — no floor conditioning + higher frequencies.
"""

import torch
import torch.nn as nn
import math
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization
from .srope_encoder import apply_rotary_2d, StructuralRoPE2D


# ============================================================
# SRoPE-pure: no floor conditioning
# ============================================================

class PureRoPEAttention(nn.Module):
    """MHA with 2D RoPE on ALL node pairs. No floor conditioning."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim, num_heads)

    def forward(self, h, coords):
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos_x, sin_x, cos_y, sin_y = self.rope(coords)
        q = apply_rotary_2d(q, cos_x, sin_x, cos_y, sin_y)
        k = apply_rotary_2d(k, cos_x, sin_x, cos_y, sin_y)

        score = q @ k.transpose(-2, -1) * self.scale
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class SRoPEPureLayer(nn.Module):
    def __init__(self, embed_dim, num_heads=8,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.attn = PureRoPEAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h, coords):
        h = self.attn_norm(h + self.attn(h, coords))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class SRoPEPureEncoder(nn.Module):
    """Pure 2D RoPE, no floor conditioning."""

    def __init__(self, embed_dim=128, num_heads=8,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SRoPEPureLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        coords = td["locs"]

        h = init_h
        for layer in self.layers:
            h = layer(h, coords)
        return h, init_h


# ============================================================
# SRoPE-v2: higher frequency range
# ============================================================

class StructuralRoPE2D_HiFreq(nn.Module):
    """2D RoPE with higher frequency range for [0,1] coordinates."""

    def __init__(self, head_dim, num_heads, base=4.0):
        super().__init__()
        d_half = head_dim // 2
        n_freq = d_half // 2
        # Higher base → higher frequencies → better resolution on [0,1]
        init_freq = 1.0 / (base ** (torch.arange(0, n_freq).float() / n_freq))
        self.freq_x = nn.Parameter(init_freq.clone())
        self.freq_y = nn.Parameter(init_freq.clone())

    def forward(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        theta_x = x.unsqueeze(-1) * self.freq_x.unsqueeze(0).unsqueeze(0) * math.pi * 2
        theta_y = y.unsqueeze(-1) * self.freq_y.unsqueeze(0).unsqueeze(0) * math.pi * 2
        return theta_x.cos().unsqueeze(1), theta_x.sin().unsqueeze(1), \
               theta_y.cos().unsqueeze(1), theta_y.sin().unsqueeze(1)


class FloorCondRoPEv2Attention(nn.Module):
    """Floor-conditioned RoPE with higher frequencies."""

    def __init__(self, embed_dim, num_heads=8, freq_base=4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D_HiFreq(self.head_dim, num_heads, freq_base)
        self.cross_floor_logit = nn.Parameter(torch.full((num_heads,), -2.0))

    def forward(self, h, coords, floor_id):
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos_x, sin_x, cos_y, sin_y = self.rope(coords)
        q_rope = apply_rotary_2d(q, cos_x, sin_x, cos_y, sin_y)
        k_rope = apply_rotary_2d(k, cos_x, sin_x, cos_y, sin_y)

        score_rope = q_rope @ k_rope.transpose(-2, -1) * self.scale
        score_sem = q @ k.transpose(-2, -1) * self.scale

        same_floor = (floor_id.unsqueeze(-1) == floor_id.unsqueeze(-2)).float().unsqueeze(1)
        damp = torch.sigmoid(self.cross_floor_logit).view(1, H, 1, 1)
        rope_weight = same_floor + (1 - same_floor) * damp

        score = rope_weight * score_rope + (1 - rope_weight) * score_sem
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class SRoPEv2Layer(nn.Module):
    def __init__(self, embed_dim, num_heads=8, freq_base=4.0,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.attn = FloorCondRoPEv2Attention(embed_dim, num_heads, freq_base)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h, coords, floor_id):
        h = self.attn_norm(h + self.attn(h, coords, floor_id))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class SRoPEv2Encoder(nn.Module):
    """SRoPE with higher frequency range."""

    def __init__(self, embed_dim=128, num_heads=8, freq_base=4.0,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SRoPEv2Layer(embed_dim, num_heads, freq_base, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        coords = td["locs"]
        floor_id = td["floor_id"]

        h = init_h
        for layer in self.layers:
            h = layer(h, coords, floor_id)
        return h, init_h


# ============================================================
# SRoPE-v3: pure (no floor cond) + higher frequencies
# ============================================================

class PureRoPEv3Attention(nn.Module):
    """Pure 2D RoPE with higher frequencies. No floor conditioning."""

    def __init__(self, embed_dim, num_heads=8, freq_base=4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D_HiFreq(self.head_dim, num_heads, freq_base)

    def forward(self, h, coords):
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos_x, sin_x, cos_y, sin_y = self.rope(coords)
        q = apply_rotary_2d(q, cos_x, sin_x, cos_y, sin_y)
        k = apply_rotary_2d(k, cos_x, sin_x, cos_y, sin_y)

        score = q @ k.transpose(-2, -1) * self.scale
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class SRoPEv3Layer(nn.Module):
    def __init__(self, embed_dim, num_heads=8, freq_base=4.0,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        self.attn = PureRoPEv3Attention(embed_dim, num_heads, freq_base)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h, coords):
        h = self.attn_norm(h + self.attn(h, coords))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class SRoPEv3Encoder(nn.Module):
    """Pure 2D RoPE + higher frequencies. No floor conditioning."""

    def __init__(self, embed_dim=128, num_heads=8, freq_base=4.0,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SRoPEv3Layer(embed_dim, num_heads, freq_base, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        coords = td["locs"]

        h = init_h
        for layer in self.layers:
            h = layer(h, coords)
        return h, init_h
