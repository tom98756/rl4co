"""SRoPE + Hub Route (SRoPE-HR).

Combines two complementary mechanisms:
  1. SRoPE: 2D Structural RoPE for spatial awareness in N×N attention
     - Coordinates injected every layer via rotary encoding (never diluted)
     - Floor-conditional: same-floor uses full RoPE, cross-floor dampened
  2. Hub Route: hierarchical information flow via physical hubs
     - Gather: hubs collect floor info
     - Exchange: hubs communicate
     - Scatter: nodes query hubs

SRoPE replaces TopoV2's precomputed distance matrix — zero extra params.
Hub Route provides structured cross-floor information channels.

Together they address both needs:
  - SRoPE: "how far apart are nodes?" (spatial)
  - Hub Route: "how should info flow across floors?" (structural)

This is the "no precomputed distance" counterpart of v5nb (TopoV2 + hub route).
"""

import torch
import torch.nn as nn
import math
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


# ============================================================
# SRoPE components (from srope_encoder.py)
# ============================================================

def apply_rotary_2d(x, cos_x, sin_x, cos_y, sin_y):
    d = x.shape[-1]
    d_half = d // 2
    x1, x2 = x[..., :d_half], x[..., d_half:]

    x1_pairs = x1.unflatten(-1, (-1, 2))
    x1_rot = torch.stack([
        x1_pairs[..., 0] * cos_x - x1_pairs[..., 1] * sin_x,
        x1_pairs[..., 0] * sin_x + x1_pairs[..., 1] * cos_x,
    ], dim=-1).flatten(-2)

    x2_pairs = x2.unflatten(-1, (-1, 2))
    x2_rot = torch.stack([
        x2_pairs[..., 0] * cos_y - x2_pairs[..., 1] * sin_y,
        x2_pairs[..., 0] * sin_y + x2_pairs[..., 1] * cos_y,
    ], dim=-1).flatten(-2)

    return torch.cat([x1_rot, x2_rot], dim=-1)


class StructuralRoPE2D(nn.Module):
    def __init__(self, head_dim, num_heads):
        super().__init__()
        d_half = head_dim // 2
        n_freq = d_half // 2
        init_freq = 1.0 / (10.0 ** (torch.arange(0, n_freq).float() / n_freq))
        self.freq_x = nn.Parameter(init_freq.clone())
        self.freq_y = nn.Parameter(init_freq.clone())

    def forward(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        theta_x = x.unsqueeze(-1) * self.freq_x.unsqueeze(0).unsqueeze(0) * math.pi * 2
        theta_y = y.unsqueeze(-1) * self.freq_y.unsqueeze(0).unsqueeze(0) * math.pi * 2
        return theta_x.cos().unsqueeze(1), theta_x.sin().unsqueeze(1), \
               theta_y.cos().unsqueeze(1), theta_y.sin().unsqueeze(1)


class FloorCondRoPEAttention(nn.Module):
    """MHA with 2D Structural RoPE + floor-conditional blending."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim, num_heads)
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


# ============================================================
# Hub Route components (lightweight, from v6/HRMPv3)
# ============================================================

class HubExchangeLight(nn.Module):
    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_route):
        B, L, D = h_route.shape
        H, d = self.num_heads, self.head_dim
        x = self.down(h_route)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return h_route + self.up(out)


class PureScatter(nn.Module):
    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_node, h_route):
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim
        q = self.W_q(h_node).reshape(B, N, H, d).transpose(1, 2)
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)
        score = q @ k.transpose(-2, -1) * self.scale
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


# ============================================================
# SRoPE-HR Layer and Encoder
# ============================================================

class SRoPEHRLayer(nn.Module):
    """SRoPE attention + Hub Route + FFN.

    Flow:
      1. SRoPE MHA: spatial-aware N×N attention (coordinates via RoPE)
      2. Gather: hubs collect floor info from h_node
      3. Exchange: hubs communicate
      4. Scatter: nodes query hubs
      5. FFN
    """

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # SRoPE MHA
        self.attn = FloorCondRoPEAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # Hub route
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = PureScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h_node, h_route, floor_id, hub_idx):
        """Update route embeddings with floor info from h_node."""
        B, N, D = h_node.shape
        L = hub_idx.shape[0]

        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        floor_info = torch.zeros(B, L, D, device=h_node.device, dtype=h_node.dtype)
        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            mask = (floor_id == floor_val)
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h_node * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            floor_info[:, hub_i] = floor_info[:, hub_i] + floor_mean

        return h_route + floor_info

    def forward(self, h_node, h_route, coords, floor_id, hub_idx):
        # Step 1: SRoPE MHA
        h_node = self.attn_norm(h_node + self.attn(h_node, coords, floor_id))

        # Step 2-4: Hub Route
        h_route = self._gather(h_node, h_route, floor_id, hub_idx)
        h_route = self.exchange(h_route)
        h_scatter = self.scatter(h_node, h_route)
        h_node = self.hub_norm(h_node + h_scatter)

        # Step 5: FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))
        return h_node, h_route


class SRoPEHREncoder(nn.Module):
    """SRoPE + Hub Route encoder.

    SRoPE provides spatial awareness (replaces TopoV2).
    Hub Route provides hierarchical cross-floor information flow.
    Dual embedding: h_node for spatial, h_route for routing.
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SRoPEHRLayer(embed_dim, num_heads, hub_dim, hub_heads,
                         ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        coords = td["locs"]
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]

        h_node = init_h
        h_route = init_h[:, hub_idx, :].clone()

        for layer in self.layers:
            h_node, h_route = layer(h_node, h_route, coords, floor_id, hub_idx)

        return h_node, init_h
