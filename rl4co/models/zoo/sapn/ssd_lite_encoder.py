"""SSD-lite: Streamlined Structure-aware Selective Dispatch.

Removes redundancy from SSD:
  - No Scatter (dispatch IS the scatter)
  - No dispatch_proj (hub embedding used directly as context)

Per-layer flow:
  1. Gather: hubs collect floor summaries (no extra params)
  2. Exchange: hubs communicate (lightweight self-attention)
  3. Dispatch-to-Q: hub context directly added to attention queries
  4. SRoPE-MHA: spatially-aware attention with routing guidance
  5. FFN

Key insight: in SSD, Scatter adds hub info to h_node, then W_ctx projects
it for Q injection. This is equivalent to directly injecting hub info into Q
with a single projection — which is just W_q applied to the hub context.
So we can skip both Scatter and dispatch_proj entirely.

Expected params: ~1.35M (+5% over POMO-floor)
vs SSD: 1.55M (+20%)
vs TopoV2: 2.02M (+56%)
"""

import torch
import torch.nn as nn
import math
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


# ============================================================
# RoPE utilities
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
    def __init__(self, head_dim):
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


# ============================================================
# Hub Exchange
# ============================================================

class HubExchange(nn.Module):
    """Lightweight self-attention among hubs."""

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


# ============================================================
# Dispatch-augmented RoPE Attention (no separate dispatch_proj)
# ============================================================

class DispatchRoPEAttentionLite(nn.Module):
    """RoPE attention where Q is augmented with hub context directly.

    q_i = W_q(h_i + gate * context_i)
    k_j = W_k(h_j)
    v_j = W_v(h_j)

    Context is added BEFORE W_q projection, so W_q handles both.
    K and V use original h only — dispatch only affects attention routing.
    """

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Separate Q from KV to avoid double computation
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_kv = nn.Linear(embed_dim, 2 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim)
        self.cross_floor_logit = nn.Parameter(torch.full((num_heads,), -2.0))

        # Learnable gate for dispatch context strength
        self.dispatch_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, h, coords, floor_id, dispatch_ctx):
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        # Q from augmented input (h + gated context)
        gate = torch.sigmoid(self.dispatch_gate)
        q = self.W_q(h + gate * dispatch_ctx).reshape(B, N, H, d)

        # K, V from original h only
        kv = self.W_kv(h).reshape(B, N, 2, H, d)
        k, v = kv.unbind(2)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # RoPE
        cos_x, sin_x, cos_y, sin_y = self.rope(coords)
        q_rope = apply_rotary_2d(q, cos_x, sin_x, cos_y, sin_y)
        k_rope = apply_rotary_2d(k, cos_x, sin_x, cos_y, sin_y)

        score_rope = q_rope @ k_rope.transpose(-2, -1) * self.scale
        score_sem = q @ k.transpose(-2, -1) * self.scale

        # Floor conditioning
        same_floor = (floor_id.unsqueeze(-1) == floor_id.unsqueeze(-2)).float().unsqueeze(1)
        damp = torch.sigmoid(self.cross_floor_logit).view(1, H, 1, 1)
        rope_weight = same_floor + (1 - same_floor) * damp

        score = rope_weight * score_rope + (1 - rope_weight) * score_sem

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


# ============================================================
# SSD-lite Layer
# ============================================================

class SSDLiteLayer(nn.Module):
    """Streamlined SSD layer.

    1. Gather: hubs collect floor info (no params)
    2. Exchange: hubs communicate (lightweight)
    3. Dispatch-to-Q: hub context directly augments queries
    4. SRoPE-MHA with dispatch
    5. FFN
    """

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Hub Exchange
        self.exchange = HubExchange(embed_dim, hub_dim, hub_heads)

        # Dispatch-augmented RoPE attention
        self.attn = DispatchRoPEAttentionLite(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h_node, h_route, coords, hub_idx):
        """Hubs collect info from nodes weighted by inverse distance.

        Each hub attends to all nodes, with closer nodes contributing more.
        No floor assignment needed — purely distance-based.
        """
        B, N, D = h_node.shape
        L = hub_idx.shape[0]

        # Hub coordinates [B, L, 2]
        hub_coords = coords[:, hub_idx, :]

        # Distance from each hub to each node [B, L, N]
        dist = torch.cdist(hub_coords, coords)  # [B, L, N]

        # Inverse distance weighting (softmax with temperature)
        weight = torch.softmax(-dist * 5.0, dim=-1)  # [B, L, N]

        # Weighted aggregation
        floor_info = torch.bmm(weight, h_node)  # [B, L, D]

        return h_route + floor_info

    def _dispatch(self, h_route, coords, hub_idx):
        """Each node gets hub context weighted by inverse distance to hubs.

        Closer hubs contribute more — physically meaningful:
        "use the nearest elevator preferentially."
        No extra parameters needed.
        """
        B, N, D = h_route.shape[0], coords.shape[1], h_route.shape[2]
        L = hub_idx.shape[0]

        # Hub coordinates [B, L, 2]
        hub_coords = coords[:, hub_idx, :]

        # Distance from each node to each hub [B, N, L]
        dist = torch.cdist(coords, hub_coords)  # [B, N, L]

        # Inverse distance weighting
        weight = torch.softmax(-dist * 5.0, dim=-1)  # [B, N, L]

        # Weighted hub context
        dispatch_ctx = torch.bmm(weight, h_route)  # [B, N, D]

        return dispatch_ctx

    def forward(self, h_node, h_route, coords, floor_id, hub_idx):
        # Step 1-2: Gather + Exchange
        h_route = self._gather(h_node, h_route, coords, hub_idx)
        h_route = self.exchange(h_route)

        # Step 3: Dispatch — distance-weighted hub context
        dispatch_ctx = self._dispatch(h_route, coords, hub_idx)

        # Step 4: Dispatch-augmented RoPE attention
        h_node = self.attn_norm(h_node + self.attn(h_node, coords, floor_id, dispatch_ctx))

        # Step 5: FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


class SSDLiteEncoder(nn.Module):
    """SSD-lite: streamlined Structure-aware Selective Dispatch.

    Same design as SSD but without Scatter and dispatch_proj.
    Hub context is directly injected into Q via gated addition.
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SSDLiteLayer(embed_dim, num_heads, hub_dim, hub_heads,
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
