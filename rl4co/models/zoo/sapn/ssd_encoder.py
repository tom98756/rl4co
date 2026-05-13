"""Structure-aware Selective Dispatch (SSD).

Three-step hub routing where the output is injected into attention queries
rather than node embeddings. This preserves the routing framework while
avoiding the information dilution problem of Scatter.

Architecture per layer:
  1. Gather: hubs collect floor-level summaries
  2. Exchange: hubs communicate via self-attention
  3. Dispatch: each node receives a "routing context" from its nearest hub,
     which is added to its query vector in the subsequent RoPE attention.

  q_i = RoPE(W_q(h_i) + W_ctx(context_i), coords_i)
  k_j = RoPE(W_k(h_j), coords_j)
  score(i,j) = q_i · k_j / √d

Why inject into Q instead of h_node:
  - Q directly controls "who to attend to" — the routing decision
  - h_node injection gets diluted by residual connections over layers
  - Q injection is fresh every layer (context recomputed each layer)

Physical analogy:
  - Hub = dispatch center that knows global state
  - Context = routing instruction ("prioritize nodes near elevator 2")
  - RoPE = spatial awareness ("how far is each node")
  - Together: spatially-aware routing decisions guided by hub intelligence

Combines SRoPE (spatial) + hub routing (structural) without interference.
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
# Hub Route: Gather + Exchange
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
# Dispatch-augmented RoPE Attention
# ============================================================

class DispatchRoPEAttention(nn.Module):
    """RoPE attention where Q is augmented with hub routing context.

    Each node's query = W_q(h_node) + W_ctx(hub_context)
    Hub context comes from the Dispatch step of the routing framework.
    """

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.W_ctx = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim)

        # Floor conditioning for RoPE
        self.cross_floor_logit = nn.Parameter(torch.full((num_heads,), -2.0))

    def forward(self, h, coords, floor_id, dispatch_ctx):
        """
        Args:
            h: [B, N, D] node embeddings
            coords: [B, N, 2]
            floor_id: [B, N]
            dispatch_ctx: [B, N, D] routing context from hub dispatch
        """
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)

        # Inject routing context into query
        ctx = self.W_ctx(dispatch_ctx).reshape(B, N, H, d)
        q = q + ctx  # [B, N, H, d]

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
# SSD Layer
# ============================================================

class SSDLayer(nn.Module):
    """Structure-aware Selective Dispatch layer.

    1. Gather: hubs collect floor summaries
    2. Exchange: hubs communicate
    3. Dispatch: nodes get routing context from nearest hub
    4. RoPE MHA with dispatch-augmented queries
    5. FFN
    """

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Hub route
        self.exchange = HubExchange(embed_dim, hub_dim, hub_heads)

        # Dispatch: project hub embedding to node context
        self.dispatch_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Dispatch-augmented RoPE attention
        self.attn = DispatchRoPEAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _gather(self, h_node, h_route, coords, hub_idx):
        """Hubs collect info from nodes weighted by inverse distance.

        Each hub attends to all nodes, with closer nodes contributing more.
        Physically: each elevator monitors nearby packages more closely.
        """
        B, N, D = h_node.shape
        L = hub_idx.shape[0]

        # Hub coordinates [B, L, 2]
        hub_coords = coords[:, hub_idx, :]

        # Distance from each hub to each node [B, L, N]
        dist = torch.cdist(hub_coords, coords)  # [B, L, N]

        # Inverse distance weighting (temperature=5 for sharpness)
        weight = torch.softmax(-dist * 5.0, dim=-1)  # [B, L, N]

        # Weighted aggregation
        floor_info = torch.bmm(weight, h_node)  # [B, L, D]

        return h_route + floor_info

    def _dispatch(self, h_node, h_route, coords, hub_idx):
        """Each node gets routing context weighted by distance to hubs.

        Closer hubs contribute more — physically meaningful:
        "use the nearest elevator preferentially."
        """
        B, N, D = h_node.shape
        L = hub_idx.shape[0]

        # Project hub embeddings to dispatch context space
        hub_ctx = self.dispatch_proj(h_route)  # [B, L, D]

        # Hub coordinates [B, L, 2]
        hub_coords = coords[:, hub_idx, :]

        # Distance from each node to each hub [B, N, L]
        dist = torch.cdist(coords, hub_coords)  # [B, N, L]

        # Inverse distance weighting
        weight = torch.softmax(-dist * 5.0, dim=-1)  # [B, N, L]

        # Weighted hub context
        dispatch_ctx = torch.bmm(weight, hub_ctx)  # [B, N, D]

        return dispatch_ctx

    def forward(self, h_node, h_route, coords, floor_id, hub_idx):
        # Step 1-2: Gather (distance-weighted) + Exchange
        h_route = self._gather(h_node, h_route, coords, hub_idx)
        h_route = self.exchange(h_route)

        # Step 3: Dispatch — distance-weighted hub context
        dispatch_ctx = self._dispatch(h_node, h_route, coords, hub_idx)

        # Step 4: Dispatch-augmented RoPE attention
        h_node = self.attn_norm(h_node + self.attn(h_node, coords, floor_id, dispatch_ctx))

        # Step 5: FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


class SSDEncoder(nn.Module):
    """Structure-aware Selective Dispatch encoder.

    Combines:
    - Three-step hub routing (Gather → Exchange → Dispatch)
    - 2D Structural RoPE for spatial awareness
    - Dispatch context injection into attention queries
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SSDLayer(embed_dim, num_heads, hub_dim, hub_heads,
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
