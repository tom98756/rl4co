"""SSD-v2: Full-Attention Three-Step Routing with Dispatch-augmented RoPE.

Upgrades from SSD:
  1. Gather: mean pooling → cross-attention (hub attends to nodes)
  2. Dispatch: hard floor assignment → cross-attention (node attends to hubs)

All three routing steps are now attention-based:
  Gather:   hub queries nodes  (cross-attention, hub selects what to collect)
  Exchange: hub queries hubs   (self-attention, hubs communicate)
  Dispatch: node queries hubs  (cross-attention, node selects routing context)

The dispatch context is injected into the query of the main RoPE attention,
preserving the key insight from SSD: routing info guides attention decisions.

Physical analogy (logistics network):
  Gather:   dispatch centers monitor package flow from their zones
  Exchange: dispatch centers share load/capacity info with each other
  Dispatch: each package gets routing instructions from relevant centers
  Delivery: driver uses routing instructions + local knowledge (RoPE)
            to decide visit order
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
# Full-Attention Three-Step Routing
# ============================================================

class AttentionGather(nn.Module):
    """Hub attends to all nodes to collect information.

    Each hub uses cross-attention to selectively gather info from nodes,
    replacing the crude mean-pooling approach.
    """

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Hub generates queries, nodes provide keys and values
        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_route, h_node):
        """
        Args:
            h_route: [B, L, D] hub embeddings (queries)
            h_node: [B, N, D] node embeddings (keys, values)
        Returns:
            updated h_route: [B, L, D]
        """
        B, L, D = h_route.shape
        N = h_node.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]
        k = self.W_k(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]
        v = self.W_v(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]

        score = q @ k.transpose(-2, -1) * self.scale  # [B, H, L, N]
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)  # [B, L, hub_dim]

        return h_route + self.out_proj(out)


class HubExchange(nn.Module):
    """Self-attention among hubs."""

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


class AttentionDispatch(nn.Module):
    """Node attends to all hubs to get routing context.

    Each node uses cross-attention to selectively receive routing
    instructions from hubs, replacing hard floor-based assignment.
    """

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Node generates queries, hubs provide keys and values
        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_node, h_route):
        """
        Args:
            h_node: [B, N, D] node embeddings (queries)
            h_route: [B, L, D] hub embeddings (keys, values)
        Returns:
            dispatch_ctx: [B, N, D] routing context for each node
        """
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]

        score = q @ k.transpose(-2, -1) * self.scale  # [B, H, N, L]
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)  # [B, N, hub_dim]

        return self.out_proj(out)


# ============================================================
# Dispatch-augmented RoPE Attention
# ============================================================

class DispatchRoPEAttention(nn.Module):
    """RoPE attention where Q is augmented with hub routing context."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.W_ctx = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.rope = StructuralRoPE2D(self.head_dim)
        self.cross_floor_logit = nn.Parameter(torch.full((num_heads,), -2.0))

    def forward(self, h, coords, floor_id, dispatch_ctx):
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)

        # Inject routing context into query
        ctx = self.W_ctx(dispatch_ctx).reshape(B, N, H, d)
        q = q + ctx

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
# SSD-v2 Layer and Encoder
# ============================================================

class SSDv2Layer(nn.Module):
    """Full-Attention Three-Step Routing + Dispatch-augmented RoPE.

    1. Gather: hub cross-attends to nodes (selective collection)
    2. Exchange: hub self-attention (inter-hub communication)
    3. Dispatch: node cross-attends to hubs (selective routing context)
    4. RoPE MHA with dispatch-augmented queries
    5. FFN
    """

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Three-step routing
        self.gather = AttentionGather(embed_dim, hub_dim, hub_heads)
        self.exchange = HubExchange(embed_dim, hub_dim, hub_heads)
        self.dispatch = AttentionDispatch(embed_dim, hub_dim, hub_heads)

        # Dispatch-augmented RoPE attention
        self.attn = DispatchRoPEAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h_node, h_route, coords, floor_id):
        # Step 1: Gather (hub ← nodes via attention)
        h_route = self.gather(h_route, h_node)

        # Step 2: Exchange (hub ↔ hub)
        h_route = self.exchange(h_route)

        # Step 3: Dispatch (node ← hubs via attention → context)
        dispatch_ctx = self.dispatch(h_node, h_route)

        # Step 4: Dispatch-augmented RoPE attention
        h_node = self.attn_norm(h_node + self.attn(h_node, coords, floor_id, dispatch_ctx))

        # Step 5: FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


class SSDv2Encoder(nn.Module):
    """SSD-v2: Full-Attention Three-Step Routing encoder.

    All routing steps use attention:
      Gather (hub←node) + Exchange (hub↔hub) + Dispatch (node←hub)
    Dispatch context injected into RoPE attention queries.
    """

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            SSDv2Layer(embed_dim, num_heads, hub_dim, hub_heads,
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
            h_node, h_route = layer(h_node, h_route, coords, floor_id)

        return h_node, init_h
