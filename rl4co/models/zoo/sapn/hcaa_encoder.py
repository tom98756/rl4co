"""Hub-Context Augmented Attention (HCAA) Encoder.

Core idea: Augment Q/K projections with hub context so that
hub-mediated indirect associations emerge NATURALLY from Q·K.

Standard MHA:
  Q_i = h_i · W_q,  K_j = h_j · W_k
  score(i,j) = Q_i · K_j  →  only direct association

HCAA:
  hub_ctx_i = Σ_k softmax(h_i · h_hub_k / √d) · h_hub_k   (hub context)
  Q_i = h_i · W_q + hub_ctx_i · W_q'
  K_j = h_j · W_k + hub_ctx_j · W_k'

  Q_i · K_j naturally contains:
    (1) h_i·Wq · h_j·Wk           — direct spatial association
    (2) h_i·Wq · hub_ctx_j·Wk'    — j's hub context affects attention
    (3) hub_ctx_i·Wq' · h_j·Wk    — i's hub context affects attention
    (4) hub_ctx_i·Wq' · hub_ctx_j·Wk'  — indirect hub-mediated association

Term (4) is exactly "if i and j are close to the same hub, they attend
to each other more" — learned, not precomputed.

Extra params per layer: W_q' and W_k' (low-rank to save params).
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HCAALayer(nn.Module):
    """MHA with hub-context augmented Q/K."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance", hub_rank=16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.embed_dim = embed_dim
        self.hub_rank = hub_rank

        # Standard Q/K/V projections
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Hub-context Q'/K' projections (low-rank: D → r → D)
        self.Wq_hub_down = nn.Linear(embed_dim, hub_rank, bias=False)
        self.Wq_hub_up = nn.Linear(hub_rank, embed_dim, bias=False)
        self.Wk_hub_down = nn.Linear(embed_dim, hub_rank, bias=False)
        self.Wk_hub_up = nn.Linear(hub_rank, embed_dim, bias=False)

        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def _hub_context(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        """Compute hub context for each node via attention to hub nodes.

        Args:
            h: [B, N, D]
            hub_idx: [L] indices of hub nodes
        Returns:
            hub_ctx: [B, N, D]
        """
        h_hub = h[:, hub_idx, :]  # [B, L, D]

        # Simple dot-product attention to hubs (no extra params)
        attn = torch.matmul(h, h_hub.transpose(-2, -1))  # [B, N, L]
        attn = attn * (self.embed_dim ** -0.5)
        attn = torch.softmax(attn, dim=-1)

        hub_ctx = torch.matmul(attn, h_hub)  # [B, N, D]
        return hub_ctx

    def forward(self, h: Tensor, hub_idx: Tensor) -> Tensor:
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        # Hub context for each node
        hub_ctx = self._hub_context(h, hub_idx)  # [B, N, D]

        # Standard Q/K/V
        qkv = self.Wqkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)

        # Hub-augmented Q/K (low-rank projection)
        q_hub = self.Wq_hub_up(self.Wq_hub_down(hub_ctx)).reshape(B, N, H, d)
        k_hub = self.Wk_hub_up(self.Wk_hub_down(hub_ctx)).reshape(B, N, H, d)

        # Augment: Q = Q_std + Q_hub, K = K_std + K_hub
        q = (q + q_hub).transpose(1, 2)  # [B, H, N, d]
        k = (k + k_hub).transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard attention with augmented Q/K
        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)

        h = self.attn_norm(h + out)
        h = self.ffn_norm(h + self.ffn(h))
        return h


class HCAAEncoder(nn.Module):
    """Hub-Context Augmented Attention Encoder."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None, hub_rank=16):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HCAALayer(embed_dim, num_heads, ff_hidden, normalization,
                      hub_rank=hub_rank)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        hub_idx = (td["floor_id"][0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, hub_idx)

        return h, init_h
