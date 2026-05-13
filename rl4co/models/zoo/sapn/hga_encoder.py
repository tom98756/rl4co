"""Hub-Guided Attention (HGA).

Core idea: hub route doesn't update node embeddings directly.
Instead, it generates an N×N attention guidance matrix that modulates
the standard MHA's attention scores.

Three-step hub route produces N×L affinity matrices, which are
multiplied to form an N×N "connectivity" matrix — a low-rank
approximation of how well-connected any two nodes are via hubs.

  Step 1: Gather — hubs collect floor info → h_hub
  Step 2: Exchange — hubs communicate → h_hub'
  Step 3: Guide — compute N×L affinities, outer-product → N×N guidance

  attn_score(i,j) = q_i · k_j / √d  +  λ * guidance(i,j)

  guidance(i,j) = Σ_k  α_ik * α_jk    (low-rank: N×L × L×N)

Physical meaning:
  - If nodes i,j both have high affinity to the same hub → high guidance
    (they're "connected" through that hub, likely same floor or nearby)
  - If they're affiliated with different hubs → low guidance
    (they need cross-hub routing, likely different floors)

No precomputed distance matrix. Guidance is learned end-to-end.
Computation: O(N·L) for affinities + O(N²·L) for outer product,
but L is tiny (3~4), so effectively O(N²) same as standard MHA.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HubGather(nn.Module):
    """Hubs collect information from their floor nodes via mean pooling."""

    def __init__(self, embed_dim):
        super().__init__()
        # No extra params — just hard floor assignment + mean pool + residual

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor):
        B, N, D = h.shape
        L = hub_idx.shape[0]

        unique_floors = floor_id[0].unique()
        non_hub_floors = unique_floors[unique_floors > 0].sort().values

        floor_info = torch.zeros(B, L, D, device=h.device, dtype=h.dtype)
        for i, floor_val in enumerate(non_hub_floors):
            hub_i = i % L
            mask = (floor_id == floor_val)
            count = mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            masked_h = h * mask.unsqueeze(-1).float()
            floor_mean = masked_h.sum(dim=1) / count.squeeze(-1).unsqueeze(-1)
            floor_info[:, hub_i] = floor_info[:, hub_i] + floor_mean

        h_hub = h[:, hub_idx, :] + floor_info
        return h_hub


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

    def forward(self, h_hub: Tensor) -> Tensor:
        B, L, D = h_hub.shape
        H, d = self.num_heads, self.head_dim

        x = self.down(h_hub)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return h_hub + self.up(out)


class HubGuide(nn.Module):
    """Generate N×N attention guidance from node-hub affinities.

    For each MHA head, computes:
      α_i = softmax(q_guide_i · k_hub / √d)   [N, L] per head
      guidance = α @ α^T                        [N, N] per head

    The guidance matrix is scaled by a learnable per-head weight.
    """

    def __init__(self, embed_dim, hub_dim=32, num_mha_heads=8):
        super().__init__()
        self.num_heads = num_mha_heads
        self.head_dim = hub_dim // min(num_mha_heads, hub_dim)
        # Use a small projection for affinity computation
        self.W_node = nn.Linear(embed_dim, num_mha_heads * self.head_dim, bias=False)
        self.W_hub = nn.Linear(embed_dim, num_mha_heads * self.head_dim, bias=False)
        self.scale = self.head_dim ** -0.5

        # Per-head learnable weight for guidance strength
        self.guide_weight = nn.Parameter(torch.zeros(num_mha_heads))

    def forward(self, h: Tensor, h_hub: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D] node embeddings
            h_hub: [B, L, D] hub embeddings (after gather + exchange)
        Returns:
            guidance: [B, H, N, N] attention guidance matrix
        """
        B, N, D = h.shape
        L = h_hub.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_node(h).reshape(B, N, H, d).transpose(1, 2)    # [B, H, N, d]
        k = self.W_hub(h_hub).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]

        # Node-hub affinity: [B, H, N, L]
        affinity = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)

        # Low-rank N×N guidance: [B, H, N, N] = [B, H, N, L] @ [B, H, L, N]
        guidance = affinity @ affinity.transpose(-2, -1)

        # Scale by learnable per-head weight
        w = self.guide_weight.view(1, H, 1, 1)
        guidance = w * guidance

        return guidance


class GuidedMultiHeadAttention(nn.Module):
    """Standard MHA with hub-generated guidance added to attention scores."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, h: Tensor, guidance: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            guidance: [B, H, N, N] from HubGuide
        Returns:
            output: [B, N, D]
        """
        B, N, D = h.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.W_qkv(h).reshape(B, N, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # Standard attention score + hub guidance
        score = q @ k.transpose(-2, -1) * self.scale + guidance

        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class HGALayer(nn.Module):
    """Hub-Guided Attention layer.

    Flow:
      1. Gather: hubs collect floor info
      2. Exchange: hubs communicate
      3. Guide: generate N×N guidance from node-hub affinities
      4. Guided MHA: standard attention + guidance
      5. FFN
    """

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Hub route
        self.gather = HubGather(embed_dim)
        self.exchange = HubExchange(embed_dim, hub_dim, hub_heads)
        self.guide = HubGuide(embed_dim, hub_dim, num_heads)

        # Guided MHA
        self.gmha = GuidedMultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, floor_id: Tensor, hub_idx: Tensor) -> Tensor:
        # Hub route → guidance
        h_hub = self.gather(h, floor_id, hub_idx)
        h_hub = self.exchange(h_hub)
        guidance = self.guide(h, h_hub)

        # Guided MHA
        h = self.attn_norm(h + self.gmha(h, guidance))

        # FFN
        h = self.ffn_norm(h + self.ffn(h))
        return h


class HGAEncoder(nn.Module):
    """Hub-Guided Attention encoder."""

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            HGALayer(embed_dim, num_heads, hub_dim, hub_heads,
                     ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]

        h = init_h
        for layer in self.layers:
            h = layer(h, floor_id, hub_idx)

        return h, init_h
