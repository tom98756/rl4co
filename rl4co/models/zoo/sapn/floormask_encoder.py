"""Floor-Masked Attention Encoder.

Applies a topological attention mask to standard AM encoder:
  - Same-floor nodes: can attend to each other (direct spatial)
  - Hub nodes: can attend to / be attended by all nodes (cross-floor bridge)
  - Cross-floor non-hub pairs: CANNOT attend to each other

This encodes the physical constraint: cross-floor travel must go through hubs.

mask[i,j] = True if:
  (1) floor(i) == floor(j), OR
  (2) is_hub(i) OR is_hub(j)

Zero extra parameters. Drop-in replacement for AM encoder.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class FloorMaskedLayer(nn.Module):
    """Standard MHA + FFN with floor-aware attention mask."""

    def __init__(self, embed_dim, num_heads=8, ff_hidden=512,
                 normalization="instance"):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h: Tensor, floor_mask: Tensor) -> Tensor:
        """
        Args:
            h: [B, N, D]
            floor_mask: [N, N] bool, True = can attend
        """
        # Convert bool mask to float mask for SDPA: 0 = attend, -inf = block
        # Shape [1, N, N] so MHA unsqueezes to [1, 1, N, N] and broadcasts
        attn_mask = torch.where(floor_mask, 0.0, float('-inf')).unsqueeze(0)  # [1, N, N]
        h = self.attn_norm(h + self.mha(h, attn_mask=attn_mask))
        h = self.ffn_norm(h + self.ffn(h))
        return h


class FloorMaskedEncoder(nn.Module):
    """AM encoder with floor-aware attention mask. Zero extra params."""

    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            FloorMaskedLayer(embed_dim, num_heads, ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def _build_floor_mask(self, floor_id: Tensor) -> Tensor:
        """Build attention mask from floor assignments.

        Args:
            floor_id: [B, N] floor assignment (0 = hub floor)
        Returns:
            mask: [N, N] bool, True = can attend
        """
        fid = floor_id[0]  # same across batch
        N = fid.shape[0]
        is_hub = (fid == 0)  # [N]

        # Same floor: can attend
        same_floor = (fid.unsqueeze(0) == fid.unsqueeze(1))  # [N, N]

        # Hub involved: can attend
        hub_row = is_hub.unsqueeze(1).expand(N, N)  # i is hub
        hub_col = is_hub.unsqueeze(0).expand(N, N)  # j is hub

        mask = same_floor | hub_row | hub_col  # [N, N]
        return mask

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_mask = self._build_floor_mask(td["floor_id"])

        h = init_h
        for layer in self.layers:
            h = layer(h, floor_mask)

        return h, init_h
