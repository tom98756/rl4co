"""Structure-Aware Partition Network (SAPN) — Decoder.

Partition-Aware Dual Attention Decoding:
  - Local context: current node embedding within its partition
  - Global context: cross-partition information (via transit nodes)
  - Learnable gate fuses the two contexts
"""

import torch
import torch.nn as nn
from torch import Tensor
from tensordict import TensorDict

from rl4co.models.zoo.am.decoder import AttentionModelDecoder, PrecomputedCache
from rl4co.models.nn.env_embeddings.context import env_context_embedding
from rl4co.models.nn.env_embeddings.dynamic import env_dynamic_embedding
from rl4co.utils.ops import gather_by_index


class PartitionAwareDualDecoder(AttentionModelDecoder):
    """Extends AttentionModelDecoder with partition-aware dual context.

    At each decoding step:
      1. Compute local context: embedding of current node + mean of
         same-partition unvisited nodes
      2. Compute global context: mean of transit node embeddings
      3. Gate-fuse local and global → query for pointer attention
    """

    def __init__(self, embed_dim=128, num_heads=8, env_name="mfpdp", **kwargs):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            **kwargs,
        )
        self.local_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.global_proj = nn.Linear(embed_dim, embed_dim)
        self.context_gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )

    def _compute_q(self, cached: PrecomputedCache, td: TensorDict):
        """Override query computation with dual local/global context.
        Handles both normal [B,...] and unbatchified [B,S,...] td shapes.
        """
        node_embeds = cached.node_embeddings  # [B, N, D]

        # Detect unbatchified td (from multistart without dynamic embedding)
        cur_node = td["current_node"]
        is_unbatched = cur_node.dim() == 3  # [B, S, 1]

        if is_unbatched:
            B, S = cur_node.shape[0], cur_node.shape[1]
            # Flatten to [B*S, ...] for uniform processing
            cur_node = cur_node.reshape(B * S, -1)
            floor_id = td["floor_id"].reshape(B * S, -1)
            visited = td["visited"].reshape(B * S, -1)
            # Expand node_embeds to match [B*S, N, D]
            ne = node_embeds.unsqueeze(1).expand(-1, S, -1, -1).reshape(B * S, -1, node_embeds.shape[-1])
        else:
            if cur_node.dim() == 1:
                cur_node = cur_node.unsqueeze(-1)
            floor_id = td["floor_id"]
            visited = td["visited"]
            ne = node_embeds

        D = ne.shape[-1]

        cur_embed = gather_by_index(ne, cur_node)
        if cur_embed.dim() == 2:
            cur_embed = cur_embed.unsqueeze(1)

        cur_floor = floor_id.gather(1, cur_node)

        # Local context: mean of same-partition unvisited nodes
        same_part = (floor_id == cur_floor) & ~visited
        same_part_f = same_part.float().unsqueeze(-1)
        local_sum = (ne * same_part_f).sum(dim=1, keepdim=True)
        local_cnt = same_part_f.sum(dim=1, keepdim=True).clamp(min=1)
        local_ctx = local_sum / local_cnt

        local_feat = self.local_proj(
            torch.cat([cur_embed, local_ctx], dim=-1)
        )

        # Global context: mean of transit node embeddings
        transit = (floor_id == 0)
        transit_f = transit.float().unsqueeze(-1)
        global_sum = (ne * transit_f).sum(dim=1, keepdim=True)
        global_cnt = transit_f.sum(dim=1, keepdim=True).clamp(min=1)
        global_ctx = self.global_proj(global_sum / global_cnt)

        # Gate fusion
        gate = self.context_gate(
            torch.cat([local_feat, global_ctx], dim=-1)
        )
        fused = gate * global_ctx + (1 - gate) * local_feat

        # Add graph context if available
        graph_ctx = cached.graph_context
        if graph_ctx is not None and isinstance(graph_ctx, Tensor):
            if is_unbatched:
                gc = graph_ctx.unsqueeze(1).expand(-1, S, -1).reshape(B * S, -1)
                gc = gc.unsqueeze(1)
            else:
                gc = graph_ctx.unsqueeze(1) if graph_ctx.dim() == 2 else graph_ctx
            fused = fused + gc

        if is_unbatched:
            fused = fused.reshape(B, S, -1)

        return fused
