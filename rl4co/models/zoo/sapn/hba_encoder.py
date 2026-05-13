"""Hierarchical Bipartite Attention Network (HBANet) Encoder.

Two variants for step 3 (node enrichment):
  V-A: Node ← Region cross-attention (node queries its region token)
  V-B: Node ← Transit cross-attention (node queries elevator nodes)

Each encoder layer:
  1. Node-level full MHA (standard, preserves global spatial semantics)
  2. Region ← Node cross-attention (region tokens learn from their nodes)
  3a. [V-A] Node ← Region cross-attention
  3b. [V-B] Node ← Transit cross-attention
  4. Region-level MHA (region tokens + elevator tokens interact)

Region tokens: K learnable embeddings (one per floor), no hand-crafted features.
Elevator nodes participate in both node-level (step 1) and region-level (step 4).
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class HBALayer(nn.Module):
    """One layer of Hierarchical Bipartite Attention.

    Args:
        variant: "A" (Node←Region) or "B" (Node←Transit)
    """

    def __init__(self, embed_dim, region_dim, num_heads=8,
                 region_heads=4, ff_hidden=512,
                 normalization="instance", variant="A"):
        super().__init__()
        self.variant = variant
        self.embed_dim = embed_dim
        self.region_dim = region_dim

        # Step 1: Node-level full MHA (standard)
        self.node_attn = MultiHeadAttention(embed_dim, num_heads)
        self.node_norm = Normalization(embed_dim, normalization)

        # Step 2: Region ← Node cross-attention
        # Region token (Q) attends to its floor's nodes (K, V)
        self.r2n_q = nn.Linear(region_dim, region_dim)
        self.r2n_k = nn.Linear(embed_dim, region_dim)
        self.r2n_v = nn.Linear(embed_dim, region_dim)
        self.r2n_heads = region_heads
        self.r2n_head_dim = region_dim // region_heads
        self.r2n_norm = Normalization(region_dim, normalization)

        # Step 3: Node enrichment (variant-dependent)
        if variant == "A":
            # Node ← Region: node queries its region token
            self.n2r_q = nn.Linear(embed_dim, region_dim)
            self.n2r_k = nn.Linear(region_dim, region_dim)
            self.n2r_v = nn.Linear(region_dim, region_dim)
            self.n2r_proj = nn.Linear(region_dim, embed_dim)
        else:
            # Node ← Transit: node queries elevator nodes
            self.n2t_q = nn.Linear(embed_dim, embed_dim)
            self.n2t_k = nn.Linear(embed_dim, embed_dim)
            self.n2t_v = nn.Linear(embed_dim, embed_dim)
        self.enrich_norm = Normalization(embed_dim, normalization)

        # Step 4: Region-level MHA (region tokens + elevator projections)
        self.elev_to_region = nn.Linear(embed_dim, region_dim)
        self.region_attn = nn.MultiheadAttention(
            region_dim, region_heads, batch_first=True
        )
        self.region_norm = Normalization(region_dim, normalization)

        # FFN for nodes
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h_node: Tensor, h_region: Tensor,
                floor_id: Tensor, transit_mask: Tensor,
                max_floor: int, num_transit: int) -> tuple:
        """
        Args:
            h_node: [B, N, D] node embeddings
            h_region: [B, K, Dr] region token embeddings (K = max_floor+1)
            floor_id: [B, N] long
            transit_mask: [B, N] bool
            max_floor: int
            num_transit: int (L)
        Returns:
            h_node: [B, N, D]
            h_region: [B, K, Dr]
        """
        B, N, D = h_node.shape
        K = h_region.shape[1]
        Dr = self.region_dim
        L = num_transit

        # === Step 1: Node-level full MHA ===
        h_node = self.node_norm(h_node + self.node_attn(h_node))

        # === Step 2: Region ← Node cross-attention ===
        # For each region k, gather nodes belonging to floor k
        q_r = self.r2n_q(h_region)  # [B, K, Dr]
        k_n = self.r2n_k(h_node)    # [B, N, Dr]
        v_n = self.r2n_v(h_node)    # [B, N, Dr]

        # Build per-region attention with masking
        # Reshape for multi-head: [B, heads, K, head_dim] etc.
        Rh = self.r2n_heads
        Rd = self.r2n_head_dim
        scale = Rd ** -0.5

        q_r = q_r.reshape(B, K, Rh, Rd).transpose(1, 2)   # [B, Rh, K, Rd]
        k_n = k_n.reshape(B, N, Rh, Rd).transpose(1, 2)   # [B, Rh, N, Rd]
        v_n = v_n.reshape(B, N, Rh, Rd).transpose(1, 2)   # [B, Rh, N, Rd]

        # Attention scores [B, Rh, K, N]
        r2n_scores = torch.matmul(q_r, k_n.transpose(-2, -1)) * scale

        # Mask: region k only attends to nodes on floor k (exclude transit)
        # floor_assign[b, n] = floor_id[b, n], but transit nodes → -1
        floor_assign = floor_id.clone()
        floor_assign[transit_mask] = -1
        # mask[b, k, n] = True if node n belongs to floor k
        floor_range = torch.arange(K, device=h_node.device).view(1, K, 1)
        r2n_mask = (floor_assign.unsqueeze(1) == floor_range)  # [B, K, N]
        r2n_mask = r2n_mask.unsqueeze(1)  # [B, 1, K, N] broadcast over heads

        r2n_scores = r2n_scores.masked_fill(~r2n_mask, float('-inf'))
        r2n_attn = torch.softmax(r2n_scores, dim=-1)
        r2n_attn = r2n_attn.nan_to_num(0.0)  # handle all-masked rows

        r2n_out = torch.matmul(r2n_attn, v_n)  # [B, Rh, K, Rd]
        r2n_out = r2n_out.transpose(1, 2).reshape(B, K, Dr)

        h_region = self.r2n_norm(h_region + r2n_out)

        # === Step 3: Node enrichment ===
        if self.variant == "A":
            # Node ← Region: each node queries its own region token
            q_n = self.n2r_q(h_node)  # [B, N, Dr]
            k_r = self.n2r_k(h_region)  # [B, K, Dr]
            v_r = self.n2r_v(h_region)  # [B, K, Dr]

            # Simple: gather each node's region token directly
            node_floor = floor_id.clamp(0, K - 1)
            node_region_v = v_r.gather(
                1, node_floor.unsqueeze(-1).expand(B, N, Dr)
            )  # [B, N, Dr]
            enrich = self.n2r_proj(node_region_v)  # [B, N, D]
        else:
            # Node ← Transit: each node queries all elevator nodes
            q_n = self.n2t_q(h_node)  # [B, N, D]
            transit_h = h_node[transit_mask].reshape(B, L, D)
            k_t = self.n2t_k(transit_h)  # [B, L, D]
            v_t = self.n2t_v(transit_h)  # [B, L, D]

            # Standard cross-attention: [B, N, D] × [B, L, D]^T
            t_scale = (D // 8) ** -0.5
            t_scores = torch.matmul(q_n, k_t.transpose(-2, -1)) * t_scale
            t_attn = torch.softmax(t_scores, dim=-1)
            enrich = torch.matmul(t_attn, v_t)  # [B, N, D]

        h_node = self.enrich_norm(h_node + enrich)

        # === Step 4: Region-level MHA ===
        # Concatenate region tokens + elevator projections
        elev_h = h_node[transit_mask].reshape(B, L, D)
        elev_proj = self.elev_to_region(elev_h)  # [B, L, Dr]
        region_seq = torch.cat([h_region, elev_proj], dim=1)  # [B, K+L, Dr]

        region_out, _ = self.region_attn(region_seq, region_seq, region_seq)
        # Only keep region token updates (first K)
        h_region = self.region_norm(h_region + region_out[:, :K])

        # === FFN for nodes ===
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_region


class HBAEncoder(nn.Module):
    """Hierarchical Bipartite Attention Encoder.

    Args:
        variant: "A" or "B"
        region_dim: dimension of region token embeddings
    """

    def __init__(self, embed_dim=128, region_dim=64, num_heads=8,
                 region_heads=4, num_layers=6, normalization="instance",
                 ff_hidden=512, init_embedding=None, variant="A",
                 num_regions=6):
        super().__init__()
        self.embed_dim = embed_dim
        self.region_dim = region_dim
        self.init_embedding = init_embedding
        self.num_regions = num_regions

        # Learnable region tokens (no hand-crafted features)
        self.region_tokens = nn.Parameter(
            torch.randn(num_regions, region_dim) * 0.02
        )

        self.layers = nn.ModuleList([
            HBALayer(embed_dim, region_dim, num_heads, region_heads,
                     ff_hidden, normalization, variant)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        floor_id = td["floor_id"]
        transit_mask = (floor_id == 0)
        max_floor = floor_id.max().item()
        num_transit = transit_mask[0].sum().item()

        B = init_h.shape[0]
        K = max_floor + 1

        # Expand region tokens to batch
        # Use first K tokens (pad if num_regions < K)
        rt = self.region_tokens[:K].unsqueeze(0).expand(B, -1, -1)  # [B, K, Dr]

        h_node = init_h
        h_region = rt

        for layer in self.layers:
            h_node, h_region = layer(
                h_node, h_region, floor_id, transit_mask,
                max_floor, num_transit
            )

        return h_node, init_h
