"""Topology-Aware Hub Routing (TAHR) — Structural Relative Encoding.

Core idea: three-step hub routing where every step is topology-aware,
driven by learned relation features instead of precomputed N×N distances.

Relation feature between node i and hub k:
  rel(i, k) = [Δx, Δy, same_floor]   (3-dim)

  - Δx, Δy: 2D coordinate difference (horizontal distance & direction)
  - same_floor: binary (1 if same floor, 0 otherwise)
  - NOTE: vertical movement cost is zero in MFPDP (elevator = teleport),
    so floor_id difference is meaningless. Only same/different matters.

The relation feature is projected to per-head bias via a small MLP,
then added to attention scores in Gather and Scatter:

  score(i, k) = q_i · k_k / √d  +  MLP(rel(i, k))_h

This is Structural Relative Encoding (SRE) — analogous to RPE in
Transformers, but encoding problem-specific structural relations
(spatial + topological) instead of sequential position.

Architecture per layer:
  h_node → MHA(h_node) → h_node'
  h_route → SRE-Gather(h_node' → h_route) → Exchange(h_route) → h_route'
  h_node' → SRE-Scatter(h_node' ← h_route') → h_node''
  h_node'' → FFN → h_out

No precomputed N×N distance matrix. No floor bonus.
Relation features are O(N×L), computed on the fly from coordinates.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class RelationEncoder(nn.Module):
    """Encodes relation features [Δx, Δy, same_floor] into per-head bias."""

    def __init__(self, num_heads, hidden_dim=16):
        super().__init__()
        # 3 input features → hidden → num_heads output (one bias per head)
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_heads),
        )

    def forward(self, rel_feat: Tensor) -> Tensor:
        """
        Args:
            rel_feat: [B, N, L, 3] — relation features between nodes and hubs
        Returns:
            bias: [B, H, N, L] — per-head attention bias
        """
        bias = self.net(rel_feat)  # [B, N, L, H]
        return bias.permute(0, 3, 1, 2)  # [B, H, N, L]


class SREGather(nn.Module):
    """Gather with Structural Relative Encoding.
    Hub queries nodes on its floor, biased by learned relation features."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

        self.rel_enc = RelationEncoder(num_heads)

    def forward(self, h_node: Tensor, h_route: Tensor,
                rel_feat_hub_to_node: Tensor) -> Tensor:
        """
        Args:
            h_node: [B, N, D]
            h_route: [B, L, D]
            rel_feat_hub_to_node: [B, L, N, 3] — relation from each hub to each node
        Returns:
            h_route updated: [B, L, D]
        """
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]
        k = self.W_k(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]
        v = self.W_v(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]

        # Semantic score: [B, H, L, N]
        score = q @ k.transpose(-2, -1) * self.scale

        # Relation bias: [B, H, L, N]
        rel_bias = self.rel_enc(rel_feat_hub_to_node)  # [B, H, L, N]

        score = score + rel_bias
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)  # [B, L, hub_dim]

        return h_route + self.up(out)


class HubExchangeLight(nn.Module):
    """Lightweight self-attention among route embeddings."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.down = nn.Linear(embed_dim, hub_dim, bias=False)
        self.Wqkv = nn.Linear(hub_dim, 3 * hub_dim)
        self.up = nn.Linear(hub_dim, embed_dim, bias=False)

    def forward(self, h_route: Tensor) -> Tensor:
        B, L, D = h_route.shape
        H, d = self.num_heads, self.head_dim
        x = self.down(h_route)
        qkv = self.Wqkv(x).reshape(B, L, 3, H, d)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        A = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, -1)
        return h_route + self.up(out)


class SREScatter(nn.Module):
    """Scatter with Structural Relative Encoding.
    Nodes query hubs, biased by learned relation features."""

    def __init__(self, embed_dim, hub_dim=32, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hub_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(hub_dim, embed_dim, bias=False)

        self.rel_enc = RelationEncoder(num_heads)

    def forward(self, h_node: Tensor, h_route: Tensor,
                rel_feat_node_to_hub: Tensor) -> Tensor:
        """
        Args:
            h_node: [B, N, D]
            h_route: [B, L, D]
            rel_feat_node_to_hub: [B, N, L, 3] — relation from each node to each hub
        Returns:
            scatter output: [B, N, D]
        """
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H, d = self.num_heads, self.head_dim

        q = self.W_q(h_node).reshape(B, N, H, d).transpose(1, 2)   # [B, H, N, d]
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)  # [B, H, L, d]

        # Semantic score: [B, H, N, L]
        score = q @ k.transpose(-2, -1) * self.scale

        # Relation bias: [B, H, N, L]
        rel_bias = self.rel_enc(rel_feat_node_to_hub)

        score = score + rel_bias
        A = torch.softmax(score, dim=-1)
        out = (A @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)


class TAHRLayer(nn.Module):
    """Standard MHA + SRE-driven hub route + FFN."""

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Standard MHA
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # SRE hub route
        self.gather = SREGather(embed_dim, hub_dim, hub_heads)
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = SREScatter(embed_dim, hub_dim, hub_heads)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h_node: Tensor, h_route: Tensor,
                rel_node_to_hub: Tensor, rel_hub_to_node: Tensor) -> tuple:
        # Step 1: Standard MHA on h_node
        h_node = self.attn_norm(h_node + self.mha(h_node))

        # Step 2: SRE Gather — hubs attend to nodes with relation bias
        h_route = self.gather(h_node, h_route, rel_hub_to_node)

        # Step 3: Exchange — hubs communicate
        h_route = self.exchange(h_route)

        # Step 4: SRE Scatter — nodes attend to hubs with relation bias
        h_scatter = self.scatter(h_node, h_route, rel_node_to_hub)
        h_node = self.hub_norm(h_node + h_scatter)

        # Step 5: FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))

        return h_node, h_route


def compute_relation_features(td):
    """Compute relation features between all nodes and hubs.

    Returns:
        rel_node_to_hub: [B, N, L, 3] — (Δx, Δy, same_floor) from node to hub
        rel_hub_to_node: [B, L, N, 3] — (Δx, Δy, same_floor) from hub to node
    """
    locs = td["locs"]           # [B, N, 2]
    floor_id = td["floor_id"]   # [B, N]

    hub_mask = (floor_id[0] == 0)
    hub_idx = hub_mask.nonzero(as_tuple=True)[0]

    hub_locs = locs[:, hub_idx, :]      # [B, L, 2]
    hub_floors = floor_id[:, hub_idx]    # [B, L] — all zeros (hub floor)

    # Coordinate differences: node_i - hub_k
    # [B, N, 1, 2] - [B, 1, L, 2] → [B, N, L, 2]
    delta = locs.unsqueeze(2) - hub_locs.unsqueeze(1)

    # Same floor: node_i and hub_k on same floor
    # Hubs are on floor 0, so same_floor = (floor_id == 0)
    same_floor = (floor_id == 0).float()  # [B, N]
    same_floor = same_floor.unsqueeze(2).expand(-1, -1, hub_idx.shape[0])  # [B, N, L]

    # Combine: [B, N, L, 3]
    rel_node_to_hub = torch.cat([delta, same_floor.unsqueeze(-1)], dim=-1)

    # Hub to node: just transpose the spatial dims and flip delta sign
    rel_hub_to_node = torch.cat([-delta.transpose(1, 2),
                                  same_floor.unsqueeze(-1).transpose(1, 2)], dim=-1)

    return rel_node_to_hub, rel_hub_to_node, hub_idx


class TAHREncoder(nn.Module):
    """Topology-Aware Hub Routing encoder with Structural Relative Encoding."""

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            TAHRLayer(embed_dim, num_heads, hub_dim, hub_heads,
                      ff_hidden, normalization)
            for _ in range(num_layers)
        ])

    def forward(self, td, mask=None):
        init_h = self.init_embedding(td)
        rel_node_to_hub, rel_hub_to_node, hub_idx = compute_relation_features(td)

        h_node = init_h
        h_route = init_h[:, hub_idx, :].clone()

        for layer in self.layers:
            h_node, h_route = layer(h_node, h_route,
                                     rel_node_to_hub, rel_hub_to_node)

        return h_node, init_h
