"""Topology-Aware Hub Routing v2 (TAHR-v2) — Relation-Augmented Keys & Values.

Core innovation: instead of adding relation features as a scalar bias
(TAHR v1, which failed), we integrate them directly into the key and
value representations of the hub route attention.

Standard attention:
  score(i,k) = q_i · k_k / √d

TAHR v1 (bias, failed):
  score(i,k) = q_i · k_k / √d + MLP(rel)

TAHR v2 (key-value augmentation):
  k_aug = [k_k ; W_kr · rel(i,k)]     # relation becomes part of key
  v_aug = [v_k ; W_vr · rel(i,k)]     # relation becomes part of value
  score(i,k) = q_i · k_aug / √d_aug   # query decides how to use relation

Why this is better:
  - Bias is a fixed scalar addition — model can only learn "more" or "less"
  - Key augmentation lets different query dimensions attend to different
    aspects of the relation (direction, distance, same-floor)
  - Value augmentation lets the aggregated message carry positional info
  - The model learns HOW to use structure, not just WHETHER to use it

Relation features:
  rel(i, k) = [Δx, Δy, same_floor]   (3-dim)
  - Δx, Δy: coordinate difference (direction + distance)
  - same_floor: binary (elevator = teleport, no vertical cost)

Architecture per layer:
  h_node → MHA(h_node) → h_node'
  h_route → RelAug-Gather(h_node' → h_route) → Exchange(h_route)
  h_node' → RelAug-Scatter(h_node' ← h_route) → h_node''
  h_node'' → FFN → h_out

Uses dual embedding (h_node + h_route).
No precomputed N×N distance. No floor bonus. Pure learned structure.
"""

import torch
import torch.nn as nn
from torch import Tensor

from rl4co.models.nn.attention import MultiHeadAttention
from rl4co.models.nn.mlp import MLP
from rl4co.models.nn.ops import Normalization


class RelAugGather(nn.Module):
    """Gather with relation-augmented keys and values.

    Hub queries all nodes. Key and value are augmented with projected
    relation features, so the hub can attend based on both semantic
    similarity AND structural relationship.
    """

    def __init__(self, embed_dim, hub_dim=32, num_heads=4, rel_dim=3, rel_proj_dim=4):
        super().__init__()
        self.num_heads = num_heads
        self.rel_proj_dim = rel_proj_dim
        # Effective head dim = original head_dim + rel_proj_dim
        self.head_dim = hub_dim // num_heads
        self.aug_dim = self.head_dim + rel_proj_dim
        self.scale = self.aug_dim ** -0.5

        # Standard Q/K/V projections
        self.W_q = nn.Linear(embed_dim, num_heads * self.aug_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.up = nn.Linear(num_heads * self.aug_dim, embed_dim, bias=False)

        # Relation projections: 3 → rel_proj_dim per head
        self.W_kr = nn.Linear(rel_dim, num_heads * rel_proj_dim, bias=False)
        self.W_vr = nn.Linear(rel_dim, num_heads * rel_proj_dim, bias=False)

    def forward(self, h_node: Tensor, h_route: Tensor,
                rel_hub_to_node: Tensor) -> Tensor:
        """
        Args:
            h_node: [B, N, D]
            h_route: [B, L, D]
            rel_hub_to_node: [B, L, N, 3] relation features from hub to node
        Returns:
            h_route updated: [B, L, D]
        """
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H = self.num_heads
        d = self.head_dim
        r = self.rel_proj_dim
        d_aug = self.aug_dim

        # Query from route embeddings: [B, H, L, d_aug]
        q = self.W_q(h_route).reshape(B, L, H, d_aug).transpose(1, 2)

        # Key/Value from node embeddings: [B, H, N, d]
        k = self.W_k(h_node).reshape(B, N, H, d).transpose(1, 2)
        v = self.W_v(h_node).reshape(B, N, H, d).transpose(1, 2)

        # Relation projections: [B, L, N, 3] → [B, L, N, H*r] → [B, H, L, N, r]
        kr = self.W_kr(rel_hub_to_node).reshape(B, L, N, H, r).permute(0, 3, 1, 2, 4)
        vr = self.W_vr(rel_hub_to_node).reshape(B, L, N, H, r).permute(0, 3, 1, 2, 4)

        # Augment keys: [B, H, N, d] → expand to [B, H, L, N, d], cat with kr
        k_exp = k.unsqueeze(2).expand(-1, -1, L, -1, -1)  # [B, H, L, N, d]
        k_aug = torch.cat([k_exp, kr], dim=-1)              # [B, H, L, N, d_aug]

        # Augment values similarly
        v_exp = v.unsqueeze(2).expand(-1, -1, L, -1, -1)  # [B, H, L, N, d]
        v_aug = torch.cat([v_exp, vr], dim=-1)              # [B, H, L, N, d_aug]

        # Attention: q [B, H, L, d_aug] · k_aug [B, H, L, N, d_aug]
        score = torch.einsum('bhld,bhlnd->bhln', q, k_aug) * self.scale
        A = torch.softmax(score, dim=-1)  # [B, H, L, N]

        # Aggregate: [B, H, L, N] × [B, H, L, N, d_aug] → [B, H, L, d_aug]
        out = torch.einsum('bhln,bhlnd->bhld', A, v_aug)
        out = out.transpose(1, 2).reshape(B, L, -1)  # [B, L, H*d_aug]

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


class RelAugScatter(nn.Module):
    """Scatter with relation-augmented keys and values.

    Nodes query hubs. Key and value from h_route are augmented with
    relation features, so nodes can attend based on both semantic
    content AND structural relationship to each hub.
    """

    def __init__(self, embed_dim, hub_dim=32, num_heads=4, rel_dim=3, rel_proj_dim=4):
        super().__init__()
        self.num_heads = num_heads
        self.rel_proj_dim = rel_proj_dim
        self.head_dim = hub_dim // num_heads
        self.aug_dim = self.head_dim + rel_proj_dim
        self.scale = self.aug_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, num_heads * self.aug_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, hub_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, hub_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.aug_dim, embed_dim, bias=False)

        self.W_kr = nn.Linear(rel_dim, num_heads * rel_proj_dim, bias=False)
        self.W_vr = nn.Linear(rel_dim, num_heads * rel_proj_dim, bias=False)

    def forward(self, h_node: Tensor, h_route: Tensor,
                rel_node_to_hub: Tensor) -> Tensor:
        """
        Args:
            h_node: [B, N, D]
            h_route: [B, L, D]
            rel_node_to_hub: [B, N, L, 3] relation features from node to hub
        Returns:
            scatter output: [B, N, D]
        """
        B, N, D = h_node.shape
        L = h_route.shape[1]
        H = self.num_heads
        d = self.head_dim
        r = self.rel_proj_dim
        d_aug = self.aug_dim

        # Query from node embeddings: [B, H, N, d_aug]
        q = self.W_q(h_node).reshape(B, N, H, d_aug).transpose(1, 2)

        # Key/Value from route embeddings: [B, H, L, d]
        k = self.W_k(h_route).reshape(B, L, H, d).transpose(1, 2)
        v = self.W_v(h_route).reshape(B, L, H, d).transpose(1, 2)

        # Relation projections: [B, N, L, 3] → [B, H, N, L, r]
        kr = self.W_kr(rel_node_to_hub).reshape(B, N, L, H, r).permute(0, 3, 1, 2, 4)
        vr = self.W_vr(rel_node_to_hub).reshape(B, N, L, H, r).permute(0, 3, 1, 2, 4)

        # Augment keys: [B, H, L, d] → [B, H, N, L, d], cat with kr
        k_exp = k.unsqueeze(2).expand(-1, -1, N, -1, -1)  # [B, H, N, L, d]
        k_aug = torch.cat([k_exp, kr], dim=-1)              # [B, H, N, L, d_aug]

        # Augment values
        v_exp = v.unsqueeze(2).expand(-1, -1, N, -1, -1)
        v_aug = torch.cat([v_exp, vr], dim=-1)              # [B, H, N, L, d_aug]

        # Attention
        score = torch.einsum('bhnd,bhnld->bhnl', q, k_aug) * self.scale
        A = torch.softmax(score, dim=-1)  # [B, H, N, L]

        # Aggregate
        out = torch.einsum('bhnl,bhnld->bhnd', A, v_aug)
        out = out.transpose(1, 2).reshape(B, N, -1)  # [B, N, H*d_aug]

        return self.out_proj(out)


def compute_relation_features(td):
    """Compute N×L relation features from coordinates and floor IDs.

    Returns:
        rel_node_to_hub: [B, N, L, 3]
        rel_hub_to_node: [B, L, N, 3]
        hub_idx: [L]
    """
    locs = td["locs"]
    floor_id = td["floor_id"]

    hub_idx = (floor_id[0] == 0).nonzero(as_tuple=True)[0]
    hub_locs = locs[:, hub_idx, :]
    hub_floors = floor_id[:, hub_idx]

    # Δloc: [B, N, L, 2]
    delta = locs.unsqueeze(2) - hub_locs.unsqueeze(1)

    # same_floor: hubs are floor 0, so same_floor = (floor_id == 0)
    same_floor = (floor_id == 0).float().unsqueeze(2).expand(-1, -1, hub_idx.shape[0])

    rel_node_to_hub = torch.cat([delta, same_floor.unsqueeze(-1)], dim=-1)
    rel_hub_to_node = torch.cat([-delta.transpose(1, 2),
                                  same_floor.unsqueeze(-1).transpose(1, 2)], dim=-1)

    return rel_node_to_hub, rel_hub_to_node, hub_idx


class TAHRv2Layer(nn.Module):
    """Standard MHA + RelAug hub route + FFN."""

    def __init__(self, embed_dim, num_heads=8,
                 hub_dim=32, hub_heads=4, rel_proj_dim=4,
                 ff_hidden=512, normalization="instance"):
        super().__init__()
        # Standard MHA
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.attn_norm = Normalization(embed_dim, normalization)

        # RelAug hub route
        self.gather = RelAugGather(embed_dim, hub_dim, hub_heads, rel_proj_dim=rel_proj_dim)
        self.exchange = HubExchangeLight(embed_dim, hub_dim, hub_heads)
        self.scatter = RelAugScatter(embed_dim, hub_dim, hub_heads, rel_proj_dim=rel_proj_dim)
        self.hub_norm = Normalization(embed_dim, normalization)

        # FFN
        self.ffn = MLP(embed_dim, embed_dim, num_neurons=[ff_hidden],
                       hidden_act="ReLU")
        self.ffn_norm = Normalization(embed_dim, normalization)

    def forward(self, h_node, h_route, rel_node_to_hub, rel_hub_to_node):
        # Standard MHA
        h_node = self.attn_norm(h_node + self.mha(h_node))

        # RelAug hub route
        h_route = self.gather(h_node, h_route, rel_hub_to_node)
        h_route = self.exchange(h_route)
        h_scatter = self.scatter(h_node, h_route, rel_node_to_hub)
        h_node = self.hub_norm(h_node + h_scatter)

        # FFN
        h_node = self.ffn_norm(h_node + self.ffn(h_node))
        return h_node, h_route


class TAHRv2Encoder(nn.Module):
    """TAHR v2: dual embedding + relation-augmented key/value hub route."""

    def __init__(self, embed_dim=128, num_heads=8,
                 hub_dim=32, hub_heads=4, rel_proj_dim=4,
                 num_layers=6, normalization="instance", ff_hidden=512,
                 init_embedding=None):
        super().__init__()
        self.init_embedding = init_embedding
        self.layers = nn.ModuleList([
            TAHRv2Layer(embed_dim, num_heads, hub_dim, hub_heads,
                        rel_proj_dim, ff_hidden, normalization)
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
