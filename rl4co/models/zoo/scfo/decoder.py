"""PDSdec: Planning-then-Execution Dual-Stage Decoder for DRL-SCFO.

Aligns with paper formulas (17), (18), (19):
  - (17) Planning query context: h_t^{p,c} = W_Q^p · Concat(h_G, h_{t-1}^r, h_{t-1}^p)
  - (18) Execution query context: h_t^{r,c} = W_Q^r · Concat(h_F, h_t^p, h_{t-1}^r)
  - (19) Keys/values: stage-specific projection plus shared projection on node embeddings H.

At each decoding step:
  1. PotentialTargetDecoder: planning node v_p (Gumbel-Softmax / argmax / sample).
  2. RealTargetDecoder: execution node conditioned on hard-gathered h_t^p with ST Gumbel.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Tuple

import torch
import torch.nn as nn

from einops import rearrange
from tensordict import TensorDict
from torch import Tensor

from rl4co.envs import RL4COEnvBase
from rl4co.models.common.constructive.autoregressive.decoder import AutoregressiveDecoder
from rl4co.models.nn.attention import PointerAttention
from rl4co.models.nn.env_embeddings import env_dynamic_embedding
from rl4co.models.nn.env_embeddings.dynamic import StaticEmbedding
from rl4co.utils.ops import batchify, unbatchify
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


# ---------------------------------------------------------------------------
# Helpers: gather & floor embedding (paper h_F)
# ---------------------------------------------------------------------------


def _gather_nodes(node_emb: Tensor, idx: Tensor) -> Tensor:
    """Gather node embeddings; idx is [B, 1] long."""
    if idx.ndim == 1:
        idx = idx.unsqueeze(-1)
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, node_emb.size(-1))
    return torch.gather(node_emb, 1, idx_exp).squeeze(1)


def _floor_mean_embedding(node_emb: Tensor, td: TensorDict) -> Tensor:
    """h_F: mean of embeddings of nodes on the same floor as current_node."""
    floor_id = td["floor_id_total"]  # [B, N]
    cur = td["current_node"]  # [B, 1]
    cur_floor = floor_id.gather(1, cur)  # [B, 1]
    same = floor_id == cur_floor.expand_as(floor_id)  # [B, N]
    mask = same.unsqueeze(-1).to(node_emb.dtype)  # [B, N, 1]
    denom = mask.sum(dim=1).clamp(min=1.0)  # [B, 1]
    return (node_emb * mask).sum(dim=1) / denom  # [B, D]


# ---------------------------------------------------------------------------
# Context modules — formulas (17) and (18)
# ---------------------------------------------------------------------------


class PlanningContext(nn.Module):
    """Formula (17): h_t^{p,c} = W_Q^p · Concat(h_G, h_{t-1}^r, h_{t-1}^p)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.project = nn.Linear(3 * embed_dim, embed_dim, bias=False)

    def forward(self, node_emb: Tensor, td: TensorDict) -> Tensor:
        h_G = node_emb.mean(dim=1)
        h_prev_r = _gather_nodes(node_emb, td["prev_real_node"])
        h_prev_p = _gather_nodes(node_emb, td["prev_potential_node"])
        return self.project(torch.cat([h_G, h_prev_r, h_prev_p], dim=-1))


class ExecutionContext(nn.Module):
    """Formula (18): h_t^{r,c} = W_Q^r · Concat(h_F, h_t^p, h_{t-1}^r)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.project = nn.Linear(3 * embed_dim, embed_dim, bias=False)

    def forward(
        self, node_emb: Tensor, td: TensorDict, potential_emb: Tensor
    ) -> Tensor:
        h_F = _floor_mean_embedding(node_emb, td)
        if potential_emb.ndim == 3:
            potential_emb = potential_emb.squeeze(1)
        h_prev_r = _gather_nodes(node_emb, td["prev_real_node"])
        return self.project(torch.cat([h_F, potential_emb, h_prev_r], dim=-1))


# ---------------------------------------------------------------------------
# Cache — formula (19): shared + stage-specific K/V/logit
# ---------------------------------------------------------------------------


@dataclass
class DualPrecomputedCache:
    """Projections from encoder node embeddings H (formula 19)."""

    node_embeddings: Tensor
    shared_glimpse_key: Tensor
    shared_glimpse_val: Tensor
    potential_glimpse_key: Tensor
    potential_glimpse_val: Tensor
    potential_logit_key: Tensor
    real_glimpse_key: Tensor
    real_glimpse_val: Tensor
    real_logit_key: Tensor

    @property
    def all_fields(self):
        return tuple(getattr(self, f.name) for f in fields(self))

    def batchify(self, num_starts: int) -> "DualPrecomputedCache":
        new = []
        for v in self.all_fields:
            if isinstance(v, (Tensor, TensorDict)):
                new.append(batchify(v, num_starts))
            else:
                new.append(v)
        return DualPrecomputedCache(*new)


# ---------------------------------------------------------------------------
# Decoder A: Potential Target (Planning Head)
# ---------------------------------------------------------------------------


class PotentialTargetDecoder(nn.Module):
    """Planning pointer head; Q from PlanningContext, K/V from (19)."""

    def __init__(
        self,
        planning_context: PlanningContext,
        embed_dim: int = 128,
        num_heads: int = 8,
        env_name: str = "mfpdp",
        mask_inner: bool = True,
        sdpa_fn=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.planning_context = planning_context
        self.dynamic_embedding = env_dynamic_embedding(env_name, {"embed_dim": embed_dim})
        self.is_dynamic = not isinstance(self.dynamic_embedding, StaticEmbedding)
        self.pointer = PointerAttention(
            embed_dim, num_heads, mask_inner=mask_inner, sdpa_fn=sdpa_fn
        )

    def forward(
        self,
        td: TensorDict,
        cache: DualPrecomputedCache,
        num_starts: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        has_dyn_multi = self.is_dynamic and num_starts > 1
        if has_dyn_multi:
            cache = cache.batchify(num_starts)
        elif num_starts > 1:
            td = unbatchify(td, num_starts)

        node_emb = cache.node_embeddings
        q_ctx = self.planning_context(node_emb, td)
        q = q_ctx.unsqueeze(1)  # [B, 1, D]

        k_s = cache.potential_glimpse_key + cache.shared_glimpse_key
        v_s = cache.potential_glimpse_val + cache.shared_glimpse_val
        lk_s = cache.potential_logit_key
        k_d, v_d, lk_d = self.dynamic_embedding(td)
        k = k_s + k_d
        v = v_s + v_d
        lk = lk_s + lk_d

        mask = td.get("potential_mask", td["action_mask"])
        logits = self.pointer(q, k, v, lk, mask)

        if num_starts > 1 and not has_dyn_multi:
            logits = rearrange(logits, "b s l -> (s b) l", s=num_starts)
            mask = rearrange(mask, "b s l -> (s b) l", s=num_starts)

        return logits, mask


# ---------------------------------------------------------------------------
# Decoder B: Real Target (Execution Head)
# ---------------------------------------------------------------------------


class RealTargetDecoder(nn.Module):
    """Execution pointer head; Q from ExecutionContext (18), K/V from (19)."""

    def __init__(
        self,
        execution_context: ExecutionContext,
        embed_dim: int = 128,
        num_heads: int = 8,
        env_name: str = "mfpdp",
        mask_inner: bool = True,
        sdpa_fn=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.execution_context = execution_context
        self.dynamic_embedding = env_dynamic_embedding(env_name, {"embed_dim": embed_dim})
        self.is_dynamic = not isinstance(self.dynamic_embedding, StaticEmbedding)
        self.pointer = PointerAttention(
            embed_dim, num_heads, mask_inner=mask_inner, sdpa_fn=sdpa_fn
        )

    def forward(
        self,
        td: TensorDict,
        cache: DualPrecomputedCache,
        potential_embedding: Tensor,
        num_starts: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        has_dyn_multi = self.is_dynamic and num_starts > 1
        if has_dyn_multi:
            cache = cache.batchify(num_starts)
        elif num_starts > 1:
            td = unbatchify(td, num_starts)

        node_emb = cache.node_embeddings
        q_ctx = self.execution_context(node_emb, td, potential_embedding)
        q = q_ctx.unsqueeze(1)

        k_s = cache.real_glimpse_key + cache.shared_glimpse_key
        v_s = cache.real_glimpse_val + cache.shared_glimpse_val
        lk_s = cache.real_logit_key
        k_d, v_d, lk_d = self.dynamic_embedding(td)
        k = k_s + k_d
        v = v_s + v_d
        lk = lk_s + lk_d

        mask = td["action_mask"]
        logits = self.pointer(q, k, v, lk, mask)

        if num_starts > 1 and not has_dyn_multi:
            logits = rearrange(logits, "b s l -> (s b) l", s=num_starts)
            mask = rearrange(mask, "b s l -> (s b) l", s=num_starts)

        return logits, mask


# ---------------------------------------------------------------------------
# DualDecoder (PDSdec)
# ---------------------------------------------------------------------------


class DualDecoder(AutoregressiveDecoder):
    """Planning-then-execution dual-stage decoder with paper-aligned context and KV."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        env_name: str = "mfpdp",
        mask_inner: bool = True,
        linear_bias: bool = False,
        sdpa_fn=None,
        potential_select_type: str = "gumbel_softmax",
        eval_select_type: str = "argmax",
        temperature: float = 1.0,
        hard: bool = True,
        **kwargs,
    ):
        super().__init__()
        if isinstance(env_name, RL4COEnvBase):
            env_name = env_name.name
        self.env_name = env_name
        self.embed_dim = embed_dim
        self.potential_select_type = potential_select_type
        self.eval_select_type = eval_select_type
        self.temperature = temperature
        self.hard = hard

        self.planning_context = PlanningContext(embed_dim)
        self.execution_context = ExecutionContext(embed_dim)

        self.potential_decoder = PotentialTargetDecoder(
            planning_context=self.planning_context,
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            mask_inner=mask_inner,
            sdpa_fn=sdpa_fn,
        )
        self.real_decoder = RealTargetDecoder(
            execution_context=self.execution_context,
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            mask_inner=mask_inner,
            sdpa_fn=sdpa_fn,
        )

        # Formula (19): shared K,V + stage-specific K,V,logit
        self.shared_kv_proj = nn.Linear(embed_dim, 2 * embed_dim, bias=linear_bias)
        self.plan_kv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=linear_bias)
        self.real_kv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=linear_bias)

    @staticmethod
    def _gumbel_softmax(
        logits: Tensor,
        mask: Tensor,
        temperature: float = 1.0,
        hard: bool = True,
        eps: float = 1e-10,
    ) -> Tuple[Tensor, Tensor]:
        large_neg = torch.finfo(logits.dtype).min / 2
        masked_logits = torch.where(mask, logits, large_neg)

        u = torch.empty_like(masked_logits).uniform_(eps, 1.0 - eps)
        gumbels = -torch.log(-torch.log(u + eps) + eps)
        gumbels = (masked_logits + gumbels) / max(temperature, eps)
        y_soft = torch.softmax(gumbels, dim=-1)

        indices = y_soft.argmax(dim=-1, keepdim=True)
        if hard:
            y_hard = torch.zeros_like(y_soft).scatter_(-1, indices, 1.0)
            y_soft = y_hard - y_soft.detach() + y_soft

        return y_soft, indices

    def _select_potential(
        self, logits: Tensor, mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        select_type = self.eval_select_type if not self.training else self.potential_select_type

        if select_type == "argmax":
            large_neg = torch.finfo(logits.dtype).min / 2
            masked = torch.where(mask, logits, large_neg)
            indices = masked.argmax(dim=-1, keepdim=True)
            probs = torch.zeros_like(logits).scatter_(-1, indices, 1.0)

        elif select_type == "sample":
            large_neg = torch.finfo(logits.dtype).min / 2
            masked = torch.where(mask, logits, large_neg)
            probs = torch.softmax(masked, dim=-1)
            indices = torch.multinomial(probs, 1)

        elif select_type == "gumbel_softmax":
            probs, indices = self._gumbel_softmax(
                logits, mask, temperature=self.temperature, hard=self.hard
            )
        else:
            raise ValueError(f"Unknown potential_select_type: {select_type}")

        return indices, probs

    def _precompute_cache(
        self, embeddings: Tensor, num_starts: int = 0
    ) -> DualPrecomputedCache:
        sk, sv = self.shared_kv_proj(embeddings).chunk(2, dim=-1)
        pk, pv, plk = self.plan_kv_proj(embeddings).chunk(3, dim=-1)
        rk, rv, rlk = self.real_kv_proj(embeddings).chunk(3, dim=-1)

        return DualPrecomputedCache(
            node_embeddings=embeddings,
            shared_glimpse_key=sk,
            shared_glimpse_val=sv,
            potential_glimpse_key=pk,
            potential_glimpse_val=pv,
            potential_logit_key=plk,
            real_glimpse_key=rk,
            real_glimpse_val=rv,
            real_logit_key=rlk,
        )

    def pre_decoder_hook(self, td, env, embeddings, num_starts: int = 0):
        if hasattr(env, "get_potential_target_mask"):
            potential_mask = env.get_potential_target_mask(td)
            td = td.set("potential_mask", potential_mask)
        else:
            td = td.set("potential_mask", td["action_mask"])

        if "prev_real_node" not in td.keys():
            b = td["current_node"].shape[0]
            dev = td["current_node"].device
            td = td.set(
                "prev_real_node", torch.zeros(b, 1, dtype=torch.long, device=dev)
            )
        if "prev_potential_node" not in td.keys():
            b = td["current_node"].shape[0]
            dev = td["current_node"].device
            td = td.set(
                "prev_potential_node", torch.zeros(b, 1, dtype=torch.long, device=dev)
            )

        cache = self._precompute_cache(embeddings, num_starts=num_starts)
        return td, env, cache

    def forward(
        self,
        td: TensorDict,
        cached: DualPrecomputedCache,
        num_starts: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        pot_logits, pot_mask = self.potential_decoder(td, cached, num_starts)
        pot_indices, pot_probs = self._select_potential(pot_logits, pot_mask)

        td = td.set("potential_target", pot_indices)
        td = td.set("potential_probs", pot_probs)

        node_emb = cached.node_embeddings
        if num_starts > 1 and not (
            self.potential_decoder.is_dynamic and num_starts > 1
        ):
            node_emb = batchify(node_emb, num_starts)

        idx_expand = pot_indices.unsqueeze(-1).expand(-1, -1, node_emb.size(-1))
        potential_embedding = torch.gather(node_emb, 1, idx_expand).squeeze(1)

        if self.training and self.potential_select_type == "gumbel_softmax":
            soft_emb = torch.bmm(pot_probs.unsqueeze(1), node_emb).squeeze(1)
            potential_embedding = potential_embedding + (
                soft_emb - soft_emb.detach()
            )

        real_logits, real_mask = self.real_decoder(
            td, cached, potential_embedding, num_starts
        )
        return real_logits, real_mask
