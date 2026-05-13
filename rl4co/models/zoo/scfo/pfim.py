"""Pairwise Floor-aware Interaction Module (PFIM).

Computes effective travel distances under multi-floor routing rules and maps
structural pair features to encoder attention biases and decoder logit biases.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PairwiseBiasNet(nn.Module):
    """MLP: pair feature vectors -> per-head or scalar bias."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _compute_same_task_mask(n_nodes: int, lift_num: int, device: torch.device) -> torch.Tensor:
    """Binary N x N mask: paired pickup-delivery nodes for the same request."""
    mask = torch.zeros(n_nodes, n_nodes, device=device, dtype=torch.bool)
    pd_start = 1 + lift_num
    num_pd = n_nodes - pd_start
    num_pickup = num_pd // 2
    for k in range(num_pickup):
        p_idx = pd_start + k
        d_idx = pd_start + num_pickup + k
        mask[p_idx, d_idx] = True
        mask[d_idx, p_idx] = True
    return mask


class PFIM(nn.Module):
    """Base PFIM with 7-dim structural pair features (geometry + task hints)."""

    def __init__(self, num_heads: int, hidden_dim: int = 32):
        super().__init__()
        self.encoder_bias_net = PairwiseBiasNet(
            in_dim=7, hidden_dim=hidden_dim, out_dim=num_heads
        )
        self.decoder_bias_net = PairwiseBiasNet(
            in_dim=7, hidden_dim=hidden_dim, out_dim=1
        )
        self._cache: dict[str, torch.Tensor] = {}

    @staticmethod
    def compute_effective_distance(
        locs: torch.Tensor,
        floor_id_total: torch.Tensor,
        lift_idxs: torch.Tensor,
    ) -> torch.Tensor:
        """Shortest leg distance respecting MF-PDP movement (via lifts when floors differ).

        Args:
            locs: [B, N, 2]
            floor_id_total: [B, N]
            lift_idxs: [B, L] indices of elevator nodes

        Returns:
            d_eff: [B, N, N]
        """
        bsz, n_nodes, _ = locs.shape
        device = locs.device
        euclid = torch.cdist(locs, locs, p=2)

        batch_idx = torch.arange(bsz, device=device).unsqueeze(-1).expand_as(lift_idxs)
        lift_pos = locs[batch_idx, lift_idxs]

        d_to_lift = torch.cdist(locs, lift_pos, p=2)

        fi = floor_id_total.unsqueeze(2)
        fj = floor_id_total.unsqueeze(1)
        same_floor = fi == fj

        cross = d_to_lift.unsqueeze(2) + d_to_lift.unsqueeze(1)
        cross_cost = cross.min(dim=-1).values

        d_eff = torch.where(same_floor, euclid, cross_cost)
        return d_eff

    @staticmethod
    def _pair_features(td, d_eff: torch.Tensor) -> torch.Tensor:
        locs = td["locs"]
        floor_id = td["floor_id_total"]
        bsz, n_nodes, _ = locs.shape
        device = locs.device

        euclidean = torch.cdist(locs, locs, p=2)
        diff = locs.unsqueeze(2) - locs.unsqueeze(1)
        abs_dx = diff[..., 0].abs()
        abs_dy = diff[..., 1].abs()
        detour = (d_eff - euclidean).clamp(min=0.0)
        same_floor = (floor_id.unsqueeze(2) == floor_id.unsqueeze(1)).float()

        lift_num = int(td["lift_num"][0, 0].item()) if td["lift_num"].dim() == 2 else int(
            td["lift_num"][0].item()
        )
        same_task_2d = _compute_same_task_mask(n_nodes, lift_num, device).float()
        same_task = same_task_2d.unsqueeze(0).expand(bsz, -1, -1)
        ones = torch.ones_like(euclidean)

        return torch.stack(
            [euclidean, abs_dx, abs_dy, detour, same_floor, same_task, ones],
            dim=-1,
        )

    def precompute(self, td) -> None:
        if "cost_matrix" in td:
            d_eff = td["cost_matrix"]
        else:
            if "lift_idxs" in td:
                lift_idxs = td["lift_idxs"]
            else:
                lift_num = td["lift_num"][:, 0] if td["lift_num"].dim() == 2 else td["lift_num"]
                max_lift = int(lift_num.max().item())
                lift_idxs = (
                    torch.arange(1, 1 + max_lift, device=td["locs"].device)
                    .unsqueeze(0)
                    .expand(td["locs"].shape[0], -1)
                )
            d_eff = self.compute_effective_distance(td["locs"], td["floor_id_total"], lift_idxs)

        pair_feats = self._pair_features(td, d_eff)
        enc_bias = self.encoder_bias_net(pair_feats).permute(0, 3, 1, 2).contiguous()
        dec_bias = self.decoder_bias_net(pair_feats).squeeze(-1)

        self._cache["d_eff"] = d_eff
        self._cache["enc_bias"] = enc_bias
        self._cache["dec_bias"] = dec_bias
        self._cache["pair_feats"] = pair_feats

    def get_encoder_bias(self) -> torch.Tensor:
        return self._cache["enc_bias"]

    def get_decoder_logit_bias(self, td) -> torch.Tensor:
        dec_bias = self._cache["dec_bias"]
        cur = td["current_node"].squeeze(-1)
        b = torch.arange(dec_bias.size(0), device=dec_bias.device)
        return dec_bias[b, cur]

    def get_current_distance_row(self, td) -> torch.Tensor:
        d_eff = self._cache["d_eff"]
        cur = td["current_node"].squeeze(-1)
        b = torch.arange(d_eff.size(0), device=d_eff.device)
        return d_eff[b, cur]
