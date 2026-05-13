from collections.abc import Callable
from typing import Union

import torch

from tensordict.tensordict import TensorDict
from torch.distributions import Normal, Uniform

from rl4co.envs.common.utils import Generator, get_sampler
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class MFPDPGenerator(Generator):
    """Data generator for the Multi-Floor Pickup and Delivery Problem (MFPDP).

    Generates instances with:
        - 1 depot (random floor in [1, num_floor])
        - num_lift_loc elevator nodes (floor = 0)
        - num_pd_loc / 2 pickup nodes (random floor in [1, num_floor])
        - num_pd_loc / 2 delivery nodes (random floor in [1, num_floor])

    Node order in generated data: depot -> lifts -> pickups -> deliveries.

    Args:
        num_pd_loc: total number of pickup + delivery locations (must be even)
        num_lift_loc: number of elevator nodes
        num_floor: number of real floors (1-indexed; floor 0 is reserved for elevators)
        use_default_mapping: if True, override num_lift_loc and num_floor based on num_pd_loc
        min_loc: minimum coordinate value
        max_loc: maximum coordinate value
        loc_distribution: distribution for PD node coordinates
        depot_distribution: distribution for depot coordinates
        lift_distribution: distribution for elevator coordinates
        floor_id_distribution: distribution used to sample floor assignments for PD nodes

    Returns:
        TensorDict with keys:
            locs [batch, num_pd_loc, 2]: PD node coordinates
            depot [batch, 1, 2]: depot coordinates
            lifts [batch, num_lift_loc, 2]: elevator coordinates
            floor_id [batch, 1 + num_lift_loc + num_pd_loc]: floor id for ALL nodes (depot+lifts+PD)
            floor_num [batch, 1]: number of floors
            lift_num [batch, 1]: number of elevator nodes
    """

    DEFAULT_LIFT_NUMS = {
        10: 2, 20: 3, 30: 3, 50: 4, 75: 4,
        100: 5, 150: 10, 200: 20, 500: 20, 1000: 20,
    }

    DEFAULT_FLOOR_NUMS = {
        10: 2, 20: 3, 30: 3, 50: 4, 75: 4,
        100: 5, 150: 10, 200: 20, 500: 20, 1000: 20,
    }

    def __init__(
        self,
        num_pd_loc: int = 20,
        num_lift_loc: int = 3,
        num_floor: int = 3,
        use_default_mapping: bool = False,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: Union[int, float, str, type, Callable] = Uniform,
        depot_distribution: Union[int, float, str, type, Callable] = Uniform,
        lift_distribution: Union[int, float, str, type, Callable] = Uniform,
        floor_id_distribution: Union[int, float, str, type, Callable] = Uniform,
        **kwargs,
    ):
        self.num_pd_loc = num_pd_loc
        self.num_depot = 1

        if use_default_mapping:
            available = sorted(self.DEFAULT_LIFT_NUMS.keys())
            closest = next((s for s in available if s >= num_pd_loc), available[-1])
            self.num_lift_loc = self.DEFAULT_LIFT_NUMS[closest]
            closest = next(
                (s for s in sorted(self.DEFAULT_FLOOR_NUMS.keys()) if s >= num_pd_loc),
                sorted(self.DEFAULT_FLOOR_NUMS.keys())[-1],
            )
            self.num_floor = self.DEFAULT_FLOOR_NUMS[closest]
        else:
            self.num_lift_loc = num_lift_loc
            self.num_floor = num_floor

        self.min_loc = min_loc
        self.max_loc = max_loc

        if self.num_pd_loc % 2 != 0:
            log.warning("num_pd_loc must be even. Adding 1.")
            self.num_pd_loc += 1

        self.num_loc = self.num_pd_loc + self.num_depot + self.num_lift_loc

        # Samplers
        self.loc_sampler = kwargs.get("loc_sampler") or get_sampler(
            "loc", loc_distribution, min_loc, max_loc, **kwargs
        )
        self.depot_sampler = kwargs.get("depot_sampler") or get_sampler(
            "depot", depot_distribution, min_loc, max_loc, **kwargs
        )
        self.lift_sampler = kwargs.get("lift_sampler") or get_sampler(
            "lift", lift_distribution, min_loc, max_loc, **kwargs
        )
        self.floor_id_sampler = kwargs.get("floor_id_sampler") or get_sampler(
            "floor_id", floor_id_distribution, 0, 1
        )

        # Clustered coordinates (e.g. warehouse aisles): centers + Gaussian jitter
        self.use_clustered_coords = bool(kwargs.get("use_clustered_coords", False))
        self.cluster_std = float(kwargs.get("cluster_std", 0.06))
        self.cluster_count = kwargs.get("cluster_count", None)

    def _generate(self, batch_size) -> TensorDict:
        depot = self.depot_sampler.sample((*batch_size, self.num_depot, 2))
        if self.use_clustered_coords:
            num_clusters = self.cluster_count or max(2, int(self.num_floor))
            centers = torch.rand(*batch_size, num_clusters, 2)
            centers = centers * (self.max_loc - self.min_loc) + self.min_loc
            assign = torch.randint(
                0, num_clusters, (*batch_size, self.num_pd_loc), dtype=torch.long
            )
            cluster_dim = len(batch_size)
            idxx = assign.unsqueeze(-1).expand(*assign.shape, 2)
            base = torch.gather(centers, dim=cluster_dim, index=idxx)
            noise = torch.randn_like(base) * self.cluster_std
            locs = (base + noise).clamp(self.min_loc, self.max_loc)
        else:
            locs = self.loc_sampler.sample((*batch_size, self.num_pd_loc, 2))
        lifts = self.lift_sampler.sample((*batch_size, self.num_lift_loc, 2))

        # Floor IDs for PD nodes: uniform in (0,1] * num_floor, ceiled, so range [1, num_floor]
        floor_id_pd = (
            (self.floor_id_sampler.sample((*batch_size, self.num_pd_loc)) * self.num_floor)
            .ceil()
            .long()
            .clamp(min=1)
        )

        depot_floor = torch.randint(1, self.num_floor + 1, (*batch_size, self.num_depot))
        lift_floor = torch.zeros(*batch_size, self.num_lift_loc, dtype=torch.long)

        # Concatenated floor_id for all nodes: depot -> lifts -> PD
        floor_id_total = torch.cat([depot_floor, lift_floor, floor_id_pd], dim=-1)
        floor_num = torch.full((*batch_size, 1), self.num_floor, dtype=torch.long)
        lift_num = torch.full((*batch_size, 1), self.num_lift_loc, dtype=torch.long)

        return TensorDict(
            {
                "locs": locs,
                "depot": depot,
                "lifts": lifts,
                "floor_id": floor_id_total,
                "floor_num": floor_num,
                "lift_num": lift_num,
            },
            batch_size=batch_size,
        )
