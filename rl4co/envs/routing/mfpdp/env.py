import torch

from tensordict.tensordict import TensorDict
from torchrl.data import Bounded, Composite, Unbounded

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.utils.ops import gather_by_index, get_tour_length
from rl4co.utils.pylogger import get_pylogger

from .generator import MFPDPGenerator
from .render import render

log = get_pylogger(__name__)


class MFPDPEnv(RL4COEnvBase):
    """Multi-Floor Pickup and Delivery Problem (MFPDP) environment.

    A single vehicle starts at a depot, visits pickup-delivery pairs across multiple
    floors connected by elevators, and returns to the depot.

    Node layout (indices):
        0                                 : depot
        1 .. num_lift                     : elevator nodes (floor = 0)
        num_lift+1 .. num_lift+num_pickup : pickup nodes
        num_lift+num_pickup+1 .. end      : delivery nodes

    Movement rules:
        - From a non-elevator node (floor > 0): can only move to same-floor nodes or
          elevator nodes (floor = 0).
        - From an elevator node (floor = 0, index != 0): can move to any non-elevator
          node regardless of floor; cannot move to another elevator; if PD tasks remain,
          cannot return to depot.
        - Elevator nodes can be revisited (their visited flag is reset after each visit).

    Constraints:
        - Each pickup must be visited before its paired delivery.
        - All PD nodes must be visited before returning to depot.
        - Episode ends when the vehicle returns to depot after visiting all PD nodes.

    Reward:
        Negative tour length (depot -> visit sequence -> depot).

    Args:
        generator: MFPDPGenerator instance
        generator_params: parameters forwarded to MFPDPGenerator if generator is None
    """

    name = "mfpdp"

    def __init__(
        self,
        generator: MFPDPGenerator = None,
        generator_params: dict = {},
        **kwargs,
    ):
        super().__init__(**kwargs)
        if generator is None:
            generator = MFPDPGenerator(**generator_params)
        self.generator = generator
        self._make_spec(self.generator)

    @staticmethod
    def _step(td: TensorDict) -> TensorDict:
        current_node = td["action"].unsqueeze(-1)

        visited = td["visited"]
        available = td["available"]
        to_delivery = td["to_delivery"]
        floor_id_total = td["floor_id_total"]
        depot_count = td["depot_count"]
        lift_num = td["lift_num"]
        bsize = visited.shape[0]

        # Mark visited and unavailable
        visited = visited.scatter(-1, current_node, True)
        available = available.scatter(-1, current_node, False)

        # Elevator nodes (floor=0, index!=0) can be revisited: reset visited to False
        is_elevator = (
            floor_id_total.gather(-1, current_node).squeeze(-1) == 0
        ) & (current_node.squeeze(-1) != 0)
        visited[torch.arange(bsize, device=visited.device), current_node.squeeze(-1)] = (
            ~is_elevator
        )

        # Depot counter
        depot_count = depot_count + (current_node == 0).long()
        done = depot_count >= 2

        # Unlock delivery when its paired pickup is visited
        pickup_start = 1 + lift_num[:, 0:1]  # [bsize, 1]
        total_pd = td["locs"].shape[1] - 1 - lift_num[:, 0:1]
        num_pickup = total_pd // 2
        pickup_end = pickup_start + num_pickup

        is_pickup = (current_node >= pickup_start) & (current_node < pickup_end)
        if is_pickup.any():
            mask_p = is_pickup.squeeze(-1)
            relative = (current_node[mask_p] - pickup_start[mask_p]).squeeze(-1)
            delivery_idx = relative + pickup_start[mask_p, 0] + num_pickup[mask_p, 0]
            batch_idx = torch.arange(bsize, device=visited.device)[mask_p]
            to_delivery[batch_idx, delivery_idx] = True

        prev_pot = td.get(
            "potential_target",
            torch.zeros(bsize, 1, dtype=torch.long, device=visited.device),
        )
        if prev_pot.ndim == 1:
            prev_pot = prev_pot.unsqueeze(-1)

        td.update(
            {
                "current_node": current_node,
                "visited": visited,
                "available": available,
                "to_delivery": to_delivery,
                "depot_count": depot_count,
                "done": done,
                "reward": torch.zeros_like(done, dtype=torch.float),
                "i": td["i"] + 1,
                "prev_real_node": current_node.to(torch.long),
                "prev_potential_node": prev_pot.to(torch.long),
            }
        )
        # Recompute masks after state update
        td["action_mask"] = MFPDPEnv.get_action_mask(td)
        td["potential_mask"] = MFPDPEnv.get_potential_target_mask(td)
        return td

    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        if td is None:
            raise ValueError("_reset requires externally generated td from the generator.")
        device = td.device

        depot = td["depot"]  # [batch, 1, 2]
        lifts = td["lifts"]  # [batch, num_lift, 2]
        pd_locs = td["locs"]  # [batch, num_pd, 2]
        floor_id_total = td["floor_id"]  # [batch, total_nodes]
        floor_num = td["floor_num"]  # [batch, 1]
        lift_num = td["lift_num"]  # [batch, 1]

        all_locs = torch.cat([depot, lifts, pd_locs], dim=-2)
        bsize, total_nodes, _ = all_locs.shape

        num_lift = lifts.shape[1]
        num_pd = pd_locs.shape[1]
        num_pickup = num_pd // 2

        # to_delivery: depot=True, lifts=True, pickups=True, deliveries=False
        to_delivery = torch.cat(
            [
                torch.ones(*batch_size, 1 + num_lift + num_pickup, dtype=torch.bool, device=device),
                torch.zeros(*batch_size, num_pickup, dtype=torch.bool, device=device),
            ],
            dim=-1,
        )

        visited = torch.zeros(bsize, total_nodes, dtype=torch.bool, device=device)
        available = torch.ones(bsize, total_nodes, dtype=torch.bool, device=device)

        # First step: can only visit depot
        action_mask = torch.zeros(bsize, total_nodes, dtype=torch.bool, device=device)
        action_mask[:, 0] = True

        # Potential mask: all unvisited (relaxed for planning head)
        potential_mask = torch.ones(bsize, total_nodes, dtype=torch.bool, device=device)

        return TensorDict(
            {
                "locs": all_locs,
                "floor_id_total": floor_id_total,
                "floor_num": floor_num,
                "lift_num": lift_num,
                "current_node": torch.zeros(bsize, 1, dtype=torch.long, device=device),
                "visited": visited,
                "available": available,
                "depot_count": torch.zeros(bsize, 1, dtype=torch.long, device=device),
                "action_mask": action_mask,
                "potential_mask": potential_mask,
                "prev_real_node": torch.zeros(bsize, 1, dtype=torch.long, device=device),
                "prev_potential_node": torch.zeros(
                    bsize, 1, dtype=torch.long, device=device
                ),
                "to_delivery": to_delivery,
                "done": torch.zeros(bsize, 1, dtype=torch.bool, device=device),
                "reward": torch.zeros(bsize, 1, dtype=torch.float, device=device),
                "i": torch.zeros(bsize, 1, dtype=torch.long, device=device),
            },
            batch_size=batch_size,
        )

    def _make_spec(self, generator: MFPDPGenerator):
        total_nodes = generator.num_depot + generator.num_lift_loc + generator.num_pd_loc
        self.observation_spec = Composite(
            locs=Bounded(
                low=generator.min_loc,
                high=generator.max_loc,
                shape=(total_nodes, 2),
                dtype=torch.float32,
            ),
            floor_id_total=Unbounded(shape=(total_nodes,), dtype=torch.int64),
            current_node=Unbounded(shape=(1,), dtype=torch.int64),
            prev_real_node=Unbounded(shape=(1,), dtype=torch.int64),
            prev_potential_node=Unbounded(shape=(1,), dtype=torch.int64),
            visited=Unbounded(shape=(total_nodes,), dtype=torch.bool),
            available=Unbounded(shape=(total_nodes,), dtype=torch.bool),
            action_mask=Unbounded(shape=(total_nodes,), dtype=torch.bool),
            potential_mask=Unbounded(shape=(total_nodes,), dtype=torch.bool),
            to_delivery=Unbounded(shape=(total_nodes,), dtype=torch.bool),
            shape=(),
        )
        self.action_spec = Bounded(
            shape=(1,), dtype=torch.int64, low=0, high=total_nodes,
        )
        self.reward_spec = Unbounded(shape=(1,))
        self.done_spec = Unbounded(shape=(1,), dtype=torch.bool)

    @staticmethod
    def _get_reward(td, actions) -> torch.Tensor:
        locs = td["locs"]
        locs_ordered = torch.cat(
            [
                locs[..., 0:1, :],
                gather_by_index(locs, actions),
                locs[..., 0:1, :],
            ],
            dim=-2,
        )
        return -get_tour_length(locs_ordered)

    @staticmethod
    def get_action_mask(td: TensorDict) -> torch.Tensor:
        """Compute action mask respecting multi-floor movement and PD precedence.

        Rules applied in order:
            A) Start from ~visited (unvisited = selectable).
            B) On elevator (floor=0, idx!=0): block other elevators; block depot if PD remain.
            C) On non-elevator (floor>0): restrict to same-floor or floor-0 nodes.
            D) All PD done + on depot-floor or floor-0: force depot only.
               All PD done + on other floor: force elevator only.
            E) Pickup-before-delivery: mask &= to_delivery.
            F) Single-floor special case: block elevator nodes entirely.
        """
        floor_id_total = td["floor_id_total"]
        visited = td["visited"]
        current_node = td["current_node"]
        to_delivery = td["to_delivery"]
        lift_num = td["lift_num"]

        bsize, total_nodes = visited.shape
        device = visited.device
        idx_range = torch.arange(total_nodes, device=device).unsqueeze(0).expand(bsize, -1)

        # (A) Unvisited nodes
        mask = ~visited

        current_floor = floor_id_total.gather(1, current_node)  # [bsize, 1]
        current_floor_1d = current_floor.squeeze(-1)

        # PD completion check
        pd_start = 1 + lift_num[:, 0]  # [bsize]
        # Build a range mask for PD indices across the batch
        pd_mask = idx_range >= pd_start.unsqueeze(-1)
        pd_visited = visited & pd_mask
        all_pd_visited = (pd_visited.long().sum(-1) == pd_mask.long().sum(-1))

        is_lift_node = (current_floor_1d == 0) & (current_node.squeeze(-1) != 0)

        # (B) On elevator: block other elevators; block depot if PD remain
        other_elevators = (floor_id_total == 0) & (idx_range != 0)
        elevator_constraint = torch.ones_like(mask)
        elevator_constraint[is_lift_node] &= ~other_elevators[is_lift_node]

        need_continue = ~all_pd_visited & is_lift_node
        no_depot = torch.ones_like(mask)
        no_depot[:, 0] = False
        elevator_constraint[need_continue] &= no_depot[need_continue]

        mask &= elevator_constraint

        # (C) Non-elevator: same floor or floor 0
        floor_ok = (floor_id_total == 0) | (
            floor_id_total == current_floor.expand(-1, total_nodes)
        )
        not_lift_batch = ~is_lift_node
        floor_constraint = torch.ones_like(mask)
        floor_constraint[not_lift_batch] &= floor_ok[not_lift_batch]
        mask &= floor_constraint

        # (D) All PD done: route back to depot
        depot_floor = floor_id_total[:, 0]
        can_reach_depot = (current_floor_1d == depot_floor) | (current_floor_1d == 0)
        batch_to_depot = all_pd_visited & can_reach_depot
        batch_to_lift = all_pd_visited & ~can_reach_depot

        only_depot = torch.zeros_like(mask)
        only_depot[:, 0] = True
        mask[batch_to_depot] = only_depot[batch_to_depot]

        only_lifts = (floor_id_total == 0) & (idx_range != 0)
        mask[batch_to_lift] = only_lifts[batch_to_lift] & mask[batch_to_lift]

        # (E) Pickup before delivery
        mask &= to_delivery

        # (F) Single-floor: block all elevator nodes
        if "floor_num" in td and (td["floor_num"] == 1).all():
            elevator_positions = (floor_id_total == 0) & (idx_range != 0)
            mask[elevator_positions] = False

        return mask

    @staticmethod
    def get_potential_target_mask(td: TensorDict) -> torch.Tensor:
        """Compute potential target mask for the planning head (Decoder A).

        Relaxed constraints compared to action_mask:
            1) Unvisited nodes are selectable.
            2) If current node is an elevator, other elevators are blocked.
            3) If all PD nodes are visited, only depot is selectable.
        No floor-reachability constraint (planning can look across floors).
        """
        floor_id_total = td["floor_id_total"]
        visited = td["visited"]
        current_node = td["current_node"]

        bsize, total_nodes = visited.shape
        device = visited.device
        idx_range = torch.arange(total_nodes, device=device).unsqueeze(0).expand(bsize, -1)

        # Start: all unvisited
        potential_mask = ~visited.clone()

        # Current node info
        current_floor = floor_id_total.gather(1, current_node).squeeze(-1)  # [bsize]

        # If on elevator: block other elevators
        is_lift_node = (current_floor == 0) & (current_node.squeeze(-1) != 0)
        other_elevators = (floor_id_total == 0) & (idx_range != 0)
        if is_lift_node.any():
            potential_mask[is_lift_node] &= ~other_elevators[is_lift_node]

        # If all PD visited: only depot
        lift_num = td["lift_num"]
        pd_start = 1 + lift_num[:, 0]
        pd_mask_range = idx_range >= pd_start.unsqueeze(-1)
        pd_visited = visited & pd_mask_range
        all_pd_visited = pd_visited.long().sum(-1) == pd_mask_range.long().sum(-1)
        if all_pd_visited.any():
            only_depot = torch.zeros_like(potential_mask)
            only_depot[:, 0] = True
            potential_mask[all_pd_visited] = only_depot[all_pd_visited]

        return potential_mask

    def check_solution_validity(self, td: TensorDict, actions: torch.Tensor) -> None:
        """Validate a complete solution for MFPDP constraints."""
        batch_size, seq_len = actions.shape
        floor_id_total = td["floor_id_total"]
        lift_num = td["lift_num"][:, 0]
        locs = td["locs"]
        total_nodes = locs.shape[1]

        for b in range(batch_size):
            pd_start = 1 + lift_num[b].item()
            num_pd = total_nodes - pd_start
            num_pickup = num_pd // 2

            # 1. All PD nodes visited exactly once
            pd_indices = set(range(pd_start, total_nodes))
            visited_pd = set()
            for a in actions[b].tolist():
                if a in pd_indices:
                    assert a not in visited_pd, (
                        f"Batch {b}: PD node {a} visited more than once"
                    )
                    visited_pd.add(a)
            assert visited_pd == pd_indices, (
                f"Batch {b}: not all PD nodes visited. "
                f"Missing: {pd_indices - visited_pd}"
            )

            # 2. Pickup before delivery
            visit_order = {}
            for step, a in enumerate(actions[b].tolist()):
                visit_order[a] = step
            for i in range(num_pickup):
                p_idx = pd_start + i
                d_idx = pd_start + num_pickup + i
                assert visit_order[p_idx] < visit_order[d_idx], (
                    f"Batch {b}: delivery {d_idx} visited before pickup {p_idx}"
                )

            # 3. Floor transition legality
            prev = 0  # start at depot
            for a in actions[b].tolist():
                floor_prev = floor_id_total[b, prev].item()
                floor_next = floor_id_total[b, a].item()
                if floor_prev != 0 and floor_next != 0 and floor_prev != floor_next:
                    raise AssertionError(
                        f"Batch {b}: illegal floor transition {floor_prev} -> {floor_next} "
                        f"(node {prev} -> {a})"
                    )
                prev = a

    def get_num_starts(self, td):
        """Only pickup nodes can be start nodes."""
        lift_num = td["lift_num"][:, 0]
        pd_start = 1 + lift_num
        total_nodes = td["locs"].shape[-2]
        num_pd = total_nodes - pd_start
        return (num_pd // 2).min().item()

    @staticmethod
    def render(td: TensorDict, actions: torch.Tensor = None, ax=None, **kwargs):
        return render(td, actions, ax, **kwargs)
