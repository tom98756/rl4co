"""DRL-SCFO Model: REINFORCE training wrapper."""

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.models.rl import REINFORCE
from rl4co.models.rl.reinforce.baselines import REINFORCEBaseline

from .policy import SCFOPolicy


class SCFOModel(REINFORCE):
    """DRL-SCFO model trained with REINFORCE + rollout baseline."""

    def __init__(
        self,
        env: RL4COEnvBase,
        policy: SCFOPolicy = None,
        baseline: REINFORCEBaseline | str = "rollout",
        policy_kwargs: dict = {},
        baseline_kwargs: dict = {},
        **kwargs,
    ):
        if policy is None:
            policy = SCFOPolicy(env_name=env.name, **policy_kwargs)
        super().__init__(env, policy, baseline, baseline_kwargs, **kwargs)
