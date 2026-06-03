import torch

from .CEM import CEMOptimizer
from .controller import Controller


class MPC(Controller):
    def __init__(self, agent, logger=None):
        super().__init__(agent, logger=logger)
        action_count = self.config.agent.predict_length
        action_low = torch.as_tensor(
            self.env.action_space.low, dtype=torch.float32, device=self.config.device
        )
        action_high = torch.as_tensor(
            self.env.action_space.high, dtype=torch.float32, device=self.config.device
        )
        self.lower_bound = action_low.repeat(action_count)
        self.upper_bound = action_high.repeat(action_count)
        self.previous_solution = (self.lower_bound + self.upper_bound) / 2
        self.optimizer = CEMOptimizer(
            solution_dim=self.previous_solution.numel(),
            config=self.config,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

    def reset(self):
        self.previous_solution = (self.lower_bound + self.upper_bound) / 2
        self.optimizer.reset()

    def sample(self, states, epoch=-1, step=-1):
        raise RuntimeError("CRIF uses the QC policy to sample online actions.")
