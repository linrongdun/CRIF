import numpy as np
import scipy.stats as stats
import torch


class CEMOptimizer:
    def __init__(self, solution_dim, config, upper_bound, lower_bound):
        self.solution_dim = solution_dim
        self.config = config
        self.max_iters = config.agent.CEM.max_iters
        self.population_size = int(config.agent.CEM.popsize * (1 - config.agent.CEM.mix_coef))
        self.policy_population_size = int(config.agent.CEM.popsize * config.agent.CEM.mix_coef)
        self.num_elites = config.agent.CEM.num_elites
        self.alpha = config.agent.CEM.alpha
        self.epsilon = config.agent.CEM.epsilon
        self.max_value = config.agent.CEM.max_value
        self.min_value = config.agent.CEM.min_value
        self.upper_bound = upper_bound.cpu().numpy()
        self.lower_bound = lower_bound.cpu().numpy()
        self.initial_variance = np.square(self.upper_bound - self.lower_bound) / 16

        if self.num_elites > self.population_size + self.policy_population_size:
            raise ValueError("The number of elites must not exceed the population size.")

    def reset(self):
        return None

    def obtain_solution(self, sample_policy, cost_function, initial_mean):
        mean = initial_mean.cpu().numpy()
        variance = self.initial_variance
        distribution = stats.truncnorm(-2, 2, loc=np.zeros_like(mean), scale=np.ones_like(variance))
        best_cost = float("inf")
        best_solution = mean
        policy_samples = None
        if self.policy_population_size:
            policy_samples = sample_policy(self.policy_population_size)

        for _ in range(self.max_iters):
            if np.max(variance) <= self.epsilon:
                break
            lower_distance = mean - self.lower_bound
            upper_distance = self.upper_bound - mean
            constrained_variance = np.minimum(
                np.minimum(np.square(lower_distance / 2), np.square(upper_distance / 2)),
                variance,
            )
            samples = distribution.rvs(size=[self.population_size, self.solution_dim])
            samples = samples * np.sqrt(constrained_variance) + mean
            if policy_samples is not None:
                samples = np.concatenate((samples, policy_samples), axis=0)
            samples = samples.astype(np.float32)

            with torch.no_grad():
                costs = cost_function(samples, return_torch=False)
            costs[costs < self.min_value] = self.max_value
            sorted_indices = np.argsort(costs)
            elites = samples[sorted_indices[: self.num_elites]]
            if self.config.agent.CEM.select_min and costs[sorted_indices[0]] < best_cost:
                best_cost = costs[sorted_indices[0]]
                best_solution = samples[sorted_indices[0]]

            new_mean = np.mean(elites, axis=0)
            new_variance = np.var(elites, axis=0)
            mean = self.alpha * mean + (1 - self.alpha) * new_mean
            variance = self.alpha * variance + (1 - self.alpha) * new_variance

        return best_solution if self.config.agent.CEM.select_min else mean
