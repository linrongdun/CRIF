import random
import sys

import jax
import numpy as np
from absl import flags
from ml_collections import config_flags

from mbrl.qchunking_main.agents import agents
from mbrl.qchunking_main.utils.datasets import Dataset, ReplayBuffer
from mbrl.qchunking_main.utils.flax_utils import restore_agent_with_file, save_agent


FLAGS = flags.FLAGS

flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("buffer_size", 200000, "Replay buffer size.")
flags.DEFINE_integer("utd_ratio", 1, "Update-to-data ratio.")
flags.DEFINE_float("discount", 0.99, "Discount factor.")
flags.DEFINE_integer("horizon_length", 5, "Action chunk length.")
config_flags.DEFINE_config_file(
    "agent", "mbrl/qchunking_main/agents/acfql.py", lock_config=False
)


class QC_main:
    def __init__(self, env, eval_env, train_dataset, imu_number):
        FLAGS(sys.argv, known_only=True)
        self.configs = FLAGS.agent
        self.env = env
        self.eval_env = eval_env
        self.discount = FLAGS.discount
        self.action_dim = int(np.prod(env.action_space.shape))
        self.QC_horizon_length = FLAGS.horizon_length
        self.configs["horizon_length"] = self.QC_horizon_length

        random.seed(FLAGS.seed)
        np.random.seed(FLAGS.seed)

        dataset = {key: np.asarray(value).copy() for key, value in train_dataset.items()}
        extra_steps = max(0, int(imu_number) - 1)
        if extra_steps:
            padding = np.zeros((len(dataset["observations"]), extra_steps * 7), dtype=np.float32)
            dataset["observations"] = np.concatenate([dataset["observations"], padding], axis=-1)
            dataset["next_observations"] = np.concatenate(
                [dataset["next_observations"], padding.copy()], axis=-1
            )

        self.train_dataset = Dataset.create(**dataset)
        self.example_batch = self.train_dataset.sample(())
        self.agent_class = agents[self.configs["agent_name"]]
        self.agent = self.agent_class.create(
            FLAGS.seed,
            self.example_batch["observations"],
            self.example_batch["actions"],
            self.configs,
        )
        self.replay_buffer = ReplayBuffer.create_from_initial_dataset(
            dict(self.train_dataset),
            size=max(FLAGS.buffer_size, self.train_dataset.size + 1),
        )

    def save_agent(self, save_dir):
        save_agent(agent=self.agent, save_dir=save_dir)

    def restore_agent(self, save_dir):
        agent = self.agent_class.create(
            FLAGS.seed,
            self.example_batch["observations"],
            self.example_batch["actions"],
            self.configs,
        )
        self.agent = restore_agent_with_file(agent, save_dir)

    def batch_sample_sequence(self, batch_size):
        return self.train_dataset.sample_sequence(
            batch_size, sequence_length=self.QC_horizon_length, discount=self.discount
        )

    def online_batch_sample_sequence(self, batch_size):
        return self.replay_buffer.sample_sequence(
            batch_size, sequence_length=self.QC_horizon_length, discount=self.discount
        )

    def sample_actions(self, observations, rng):
        return self.agent.sample_actions(observations=observations, rng=rng)

    def learn(self, batch):
        self.agent, info = self.agent.update(batch)
        return info

    def online_learn(self, batch):
        batch = jax.tree.map(
            lambda value: value.reshape(
                (FLAGS.utd_ratio, self.configs["batch_size"]) + value.shape[1:]
            ),
            batch,
        )
        self.agent, info = self.agent.batch_update(batch)
        return info
