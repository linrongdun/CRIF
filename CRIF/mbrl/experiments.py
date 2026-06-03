import os
import time

import jax
import numpy as np
import torch

import mbrl.agent as agent_module
from mbrl.envs import make_env
from mbrl.qchunking_main.QC import QC_main


class MBRL:
    def __init__(self, config, logger):
        env, eval_env, offline_data = make_env(config)
        self.config = config
        self.env = env
        self.offline_data = offline_data
        self.logger = logger
        self.log_dir = logger._log_dir
        self.model_path = os.path.join(self.log_dir, "trained_dynamics_model.pth")
        self.policy_path = os.path.join(self.log_dir, "policy.pkl")
        self.best_model_path = os.path.join(self.log_dir, "best_trained_dynamics_model.pth")
        self.best_policy_path = os.path.join(self.log_dir, "best_policy.pkl")
        self.imu_number = int(config.experiment.imu_number)
        self.hammer_pose_idx = np.arange(26, 33, dtype=int)
        self.policy = QC_main(env, eval_env, offline_data, self.imu_number)
        self.action_dim = int(self.policy.action_dim)
        self.horizon_length = self.policy.QC_horizon_length
        agent_class = agent_module.get_item(config.agent.name)
        self.agent = agent_class(config, env, logger)
        self.batch_size = config.experiment.batch_size
        self.offline_model_train_epochs = config.experiment.offline_modeltrain_epoch
        self.steps = 0
        self.best_return = -float("inf")
        self.key = jax.random.PRNGKey(config.seed)

    def learn_policy(self, offline=True):
        if offline:
            batch = self.policy.batch_sample_sequence(batch_size=self.batch_size)
        else:
            batch = self.policy.online_batch_sample_sequence(batch_size=self.batch_size)

        observations = batch["observations"]
        if self.imu_number > 1:
            observations = observations[:, : -(self.imu_number - 1) * 7]
        predicted_imu = self.agent.predict_imu_seq_batch(observations, assume_nonimu=False)
        augmented_observations = observations.copy()
        augmented_observations[:, self.hammer_pose_idx] = predicted_imu[:, 0, :]
        if self.imu_number > 1:
            tail = predicted_imu[:, 1:, :].reshape(observations.shape[0], -1)
            augmented_observations = np.concatenate([augmented_observations, tail], axis=1)

        next_observations = batch["next_observations"]
        if self.imu_number > 1:
            next_observations = next_observations[:, :, : -(self.imu_number - 1) * 7]
        batch_size, sequence_length, observation_dim = next_observations.shape
        next_flat = next_observations.reshape(batch_size * sequence_length, observation_dim)
        predicted_next_imu = self.agent.predict_imu_seq_batch(next_flat, assume_nonimu=False)
        augmented_next_flat = next_flat.copy()
        augmented_next_flat[:, self.hammer_pose_idx] = predicted_next_imu[:, 0, :]
        if self.imu_number > 1:
            tail = predicted_next_imu[:, 1:, :].reshape(batch_size * sequence_length, -1)
            augmented_next_flat = np.concatenate([augmented_next_flat, tail], axis=1)

        data = {
            "observations": augmented_observations,
            "actions": batch["actions"],
            "next_observations": augmented_next_flat.reshape(batch_size, sequence_length, -1),
            "terminals": batch["terminals"],
            "rewards": batch["rewards"],
            "valid": batch["valid"],
            "masks": batch["masks"],
        }
        return self.policy.learn(data) if offline else self.policy.online_learn(data)

    def train_offline_dynamics_model(self):
        start_time = time.time()
        for epoch in range(self.offline_model_train_epochs):
            episode_return = self._run_offline_episode(epoch, train_dynamics=True)
            self.logger.log(
                {
                    "episode_reward": episode_return,
                    "episode": epoch,
                    "step": self.steps,
                    "total_time": time.time() - start_time,
                }
            )
        self.agent.save(self.model_path)

    def train_offline_policy(self):
        for epoch in range(self.config.experiment.offline_ntrain_iters):
            episode_return = self._run_offline_episode(epoch, train_dynamics=False)
            print(f"[offline] epoch:{epoch:4d} return:{episode_return:.6f}")
        self.policy.save_agent(self.policy_path)

    def _run_offline_episode(self, epoch, train_dynamics):
        start = epoch * self.config.experiment.horizon
        stop = start + self.config.experiment.horizon
        if stop > len(self.offline_data["observations"]):
            raise ValueError("The offline dataset is too short for the configured training horizon.")

        self.agent.set_epoch(epoch)
        if train_dynamics and (epoch - 1) % 2 == 0:
            self.agent.train()

        states = [self.offline_data["observations"][start]]
        episode_return = 0.0
        for index in range(start, stop):
            if not train_dynamics:
                self.learn_policy()
            next_state = self.offline_data["next_observations"][index]
            states.append(next_state)
            episode_return += float(self.offline_data["rewards"][index])
            self.steps += 1

        if train_dynamics:
            self.agent.add_data(np.stack(states))
        return episode_return

    def train_online_policy(self):
        start_time = time.time()
        latest_return = 0.0
        for epoch in range(1, self.config.experiment.online_ntrain_iters + 1):
            latest_return = self._run_online_episode(epoch)
            print(f"[online] epoch:{epoch:4d} return:{latest_return:.6f}")
            self.logger.log(
                {
                    "episode_reward": latest_return,
                    "episode": epoch,
                    "step": self.steps,
                    "total_time": time.time() - start_time,
                }
            )
            if latest_return > self.best_return:
                self.best_return = latest_return
                self.agent.save(self.best_model_path)
                self.policy.save_agent(self.best_policy_path)
        self.agent.save(self.model_path)
        self.policy.save_agent(self.policy_path)
        return latest_return

    def _augment_observation(self, observation):
        predicted_imu = self.agent.predict_imu_seq_batch(observation, assume_nonimu=False)
        predicted_imu = np.asarray(predicted_imu, dtype=np.float32)
        if predicted_imu.ndim == 3:
            predicted_imu = predicted_imu[0]
        augmented = observation.copy().astype(np.float32, copy=False)
        augmented[self.hammer_pose_idx] = predicted_imu[0]
        if self.imu_number > 1:
            augmented = np.concatenate([augmented, predicted_imu[1:].reshape(-1)])
        return augmented

    def _run_online_episode(self, epoch):
        self.agent.set_epoch(epoch)
        if (epoch - 1) % 2 == 0:
            self.agent.train()

        observation, _ = self.env.reset()
        observation = self._augment_observation(observation)
        action_queue = []
        episode_return = 0.0

        for step in range(self.config.experiment.horizon):
            self.agent.set_step(step)
            if not action_queue:
                self.key, action_key = jax.random.split(self.key)
                actions = self.policy.sample_actions(observations=observation, rng=action_key)
                actions = np.asarray(actions).reshape(-1, self.horizon_length, self.action_dim)[0]
                action_queue.extend(actions)

            action = self._denormalize_action(action_queue.pop(0))
            next_observation, reward, terminated, truncated, _ = self.env.step(action)
            next_observation = self._augment_observation(next_observation)
            done = bool(terminated or truncated)
            self.policy.replay_buffer.add_transition(
                {
                    "observations": observation,
                    "actions": action,
                    "rewards": reward,
                    "terminals": float(done),
                    "masks": float(not done),
                    "next_observations": next_observation,
                }
            )
            observation = next_observation
            episode_return += float(reward)
            self.steps += 1
        return episode_return

    @staticmethod
    def _denormalize_action(action):
        return np.clip((action + 1.0) * 0.65, 0.0, 1.3)
