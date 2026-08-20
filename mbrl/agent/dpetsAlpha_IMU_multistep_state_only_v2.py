import numpy as np
import torch
import torch.nn as nn

import mbrl.buffer as buffer_module
import mbrl.controller as controller_module
import mbrl.model as model_module
from .agent import Agent
from utils.utils import shuffle_rows


class DPETS(Agent):
    def __init__(self, config, env, logger):
        self.config = config
        self.env = env
        self.logger = logger
        self.device = config.device
        self.exp_epoch = 0
        self.max_loss = []
        self.min_loss = []
        self.avg_loss = []

        observation_dim = int(env.observation_space.shape[0])
        imu_idx = config.agent.get("imu_idx", list(range(26, 33)))
        self.imu_idx = np.asarray(imu_idx, dtype=int)
        if self.imu_idx.ndim != 1:
            raise ValueError(f"imu_idx must be one-dimensional, got {self.imu_idx.shape}.")
        if np.any(self.imu_idx < 0) or np.any(self.imu_idx >= observation_dim):
            raise ValueError(f"imu_idx {self.imu_idx.tolist()} is invalid for {observation_dim} observations.")

        imu_set = set(self.imu_idx.tolist())
        self.non_imu_idx = np.asarray(
            [idx for idx in range(observation_dim) if idx not in imu_set], dtype=int
        )
        self.non_imu_idx_torch = torch.as_tensor(
            self.non_imu_idx, device=self.device, dtype=torch.long
        )
        self.imu_dim = int(self.imu_idx.size)
        self.imu_number = int(config.experiment.imu_number)
        self.model_in_dim = int(self.non_imu_idx.size)
        self.model_out_dim = self.imu_dim * self.imu_number
        self.config.agent.MODEL_IN = self.model_in_dim
        self.config.agent.MODEL_OUT = self.model_out_dim

        model_class = model_module.get_item(config.agent.model)
        self.model = model_class(
            ensemble_size=config.agent.ensemble_size,
            in_features=self.model_in_dim,
            out_features=self.model_out_dim * 2,
            hidden_size=config.agent.dynamics_hidden_size,
            drop_prob=config.agent.dropout,
            device=self.device,
        ).to(self.device)
        self.dynamics_optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.agent.dynamics_lr,
            weight_decay=config.agent.dynamics_weight_decay,
        )
        self.dynamics_scheduler = torch.optim.lr_scheduler.StepLR(
            self.dynamics_optimizer, step_size=1, gamma=config.agent.dynamics_lr_gamma
        )
        if config.agent.dropout > 0:
            self.model.sample_new_mask(dropout_mask_nums=config.agent.dropout_mask_nums)
            self.model.select_mask(config.agent.num_particles)

        buffer_class = buffer_module.get_item("free_trend")
        self.dynamics_buffer = buffer_class()
        controller_class = controller_module.get_item(config.agent.controller)
        self.controller = controller_class(self, logger=logger)

    def save(self, filepath):
        torch.save(self.model.state_dict(), filepath)

    def set_epoch(self, epoch):
        self.exp_epoch = epoch

    def set_step(self, step):
        self.exp_step = step

    def train(self):
        if not self.dynamics_buffer.len():
            return

        model = self.model
        for parameter in model.parameters():
            parameter.requires_grad = True
        model.train()

        inputs, targets, observations = self.dynamics_buffer.get_training_data()
        model.fit_input_stats(observations.to(self.device))
        data_size = inputs.shape[0]
        ensemble_size = model.num_nets
        batch_size = min(int(self.config.agent.train_batch_size), data_size)
        indices = np.tile(np.arange(data_size), (ensemble_size, 1))

        for _ in range(self.config.agent.train_epoch):
            indices = shuffle_rows(indices)
            epoch_losses = []
            for start in range(0, data_size, batch_size):
                batch_indices = torch.as_tensor(
                    indices[:, start : start + batch_size], dtype=torch.long
                )
                batch_inputs = inputs[batch_indices].to(self.device)
                batch_targets = targets[batch_indices].to(self.device)
                model.select_mask(batch_inputs.shape[1])

                mean, log_variance = model(batch_inputs, ret_logvar=True)
                inverse_variance = torch.exp(-log_variance)
                prediction_loss = (mean - batch_targets) ** 2
                prediction_loss = prediction_loss * inverse_variance + log_variance
                prediction_loss += 30.0 / inverse_variance
                loss = prediction_loss.mean(-1).mean(-1).sum()
                loss += self.config.agent.dynamics_weight_decay_rate * model.compute_decays()

                self.dynamics_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=20, norm_type=2)
                self.dynamics_optimizer.step()
                epoch_losses.append(float(loss.item()))

            self.max_loss.append(max(epoch_losses))
            self.min_loss.append(min(epoch_losses))
            self.avg_loss.append(sum(epoch_losses) / len(epoch_losses))

        if self.exp_epoch in self.config.agent.lr_scheduler:
            self.dynamics_scheduler.step()
        model.select_mask(self.config.agent.num_particles)
        for parameter in model.parameters():
            parameter.requires_grad = False

    def add_data(self, states):
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2:
            raise ValueError(f"states must have shape (time, observation), got {states.shape}.")
        if states.shape[0] < self.imu_number:
            return

        sample_count = states.shape[0] - self.imu_number + 1
        observations = states[:sample_count, self.non_imu_idx].copy()
        inputs = self.env.preproc(observations)
        imu_values = states[:, self.imu_idx]
        targets = np.stack(
            [imu_values[start : start + self.imu_number] for start in range(sample_count)]
        )
        targets = targets.reshape(sample_count, self.model_out_dim).astype(np.float32, copy=False)
        self.dynamics_buffer.push(inputs, targets, observations)

    def predict_imu_seq_batch(
        self,
        observations,
        *,
        assume_nonimu=False,
        chunk_size=2048,
        open_dropout=False,
    ):
        values = np.asarray(observations, dtype=np.float32)
        single_observation = values.ndim == 1
        if single_observation:
            values = values[None, :]
        if values.ndim != 2:
            raise ValueError(f"observations must be one- or two-dimensional, got {values.shape}.")

        full_dim = int(self.env.observation_space.shape[0])
        if assume_nonimu or values.shape[1] == self.model_in_dim:
            non_imu_values = values
        elif values.shape[1] == full_dim:
            non_imu_values = values[:, self.non_imu_idx]
        else:
            raise ValueError(
                f"Expected {full_dim} full observations or {self.model_in_dim} non-IMU values, "
                f"got {values.shape[1]}."
            )

        predictions = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(non_imu_values), chunk_size):
                batch = torch.as_tensor(
                    non_imu_values[start : start + chunk_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                batch = self.env.preproc(batch)
                ensemble_batch = batch.unsqueeze(0).expand(self.model.num_nets, -1, -1).contiguous()
                self.model.select_mask(ensemble_batch.shape[1])
                mean, _ = self.model(ensemble_batch, open_dropout=open_dropout)
                predictions.append(mean.mean(dim=0).cpu().numpy())

        sequence = np.concatenate(predictions, axis=0)
        sequence = sequence.reshape(len(non_imu_values), self.imu_number, self.imu_dim)
        return sequence[0] if single_observation else sequence

    def predict_imu_batch(self, observations, *, step=0, **kwargs):
        if step < 0 or step >= self.imu_number:
            raise ValueError(f"step must be in [0, {self.imu_number - 1}], got {step}.")
        sequence = self.predict_imu_seq_batch(observations, **kwargs)
        return sequence[:, step, :] if sequence.ndim == 3 else sequence[step, :]
