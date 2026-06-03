import numpy as np
import torch


class FreeTrend:
    def __init__(self):
        self.data = []

    def __len__(self):
        return len(self.data)

    def len(self):
        return len(self.data)

    def get_training_data(self):
        inputs, targets, observations = zip(*self.data)
        return (
            torch.as_tensor(np.asarray(inputs), dtype=torch.float32),
            torch.as_tensor(np.asarray(targets), dtype=torch.float32),
            torch.as_tensor(np.asarray(observations), dtype=torch.float32),
        )

    def push(self, inputs, targets, observations):
        for model_input, target, observation in zip(inputs, targets, observations):
            self.data.append((model_input, target, observation))
