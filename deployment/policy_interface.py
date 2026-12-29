from stable_baselines3 import PPO
import numpy as np


class Policy:
    def __init__(self, path):
        self.model = PPO.load(path, device="cpu")

    def decide(self, observation):
        vector = np.asarray(observation, dtype=np.float32)
        if vector.shape != (421,) or not np.all((0 <= vector) & (vector <= 1)):
            raise ValueError("Expected one normalized team observation")
        return tuple(map(int, self.model.predict(vector, deterministic=True)[0]))
