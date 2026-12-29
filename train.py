import time, sys, torch, yaml
from stable_baselines3 import PPO
from environment.disaster_env import Rescue
from evaluate import evaluate

torch.set_num_threads(1)


def create(e, seed, path):
    return PPO(
        "MlpPolicy",
        e,
        device="cpu",
        seed=seed,
        verbose=1,
        tensorboard_log=path,
        **yaml.safe_load(open("config/training.yaml")),
    )


if __name__ == "__main__":
    model = create(Rescue(1), 42, "logs/smoke")
    model.learn(6144)
    model.save("models/smoke")
    print(evaluate(model, 1))
