from environment.disaster_env import Rescue
from environment.world import bfs
import numpy as np


def heuristic(e):
    m = e.memory
    actions = []
    for i, p in enumerate(m.positions):
        paths = bfs(
            p, {q for q, v in m.terrain.items() if v == 0 or (not i and v == 0.5)}
        )
        goal = next((q for q in paths if i and q in m.contacts - m.verified), None)
        if goal is None:
            from environment.world import footprint

            goal = next(
                (q for q in paths if footprint(q, e.radii[i], e.n) - m.terrain.keys()),
                p,
            )
        actions.append(paths[goal])
    return actions


def evaluate(policy, level, start=10000000, count=10):
    e = Rescue(level)
    rows = []
    for seed in range(start, start + count):
        obs, _ = e.reset(seed=seed)
        e.action_space.seed(seed)
        while True:
            if policy is None:
                a = e.action_space.sample()
            elif policy is heuristic:
                a = heuristic(e)
            else:
                a = policy.predict(obs, deterministic=True)[0]
            obs, _, done, timeout, info = e.step(a)
            if done or timeout:
                rows.append(info)
                break
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    times = [r["steps"] for r in rows if r["success"]]
    result["completion"] = float(np.mean(times)) if times else None
    result["cost"] = (
        result["steps"] / result["verified"] if result["verified"] else None
    )
    return result


if __name__ == "__main__":
    from stable_baselines3 import PPO
    import sys

    for policy in [None, heuristic, PPO.load(sys.argv[1], device="cpu")]:
        print(evaluate(policy, int(sys.argv[2]), 20000000, 30))
