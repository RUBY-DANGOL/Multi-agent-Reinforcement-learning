from environment.disaster_env import Rescue
from environment.world import bfs
from gymnasium.utils.env_checker import check_env
import numpy as np


def test_api():
    check_env(Rescue(), skip_render_check=True)


def test_maps():
    for level in range(1, 6):
        e = Rescue(level)
        for seed in range(50):
            x, _ = e.reset(seed=seed)
            assert e.observation_space.contains(x)
            assert len(set(e.pos) | e.targets) == 2 + len(e.targets)
            assert (
                e.targets
                <= bfs(
                    e.pos[1],
                    {(i, j) for i in range(e.n) for j in range(e.n)}
                    - e.buildings
                    - e.debris,
                ).keys()
            )
            e.targets = e.memory.contacts.copy()
            assert np.array_equal(x, e.observe())


def test_timeout():
    e = Rescue(limit=2)
    e.reset(seed=1)
    e.step([0, 0])
    _, r, end, trunc, _ = e.step([0, 0])
    assert trunc and not end and np.isclose(r, -0.3)
