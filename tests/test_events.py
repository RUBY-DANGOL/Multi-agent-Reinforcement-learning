from environment.disaster_env import Rescue
import numpy as np


def test_rewards():
    e = Rescue(1)
    e.reset(seed=2)
    e.pos = [(0, 0), (4, 4)]
    e.targets = {(4, 3)}
    e.memory.contacts.clear()
    before = len(e.memory.terrain)
    reward = e.step([1, 3])[1]
    assert np.isclose(
        reward, 70 + 100 - 5 - 0.1 + 0.5 * (len(e.memory.terrain) - before)
    )
    assert len(e.memory.verified) == 1


def test_air():
    e = Rescue(1)
    e.reset(seed=2)
    e.pos = [(1, 0), (1, 2)]
    e.debris = {(1, 1)}
    assert e.step([4, 3])[-1]["collisions"] == 1
    assert e.pos == [(1, 1), (1, 2)]
