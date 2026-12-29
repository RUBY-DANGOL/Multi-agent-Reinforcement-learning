import numpy as np
import gymnasium as gym
from .world import MOVES, generate, footprint, add, distance
from .communication import SharedMemory


class Rescue(gym.Env):
    def __init__(self, level=4, radii=(3, 1), limit=200):
        self.level, self.radii, self.limit = level, radii, limit
        self.action_space = gym.spaces.MultiDiscrete([5, 5])
        self.observation_space = gym.spaces.Box(0.0, 1.0, (421,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n, self.buildings, self.debris, self.pos, self.targets = generate(
            self.np_random, self.level
        )
        self.memory = SharedMemory()
        self.grid = np.zeros((2, 14, 14), np.float32)
        self.t = self.total = self.hits = self.overlap = self.assists = 0
        self.scan()
        return self.observe(), {}

    def scan(self):
        areas = [footprint(p, r, self.n) for p, r in zip(self.pos, self.radii)]
        seen = areas[0] | areas[1]
        terrain = {}
        for p in seen - self.memory.terrain.keys():
            code = 1 if p in self.buildings else 0.5 if p in self.debris else 0
            terrain[p] = code
            self.grid[:, p[0], p[1]] = code, 1
        self.overlap += len(areas[0] & areas[1])
        self.assists += len(
            (areas[0] - areas[1]) & (self.targets - self.memory.contacts)
        )
        self.memory.publish(self.pos, terrain, seen & self.targets)
        return len(terrain)

    def observe(self):
        data = [self.t / self.limit, self.n / 14]
        for i, p in enumerate(self.pos):
            data.extend([p[0] / 13, p[1] / 13, self.radii[i] / (14 + self.radii[i])])
            data.extend(
                float(self.memory.terrain.get(add(p, d), 1) > (0.5 if i == 0 else 0))
                for d in MOVES[1:]
            )
        for p in sorted(self.memory.contacts):
            data.extend([1, p[0] / 13, p[1] / 13, int(p in self.memory.verified)])
        data.extend([0] * (28 - len(data)))
        data.append(1 - self.t / self.limit)
        return np.concatenate((np.array(data, np.float32), self.grid.ravel()))

    def step(self, action):
        self.t += 1
        invalid = collisions = 0
        pending = self.memory.contacts - self.memory.verified
        old = self.pos[1]
        for i, a in enumerate(action):
            q = add(self.pos[i], MOVES[a])
            if min(q) < 0 or max(q) >= self.n:
                invalid += 1
            elif q in self.buildings or (i and q in self.debris):
                collisions += 1
            else:
                self.pos[i] = q
        self.hits += collisions
        before = len(self.memory.contacts)
        fresh = self.scan()
        found = len(self.memory.contacts) - before
        verified = int(self.pos[1] in self.targets - self.memory.verified)
        if verified:
            self.memory.verified.add(self.pos[1])
        done = self.memory.verified == self.targets
        progress = 0
        if pending:
            nearest = lambda p: min(distance(p, q) for q in pending)
            progress = nearest(old) - nearest(self.pos[1])
        reward = (
            20 * found
            + 50 * verified
            + 100 * done
            + 0.5 * fresh
            - 0.1
            - 5 * invalid
            - 10 * collisions
            - 0.2 * (not (fresh or found or verified or invalid or collisions))
            + self.shaping * progress
        )
        self.total += reward
        return (
            self.observe(),
            float(reward),
            done,
            self.t >= self.limit and not done,
            dict(
                success=int(done),
                detection=len(self.memory.contacts) / len(self.targets),
                verification=len(self.memory.verified) / len(self.targets),
                coverage=len(self.memory.terrain) / self.n**2,
                collisions=self.hits,
                overlap=self.overlap / self.t,
                steps=self.t,
                verified=len(self.memory.verified),
                drone_first=self.assists,
                reward=self.total,
            ),
        )

    shaping = 0.0
