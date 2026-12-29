from collections import deque

MOVES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
LEVELS = {
    1: (5, 0, 0),
    2: (7, 0.06, 0.04),
    3: (10, 0.04, 0.04),
    4: (10, 0.12, 0.10),
    5: (14, 0.17, 0.13),
}


def add(p, d):
    return p[0] + d[0], p[1] + d[1]


def bfs(start, allowed):
    paths = {start: 0}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for action, d in enumerate(MOVES[1:], 1):
            q = add(p, d)
            if q in allowed and q not in paths:
                paths[q] = paths[p] or action
                queue.append(q)
    return paths


def generate(rng, level):
    n, b, d = LEVELS[level]
    cells = [(i, j) for i in range(n) for j in range(n)]
    while True:
        rng.shuffle(cells)
        k, m = round(b * n * n), round((b + d) * n * n)
        ground = set(cells[m:])
        dog = cells[m]
        component = list(bfs(dog, ground))
        if len(component) >= 0.85 * len(ground):
            break
    rng.shuffle(component)
    count = 1 if level < 3 else int(rng.integers(2, 4))
    component.remove(dog)
    drone = component.pop()
    if level == 5:
        component.sort(key=lambda p: distance(dog, p), reverse=True)
    return n, set(cells[:k]), set(cells[k:m]), [drone, dog], set(component[:count])


def distance(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def footprint(p, r, n):
    return {
        (i, j)
        for i in range(max(0, p[0] - r), min(n, p[0] + r + 1))
        for j in range(max(0, p[1] - r), min(n, p[1] + r + 1))
        if distance(p, (i, j)) <= r
    }
