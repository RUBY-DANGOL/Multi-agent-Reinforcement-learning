import sys, pygame as pg
from environment.disaster_env import Rescue
from deployment.policy_interface import Policy


def main(path=None, level=4, frames=None):
    pg.init()
    screen = pg.display.set_mode((1040, 720))
    pg.display.set_caption("FIELD RESPONSE   /   Search & verification")
    font = pg.font.SysFont("segoeui", 19)
    heading = pg.font.SysFont("segoeui", 28, bold=True)
    clock = pg.time.Clock()
    e = Rescue(level)
    policy = Policy(path) if path else None
    trained = bool(policy)
    running = truth = False
    speed = 5
    episode = 0
    reset = True
    blue, green = "#43afff", "#47e59d"

    def label(s, x, y, c="#dceafa", f=font):
        screen.blit(f.render(str(s), True, c), (x, y))

    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key == pg.K_SPACE:
                running = not running
            if key == pg.K_r:
                reset = True
            if key == pg.K_g:
                truth = not truth
            if key == pg.K_l:
                from tkinter.filedialog import askopenfilename

                file = askopenfilename(filetypes=[("PPO", "*.zip")])
                if file:
                    policy = Policy(file)
                    trained = reset = True
            if key in (pg.K_1, pg.K_2):
                trained = key == pg.K_2 and bool(policy)
                reset = running = True
            if event.unicode in ("+", "=", "-"):
                speed = max(1, min(60, speed + (-1 if event.unicode == "-" else 1)))
        if reset:
            episode += 1
            obs, _ = e.reset(seed=episode)
            trails = [[p] for p in e.pos]
            reset = False
        elif running:
            obs, _, done, timeout, _ = e.step(
                policy.decide(obs) if trained else e.action_space.sample()
            )
            for trail, p in zip(trails, e.pos):
                trail.append(p)
            reset = done or timeout
        screen.fill("#0b1521")
        size = 660 // e.n

        def center(p):
            return (30 + p[1] * size + size // 2, 30 + p[0] * size + size // 2)

        m = e.memory
        for i in range(e.n):
            for j in range(e.n):
                p = i, j
                box = pg.Rect(30 + j * size, 30 + i * size, size - 2, size - 2)
                color = "#314b60" if p in m.terrain else "#162735"
                if truth or p in m.terrain:
                    color = (
                        "#42454c"
                        if p in e.buildings
                        else "#ad6637"
                        if p in e.debris
                        else color
                    )
                pg.draw.rect(screen, color, box, border_radius=4)
                if p in m.contacts or (truth and p in e.targets):
                    pg.draw.circle(
                        screen,
                        green if p in m.verified else "#ff536a",
                        center(p),
                        size // 3,
                        4,
                    )
        for i, color in enumerate([blue, green]):
            x, y = center(e.pos[i])
            if e.pos[0] == e.pos[1]:
                x += (2 * i - 1) * 11
            r = size * e.radii[i]
            pg.draw.lines(
                screen, color, True, [(x - r, y), (x, y - r), (x + r, y), (x, y + r)], 1
            )
            if len(trails[i]) > 1:
                pg.draw.lines(
                    screen, color, False, list(map(center, trails[i][-24:])), 2
                )
            if not i:
                for dx in [-9, 9]:
                    for dy in [-9, 9]:
                        pg.draw.line(screen, color, (x, y), (x + dx, y + dy), 4)
                        pg.draw.circle(screen, color, (x + dx, y + dy), 6, 2)
            else:
                pg.draw.rect(screen, color, (x - 13, y - 6, 23, 12), 3, 3)
                pg.draw.circle(screen, color, (x + 12, y - 8), 5)
                for dx in [-11, -5, 3, 9]:
                    pg.draw.line(
                        screen, color, (x + dx, y + 5), (x + dx - 2, y + 13), 3
                    )
        label("RESCUE   /   L" + str(level), 720, 28, blue, heading)
        state = (
            "Verified"
            if m.verified == e.targets
            else "Timeout"
            if reset
            else "Active"
            if running
            else "Paused"
        )
        lines = [
            state + "   /   " + ("PPO" if trained else "Random"),
            f"Episode {episode}     Step {e.t}",
            f"Return   {e.total:.1f}",
            f"Detected   {len(m.contacts)}",
            f"Verified   {len(m.verified)}",
            f"Coverage   {len(m.terrain) / e.n**2:.0%}",
            f"Collisions   {e.hits}",
            f"Speed   {speed} Hz",
            "SPACE    Start / pause",
            "R    Reset      +/-    Speed",
            "L    Load checkpoint",
            "1    Random     2    PPO",
            "G    Ground truth " + ("ON" if truth else "OFF"),
        ]
        for i, s in enumerate(lines):
            label(s, 720, 92 + i * 44, green if i == 0 else "#dceafa")
        pg.display.flip()
        if frames:
            frames -= 1
            if not frames:
                pg.quit()
                return
        clock.tick(speed if running else 30)


if __name__ == "__main__":
    main(*sys.argv[1:2], level=int(sys.argv[2]) if len(sys.argv) > 2 else 4)
