import argparse, os, time, datetime, csv, traceback
from pathlib import Path

start = time.time()
from train import create, Rescue, PPO, evaluate
from stable_baselines3.common.callbacks import BaseCallback

parser = argparse.ArgumentParser()
parser.add_argument("--hours", type=float, default=8)
parser.add_argument("--steps", type=int)
parser.add_argument("--resume")
parser.add_argument("--level", type=int, default=1)
parser.add_argument("--seed", type=int, default=77)
args = parser.parse_args()
run = datetime.datetime.fromtimestamp(start).strftime("%Y%m%d-%H%M%S")
root = Path("logs") / run
root.mkdir()
for folder in ["models", "checkpoints", "results"]:
    (Path(folder) / run).mkdir()
print(run, os.getpid(), args)
env = Rescue(args.level)
model = (
    PPO.load(args.resume, env=env, device="cpu", tensorboard_log=str(root))
    if args.resume
    else create(env, args.seed, str(root))
)
base = model.num_timesteps
deadline = start + args.hours * 3600
best = {}
history = []
last = base


def save(name):
    p = Path(name + ".zip")
    model.save(p.with_suffix(".tmp.zip"))
    p.with_suffix(".tmp.zip").replace(p)


def assess():
    global last
    steps = model.num_timesteps
    level = env.level
    save(f"checkpoints/{run}/{steps}_L{level}")
    save(f"models/{run}/latest")
    stats = evaluate(model, level)
    score = tuple(stats[k] for k in ("success", "verification", "reward"))
    if level not in best or score > best[level]:
        best[level] = score
        save(f"models/{run}/best_L{level}")
    elapsed = time.time() - start
    fps = (steps - base) / elapsed
    row = dict(
        steps_total=steps,
        level=level,
        seconds=round(elapsed),
        fps=round(fps, 1),
        remaining=max(
            0,
            round(
                min(
                    deadline - time.time(),
                    (base + args.steps - steps) / fps if args.steps and fps else 1e10,
                )
            ),
        ),
        shaping=env.shaping,
        **stats,
    )
    print(row)
    with (root / "metrics.csv").open("a", newline="") as f:
        writer = csv.DictWriter(f, row)
        if not history:
            writer.writeheader()
        writer.writerow(row)
    history.append(row)
    last = steps
    if stats["success"] >= 0.8 and level < 5:
        env.level += 1
    elif len(history) >= 3 and all(
        r["level"] == level and r["success"] < 0.2 for r in history[-3:]
    ):
        env.shaping = 2.0
    if len(history) == 1 or len(history) % 10 == 0:
        report()


def report():
    try:
        from report_run import build

        build(run)
    except Exception:
        traceback.print_exc()


class Budget(BaseCallback):
    def _on_step(self):
        return time.time() < deadline and not (root / "STOP").exists()

    def _on_rollout_start(self):
        if self.num_timesteps - last >= 25000:
            assess()


status = "finished"
try:
    model.learn(
        args.steps or 1000000000,
        callback=Budget(),
        reset_num_timesteps=False,
        log_interval=5,
    )
except KeyboardInterrupt:
    status = "interrupted"
except Exception:
    status = "failed"
    traceback.print_exc()
finally:
    save(f"models/{run}/final")
    if model.num_timesteps != last:
        assess()
    (root / "status.txt").write_text(f"{status} after {time.time() - start:.1f}s")
    report()
