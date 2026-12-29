from pathlib import Path
from evaluate import evaluate, heuristic
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys


def build(run):
    root = Path("logs") / run
    out = Path("results") / run
    data = pd.read_csv(root / "metrics.csv")
    last = data.iloc[-1]
    level = int(last.level)
    path = out / f"comparison_L{level}.csv"
    if path.exists():
        comp = pd.read_csv(path, index_col=0).iloc[:2].to_dict("index")
    else:
        comp = {
            name: evaluate(p, level, 20000000, 20)
            for name, p in [("Random", None), ("BFS", heuristic)]
        }
    from stable_baselines3 import PPO

    model = PPO.load(f"models/{run}/best_L{level}", device="cpu")
    comp["PPO"] = evaluate(model, level, 20000000, 20)
    table = pd.DataFrame(comp).T
    table.to_csv(path)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for ax, key in zip(
        axes.flat, ["reward", "success", "verification", "collisions", "coverage"]
    ):
        for l, g in data.groupby("level"):
            ax.plot(g.steps_total, g[key], ".-", label=f"L{l}")
        ax.set(xlabel="Training steps", ylabel=key)
        ax.legend()
    table[["success", "detection", "verification"]].plot.bar(ax=axes[2, 1], rot=0)
    fig.savefig(out / "metrics.png")
    plt.close(fig)
    status = root / "status.txt"
    best = (
        data[data.level == level]
        .sort_values(["success", "verification", "reward"])
        .iloc[-1]
    )
    report = f"""# Rescue training | {run}

Started local time {run}. See logs/night.log for the original launch and PID.
{status.read_text() if status.exists() else "In progress at last snapshot"}.
{last.steps_total:.0f} environment steps in {last.seconds:.0f} seconds including startup and evaluation, {last.fps} steps/s.
Single CPU thread for Torch on Ryzen 5 7535HS. The 421-input Gymnasium simulator passed
API, spawn, connectivity, timeout, movement and reward tests. See README for setup and limitations.

## Level {level}

Best validation result on ten maps at step {best.steps_total:.0f} was {best.success:.1%} success,
{best.verification:.1%} verification and {best.reward:.2f} return.
Below are independent averages over the same 20 held-out seeds for each policy.
Completion excludes timeouts. Cost is steps per verification. Overlap is shared sensor cells per tick.

```
{table.round(3).to_string()}
```

PPO averaged {table.loc["PPO", "drone_first"]:.2f} drone-exclusive initial discoveries per episode.
This measures scouting opportunities. A communication ablation is needed to establish learned cooperation.
Centralized PPO only. MAPPO deferred.

![Evaluation](results/{run}/metrics.png)

```powershell
.\\.venv\\Scripts\\python.exe visualize.py models/{run}/best_L{level}.zip {level}
.\\.venv\\Scripts\\python.exe overnight_train.py --resume models/{run}/latest.zip --level {level} --hours 8
```
"""
    temp = out / "report.md"
    temp.write_text(report)
    Path("MORNING_REPORT.tmp").write_text(report)
    Path("MORNING_REPORT.tmp").replace("MORNING_REPORT.md")


if __name__ == "__main__":
    build(sys.argv[1])
