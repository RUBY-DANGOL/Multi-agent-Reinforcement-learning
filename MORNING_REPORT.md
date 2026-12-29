# Rescue training | 20261228-212841

Started local time 20261228-212841. See logs/night.log for the original launch and PID.
finished after 41700.6s.
142261 environment steps in 41701 seconds including startup and evaluation, 3.4 steps/s.
Single CPU thread for Torch on Ryzen 5 7535HS. The 421-input Gymnasium simulator passed
API, spawn, connectivity, timeout, movement and reward tests. See README for setup and limitations.

## Level 2

Best validation result on ten maps at step 133120 was 70.0% success,
70.0% verification and 108.39 return.
Below are independent averages over the same 20 held-out seeds for each policy.
Completion excludes timeouts. Cost is steps per verification. Overlap is shared sensor cells per tick.

```
        success  detection  verification  coverage  collisions  overlap   steps  verified  drone_first   reward  completion    cost
Random     0.60        1.0          0.60     0.982        13.8    2.019  140.55      0.60         0.85 -198.715     100.917  234.25
BFS        1.00        1.0          1.00     0.826         0.0    2.596    6.55      1.00         0.65  175.630       6.550    6.55
PPO        0.75        1.0          0.75     0.884         9.9    2.276   73.65      0.75         0.95   22.545      31.533   98.20
```

PPO averaged 0.95 drone-exclusive initial discoveries per episode.
This measures scouting opportunities. A communication ablation is needed to establish learned cooperation.
Centralized PPO only. MAPPO deferred.

![Evaluation](results/20261228-212841/metrics.png)

```powershell
.\.venv\Scripts\python.exe visualize.py models/20261228-212841/best_L2.zip 2
.\.venv\Scripts\python.exe overnight_train.py --resume models/20261228-212841/latest.zip --level 2 --hours 8
```
