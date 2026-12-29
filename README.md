# Cooperative search and verification

Windows PowerShell from this folder. Installed in .venv using Python 3.12.10 and CPU wheels.
Use an awake laptop for continuous training. The worker requires no display. No power settings changed.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python visualize.py
python visualize.py models/20261228-212841/best_L1.zip 1
python evaluate.py models/20261228-212841/best_L1.zip 1
tensorboard --logdir logs
Get-Content logs/night.log -Tail 30 -Wait
```

Viewer starts paused. Space toggles play, R resets, 1 random, 2 deterministic policy,
L opens model picker, +/- adjust speed, G reveals debugging truth. Blue UAV and green dog
have diamond sensor boundaries. Red rings show contacts, green rings show verification.
Choose the checkpoint level on launch. A policy can run on any supported level.

## Run management

Original Windows launch on December 28 2026 at 21:28:41 local, launcher 29852, worker 22192

```powershell
Start-Process -FilePath .\.venv\Scripts\python.exe -ArgumentList '-u overnight_train.py' -WindowStyle Hidden -RedirectStandardOutput logs/night.log -RedirectStandardError logs/night.err -PassThru | select Id
```

For a fresh environment use Python 3.12 and
`uv pip install --python .venv\Scripts\python.exe -r requirements.txt --torch-backend cpu`.
Use requirements.txt for the corrected pins. The earlier requirements-lock.txt records the failed dependency combination only.
Initial torch 2.16 CPU failed importing _C on Windows (logs/smoke.txt, missing DLL identity unresolved).
Torch 2.6 CPU, SB3 2.7.1, Gymnasium 1.2.3 and SymPy 1.13.1 passed uv pip check.
Smoke output is logs/smoke2.txt. A spawn test exposed random removal of the dog's position
before drone selection. Reserving dog first fixed the error across 250 map seeds.

Stop the original run gracefully by creating logs/20261228-212841/STOP.
Wait for status.txt before starting a new process. Each invocation creates timestamped folders.
For example after stopping, use the latest level in metrics.csv.

```powershell
python overnight_train.py --resume models/20261228-212841/latest.zip --level 1 --hours 8
python overnight_train.py --steps 100000 --level 4 --seed 123 --hours 2
python report_run.py 20261228-212841
```

Each line starts a separate operation. Resume restores network, optimizer and step count,
with a new environment, reward schedule, curriculum history and best ranking. Choose a fresh seed for new runs.
Budget ends at the first of hours or optional additional steps rounded up to a rollout.
Initial assessment at 26,624 and again at 53,248 then continuous extended training in the same process.
The time cap includes imports and evaluations. Final saving and reporting can add time.
Latest and per-level best live under models/RUN, immutable snapshots under checkpoints/RUN.
CSV in logs/RUN and TensorBoard track validation and optimizer diagnostics respectively.
MORNING_REPORT.md updates on first evaluation, every tenth evaluation and exit.
Graphs are validation samples, including changes in map difficulty. Repeated test comparisons are descriptive.
Use evaluate.py for 30 additional comparisons (first 20 overlap report).
Power loss requires manual resume. Interrupted partial rollouts can count steps without an optimizer update.

## Model and simulator

Centralized SB3 PPO, separate categorical factors for simultaneous UAV and dog moves.
See config/training.yaml. One joint actor sees shared evidence. No MAPPO or independent PPO yet.
A third robot requires extending positions, sensors, collision rules, observation layout and action heads,
then retraining. Next step is a PettingZoo parallel adapter and separate actors with joint value training.

Rescue defaults to level 4, 10 by 10, two or three targets. Level 1 uses 5 by 5 open terrain,
level 2 adds obstacles on 7 by 7, level 3 introduces multiple survivors, level 5 uses
14 by 14 with distant targets. Maps sample walls and debris without replacement. BFS
restricts spawns to a large connected component. Walls block both, debris blocks dog.
Different altitudes permit co-location and swaps. Manhattan sensors ignore occlusion.
Initial scan is free. Dog verifies by occupying a target after a move. Episodes end at full verification
or truncate at 200 steps. SB3 resets automatically. Bare Gymnasium clients must reset on either flag.

Team return adds 20 per new detection, 50 per new verification, 100 on completion,
0.5 per newly mapped cell and charges 0.1 per tick. Each boundary attempt costs 5,
obstacle hit costs 10 instead. Otherwise idle ticks without new evidence cost another 0.2.
After three recent same-level validation scores below 20% success, training activates
2 times decrease in Manhattan distance to nearest previously known pending target, including negative
progress. This persists through promotions. CSV shaping records the coefficient before adjustment.
Evaluation always uses original reward. Advance at 8/10 validation successes. Best per level
uses success then verification then return. Ten fixed validation maps give noisy estimates.
BFS uses only known traversable cells to reach contacts or sensor frontiers.
Random uses uniform actions. Collisions exclude boundaries. Initial contacts contribute to detection
but earn no points. Deterministic actions can stall. Monitor entropy and value loss in TensorBoard.

## Inference boundary

deployment.policy_interface.Policy(path).decide(vector) returns UAV and dog integers
0 hold, 1 north, 2 south, 3 west, 4 east. Supply a synchronized shared snapshot using
Rescue.observe as encoder reference. First two entries are elapsed fraction and side/14,
then for each robot row/13, column/13, radius/(14+radius), four blocked flags in action order.
Three sorted contact slots encode valid, row/13, column/13, verified with zero padding.
Remaining fraction precedes two row-major 14 by 14 planes for occupancy (0 free, .5 debris,
1 building) and observed mask. Unknown and padding have zero mask.
Replace SharedMemory.publish with timestamped ROS 2 or radio updates, map ESP32 reports
into grid coordinates, and run inference on Pi or Jetson. A separate onboard controller
must validate freshness and feasibility before converting grid goals to PX4, ArduPilot
or dog navigation commands. No motors, dynamics, physical deployment or hardware testing.
## Live joint balance

Run `.\.venv\Scripts\python.exe live_balance.py` from the project root.
The first two seconds are stationary. The team then walks until second 10 and settles.
W toggles continuous walking over the timed demo, D pushes the drone, K nudges the dog,
Space pauses, R resets and Esc exits. The live demo waits for manual disturbances.

Run `.\.venv\Scripts\python.exe balance.py` to record 12 seconds including a drone
impulse at second 5. From the same directory run
`.venv\blender-4.2.3-windows-x64\blender.exe -b --factory-startup --python-exit-code 1 -P visualization/balance_blender.py`
to regenerate results/balance.blend and the preview. Open the blend and press Space.
The portable executable is local to this laptop. Substitute your Blender 4.2 executable elsewhere.

Pymunk steps at 240 Hz. Four hip/knee pairs track diagonal gait targets via bounded
motors. Differential thrust controls drone pitch and height with a 0.55 m trailing
offset and a 1.45 m altitude. Either robot can suspend walking. The shared hysteresis
thresholds are 0.16 to pause and 0.07 to resume for position errors in metres or
pitch errors in radians. The 30 fps Blender replay projects recorded planar motion
into 3D. The controller uses exact simulated state and flat ground. Roll, yaw,
lateral falls and real motor dynamics require independent validation. This demo
uses feedback control independently of the rescue PPO checkpoints.

