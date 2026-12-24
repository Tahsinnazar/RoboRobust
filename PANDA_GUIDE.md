# Panda Motion

Extract next to your existing panda_rl.py in D:\robosuite. Use the existing Python environment. Close the previous trainer before running another. Start in PowerShell from the project folder.

```powershell
Set-Location D:\robosuite
.\.venv\Scripts\python.exe panda_motion.py example --episodes 5
.\.venv\Scripts\python.exe panda_motion.py train --steps 5000
.\.venv\Scripts\python.exe panda_motion.py watch --episodes 10
.\.venv\Scripts\python.exe panda_motion.py eval --episodes 50
```

Run one command at a time. The example uses the supplied numeric weights only. Your own training starts separately. Raise --steps to 100000 to continue toward that total. Add --headless to train without graphics. Use --scratch consistently on train, watch and eval for a separate SAC baseline without demonstrations. Run panda_live_lite.py --steps 100000 only to continue your original panda_runs experiment with the lightweight viewer.

## What you see

Practice shows eight programmed attempts. Successful state/action pairs initialize the network, then SAC learns through the simulator with an auxiliary imitation loss. Validation measures the network alone on six fixed placements before reinforcement learning and every 5000 steps or at the target. The best checkpoint is chosen by validation success rate, keeping the earliest on ties. It can be the initial imitation policy. Watch and eval use a different seed range. Each phase restarts the score summary. Practice and test counters show the maximum available simulation steps. A lift ends the attempt early.

The observation uses simulator state including finger opening, contact, relative position and cube height. Wrist rotation is fixed. The new reward favors approaching, making contact and lifting, with small time and action-change costs and a ten-point success bonus. Compare success rates across trainers, since reward scales differ. A win requires grasping at least 5 cm above the reset position for five consecutive steps. Slightly negative height while settling is normal.

Space pauses. A/D orbit. W/S zoom. F cycles normal, double, fast and half speed. Fast draws fewer frames while retaining simulation steps. Q stops and saves training after initialization. During initial practice Q cancels setup. During playback Q exits. If the panel cannot allocate memory, the viewer can switch off. Press Ctrl+C once to save an initialized training run from the terminal. Native crashes or system-wide memory exhaustion may still lose unsaved progress.

## Files and testing

The guided and scratch folders under panda_motion_runs contain the latest resumable checkpoints, best.zip and CSV logs. The latest checkpoint is selected by current.txt. Resuming starts a fresh episode. Only load your own trusted training checkpoints. Keep both policy.zip and memory.pkl. Never run two trainers in the same run directory.

The included panda_example.npz contains actor weights from eight demonstration attempts, 650 supervised updates and 250 SAC environment steps. The 12 test placements in panda_example_results.csv used seeds 30000 through 30011. Results apply to this simulator and one run only. No vision or real-world accuracy is claimed. The example is inference-only. Tested with Python 3.12, PyTorch 2.10 CPU, robosuite 1.5.2, MuJoCo 3.9.0, SB3 2.9.2 and Gymnasium 1.2.3 on Linux. Native Windows window handling was not tested.
