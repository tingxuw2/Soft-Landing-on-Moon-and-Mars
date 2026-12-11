# Finishing the experiment on a local Windows PC (instructions for Claude Code)

Repo: https://github.com/tingxuw2/Soft-Landing-on-Moon-and-Mars
Machine: Windows 11, AMD Ryzen 7 7700X (8 physical cores), 32 GB RAM. The GPU is not used (small networks, CPU-bound simulator).

## Context

`soft_landing.py` trains and evaluates landing agents for a CS 175 project: A1 PPO, A2 PPO + penalty (w = 1), and A3 PPO-Lagrangian (d = 1.8). Each is trained as a Moon, windy-Mars and generalist policy, with 3 seeds of 2M steps each, for 27 runs. Then every policy, plus the A0 heuristic, is tested on 48 conditions × 100 episodes.

Training ran on Colab and saved its runs to Google Drive. The user has downloaded that folder (`cs175_soft_landing`) as a zip. About 19–21 of the 27 runs are already finished. **Your job is to finish the remaining runs, evaluate everything, and produce the summary, figures and videos.** Every command is resumable: finished runs and evaluations are skipped.

## Rules

- Do **not** edit `soft_landing.py` or change any setting: steps, seeds, `--w`, `--cost_limit`, the evaluation mode. The finished runs must stay comparable with the new ones.
- Do **not** delete or overwrite anything in `cs175_soft_landing\runs\`.
- Do **not** commit or push run data, results or videos to git.
- Run the long commands in the foreground of a normal terminal and let them finish. They use multiprocessing, which on Windows must be started from the script, not from an interactive Python session.
- If a step fails, show the user the exact error and what you tried. Don't work around it by changing the experiment.

## Steps

### 1. Get the code

```powershell
git clone https://github.com/tingxuw2/Soft-Landing-on-Moon-and-Mars.git
cd Soft-Landing-on-Moon-and-Mars
```

### 2. Python environment

Python 3.11 or 3.12 is preferred; check with `py --list`. Then:

```powershell
py -3.12 -m venv lander        # or -3.11
lander\Scripts\activate
python -m pip install --upgrade pip
pip install torch pandas matplotlib swig "gymnasium[box2d]" imageio imageio-ffmpeg
python -c "import gymnasium as gym, torch; e = gym.make('LunarLanderContinuous-v3'); e.reset(seed=0); print('ok', gym.__version__, torch.__version__)"
```

If the Box2D build fails, the usual fix is "Microsoft C++ Build Tools" (workload: Desktop development with C++). Tell the user it is needed, then retry the pip line. `pip install torch` gives the CPU build, which is what is needed.

### 3. Put the run data in place

Unzip the user's Drive download (they will give you the zip path) so that this layout results:

```
Soft-Landing-on-Moon-and-Mars\cs175_soft_landing\runs\A1_windy_mars_s0.pt
Soft-Landing-on-Moon-and-Mars\cs175_soft_landing\runs\A1_windy_mars_s0_log.csv
...
```

Drive zips sometimes nest the folder one level deeper (`cs175_soft_landing\cs175_soft_landing\runs`), or split large downloads into several zips. Fix the layout so `runs` sits directly under `cs175_soft_landing`. Delete any `*.tmp.pt` or `*.tmp_log.csv` files: they are half-written runs from the stopped Colab session, and `train` redoes those runs. Then report how many finished runs there are:

```powershell
(Get-ChildItem cs175_soft_landing\runs\*.pt | Where-Object { $_.Name -notlike '*.tmp.pt' }).Count
```

### 4. Finish training (~10 minutes)

```powershell
python soft_landing.py train --out cs175_soft_landing --workers 8
```

The first line says how many runs are left. When it finishes there must be exactly these 27 runs in `runs\` (each `.pt` with its `_log.csv`):

```
A1_moon_s{0,1,2}      A1_windy_mars_s{0,1,2}      A1_generalist_s{0,1,2}
A2w1_moon_s{0,1,2}    A2w1_windy_mars_s{0,1,2}    A2w1_generalist_s{0,1,2}
A3_moon_s{0,1,2}      A3_windy_mars_s{0,1,2}      A3_generalist_s{0,1,2}
```

### 5. Evaluate (~10–15 minutes)

```powershell
python soft_landing.py evaluate --out cs175_soft_landing --workers 8
```

Check: `cs175_soft_landing\eval\` holds 28 CSVs (A0 plus the 27 runs). Any already there from the Colab preview are skipped.

### 6. Summarize

```powershell
python soft_landing.py summarize --out cs175_soft_landing
```

This writes `cs175_soft_landing\results\summary.csv`, `by_condition.csv`, `fig1_safe_landing_damage.png`, `fig2_damage_vs_fuel.png` and `fig3_a3_lambda.png`. Open the three PNGs and check that they render and the bars have error bars.

### 7. Landing videos (~2 minutes)

```powershell
python soft_landing.py video --out cs175_soft_landing --run A3_windy_mars_s0
python soft_landing.py video --out cs175_soft_landing --run A2w1_windy_mars_s0
python soft_landing.py video --out cs175_soft_landing --run A1_windy_mars_s0
python soft_landing.py video --out cs175_soft_landing --run A0
python soft_landing.py video --out cs175_soft_landing --run A3_moon_s0 --gravity -1.62 --wind 0
python soft_landing.py video --out cs175_soft_landing --run A3_generalist_s0
```

Each prints one outcome line per episode (SAFE / crash / timeout / landed, with D and fuel).

### 8. Report back to the user

Show:
1. The `conditions == "all"` rows of `summary.csv`: agent, regime, seeds, then IQM with 95% CI for safe_landing, crash, damage, fuel_used, timeout and meets_limit.
2. The same rows for `out_of_range` (gravity −5 or wind 15).
3. From `by_condition.csv`, the mean `crash` and `off_screen` per agent and regime at gravity −1.62 (the Moon-drift check).
4. The outcome lines from the videos.
5. Where the `results` and `videos` folders are, so the user can upload them to Google Drive (`MyDrive/cs175_soft_landing`, UCI account).
