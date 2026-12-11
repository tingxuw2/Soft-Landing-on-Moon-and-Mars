"""Verify prose claims. Usage: python facts.py CODE_DIR HANDOFF_DIR"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
import pandas as pd
import soft_landing as S

print("no-thrust drift, 200 episodes (seeds 0-199), no wind")
for scale in (False, True):
    S.SCALE_START_PUSH = scale
    for g in (-1.62, -3.71, -10.0):
        env, off, n = S.make_env(gravity=g), [], []
        for seed in range(200):
            env.reset(seed=seed); k = 0
            while True:
                *_, term, trunc, info = env.step(np.zeros(2, dtype=np.float32)); k += 1
                if term or trunc:
                    off.append(info["off_screen"]); n.append(k); break
        env.close()
        print(f"  start push scaled={scale} g={g}: off-screen {np.mean(off):.3f}, mean episode length {np.mean(n):.0f} steps")
H = Path(sys.argv[2])
for v in ("v1", "v2"):
    e = pd.concat(pd.read_csv(p) for p in (H / v / "eval").glob("*.csv"))
    e["grp"] = e.run.str.replace(r"_s\d$", "", regex=True)
    e["never_touched_timeout"] = e.truncated & e.down_speed.isna()
    g = e.groupby("grp")[["truncated", "never_touched_timeout"]].mean()
    print(v, "timeouts and timeouts that never touched down"); print(g.round(3).to_string())
    c = e.groupby(["run", "gravity", "wind_power", "budget"]).agg(d=("damage", "mean"), t=("truncated", "mean"), nt=("never_touched_timeout", "mean"), s=("safe_landing", "mean")).reset_index()
    c = c[(c.d <= 1.8) & c.run.str.startswith("A3")]
    print(v, "A3 run-conditions that met the limit"); print(c.assign(grp=c.run.str[:-3]).groupby("grp").agg(n=("d", "size"), timeout=("t", "mean"), never=("nt", "mean"), safe=("s", "mean")).round(3).to_string())
