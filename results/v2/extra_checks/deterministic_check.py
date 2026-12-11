import sys
sys.path.insert(0, sys.argv[1])
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
import torch
import soft_landing as S

ROOT = Path(sys.argv[1]) / "cs175_soft_landing_v2/runs"
CONDS = {"moon_nowind": dict(gravity=-1.62, wind_power=0.0, turbulence_power=0.0, budget=1.0),
         "mars_wind10": dict(gravity=-3.71, wind_power=10.0, turbulence_power=1.5, budget=1.0)}

def job(name):
    torch.set_num_threads(1)
    agent, _ = S.load_agent(ROOT / f"{name}.pt")
    std = agent.log_std.exp().detach().numpy()
    rows = []
    for c, cond in CONDS.items():
        for det in (False, True):
            d = S.evaluate_policy(agent, 100, [cond], det)
            rows.append(dict(run=name, cond=c, mode="mean" if det else "noisy", std_main=std[0], std_side=std[1],
                             safe=d.safe_landing.mean(), crash=d.crashed.mean(), off=d.off_screen.mean(),
                             D=d.damage.mean(), timeout=d.truncated.mean()))
    return rows

if __name__ == "__main__":
    names = sorted(p.stem for p in ROOT.glob("*.pt"))
    with Pool(8) as pool:
        t = pd.DataFrame([r for rs in pool.map(job, names, chunksize=1) for r in rs])
    t["grp"] = t.run.str.replace(r"_s\d$", "", regex=True)
    print(t.groupby("grp")[["std_main", "std_side"]].mean().round(2).to_string())
    print(t.groupby(["cond", "grp", "mode"])[["safe", "crash", "off", "D", "timeout"]].mean().round(3).to_string())
    print(t[t["mode"] == "mean"].groupby(["cond", "run"])[["safe", "crash", "D", "timeout"]].mean().round(2).to_string())
