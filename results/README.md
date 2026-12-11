# Test data and results

Evaluation output of all 28 policies (A0 heuristic + 27 trained runs) on the 48-condition test grid
(gravity {-1.62, -2.5, -3.71, -5.0} x wind {0, 5, 10, 15} x fuel budget {0.5, 0.75, 1.0}, 100 held-out episodes each).

- `v2/` — main results, with the gravity-scaled start push (`SCALE_START_PUSH = True`, branch `claude/project-thread-9ceiaa`).
- `v1/` — original environment (before the fix). Compare agents within a version only: the fix also changes the test episodes.

Each version holds:

- `eval/<run>.csv` — one row per test episode (4,800 per policy): condition, return, crashed, off_screen, safe_landing, damage, fuel_used, out_of_fuel, truncated (timeout), down_speed.
- `results/summary.csv` — IQM and stratified bootstrap 95% CI per agent and regime, for all / in-range / out-of-range conditions.
- `results/by_condition.csv` — per run and condition means.
- `results/fig1_safe_landing_damage.png`, `fig2_damage_vs_fuel.png`, `fig3_a3_lambda.png` — report figures.

Also:

- `KEY_TABLES.md` — the main tables, generated from the summary CSVs.
- `v2/extra_checks/` — no-thrust drift test and timeout breakdown (`claims_check`), and evaluation with the mean action (`deterministic_check`); scripts and their printed output.

The report is in `../report/FinalReport.pdf`.
