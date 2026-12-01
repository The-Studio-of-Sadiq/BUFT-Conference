# AMR Garment Sewing Simulation & Uncertainty-Aware Dispatching Suite

Complete, reproducible Python software package accompanying the manuscript:
**Predictive Material Replenishment for Autonomous Mobile Robots in High-Mix Garment Sewing Lines**.

## Package Structure (Appendix D Mapping)

| File | Purpose |
| --- | --- |
| `config.py` | Fixed simulation parameters (Table 22), garment styles (Table 7), mix levels (Table 8), features (Table 10), and 12 scenarios (Table 11). |
| `sim.py` | Discrete-event simulator, exogenous common-random-number (CRN) streams, and dispatching policies (`M1` Kanban, `M2` Reactive, `M3` TTS, `M4a`/`M4b`/`M4c` ML risk, `null`). |
| `ml_train.py` | Shift state logging, Monte-Carlo roll-out labelling (Algorithm 2), Random Forest training, isotonic calibration, logistic baseline, and `results/ml_results.json`. |
| `ml_strat.py` | Held-out evaluation stratified by product mix and delay probability plus out-of-range stress test (`p_d = 0.40`), producing `results/ml_strat.json`. |
| `run_eval.py` | Grid tuning on seeds `1000–1003`, 12-scenario evaluation (`seeds 0–29`), and trade-off sweep (`seeds 100–119`), producing `results/eval_results.json`. |
| `stats2.py` | Paired differences, 95% t-CIs, Wilcoxon signed-rank tests, Holm correction across 12 scenarios, and Cohen's $d_z$, producing `results/stats2.json`. |
| `vv.py` | Sargent verification checks (piece conservation, null-policy identity, unlimited-fleet starvation, analytical vs simulated AMR utilization), producing `results/vv_results.json`. |
| `fig_static.py` | Generates `figures/fig_01.png` (sewing floor layout). |
| `fig_pipeline.py` | Generates `figures/fig_02.png` (study pipeline). |
| `fig_results.py` | Generates `figures/fig_03.png` through `figures/fig_07.png` from JSON results. |
| `run_all.py` | End-to-end pipeline runner (`vv` -> `ml_train` -> `ml_strat` -> `run_eval` -> `stats2` -> figures). |
| `tests/` | Automated `pytest` verification suite covering simulator invariants, CRN parity, ML calibration, statistics, and end-to-end smoke checks. |

## Quick Start

```powershell
cd "E:\Research\Project E\software"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe run_all.py
```

Individual modules can also be run standalone:

```powershell
.\.venv\Scripts\python.exe vv.py
.\.venv\Scripts\python.exe ml_train.py
.\.venv\Scripts\python.exe ml_strat.py
.\.venv\Scripts\python.exe run_eval.py
.\.venv\Scripts\python.exe stats2.py
.\.venv\Scripts\python.exe fig_static.py
.\.venv\Scripts\python.exe fig_pipeline.py
.\.venv\Scripts\python.exe fig_results.py
```
