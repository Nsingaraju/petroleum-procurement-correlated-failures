# Correlation-aware petroleum procurement model

Code, data and results for the paper *Rethinking Supplier Selection Amidst Disruption with Agentic AI and Simulation*
(N. S. S. S. Singaraju, N. Bhatia, N. Luthuli, F. M. Soromtochukwu; mentor O. V. Patil; course instructor O. Fatahi Valilai;
Constructor University Bremen, 2026). Section 3.2 of the paper describes the model, Section 4 the experiments.

Requirements: Python 3.10+, numpy, scipy >= 1.9 (HiGHS via scipy.optimize.milp), openpyxl, matplotlib.
Run all scripts from this folder.

| File | Purpose |
|---|---|
| petro.py | Dataset generator (make_dataset), correlated failure generator Eqs.(1)-(3) (gen_scenarios), proposed two-stage model Eqs.(4)-(11) + CVaR Eqs.(13)-(15) (solve_two_stage). Also used as the common recourse evaluator (x_fixed / y_fixed). |
| omkar_model.py | Exact 0-1 lexicographic translation of Patil & Valilai's model.lp (used because clingo was unavailable). |
| validate_omkar.py | Reproduces all 27 backup-activation results of Patil & Valilai (needs their instance_*.lp and asp_results_paper.json in ../EAAI-main or edit paths). |
| experiments.py | `python experiments.py E1` (correlation sweep), `E2` (diversification / Eq.12), `E3` (stress tiers, needs E1), `E4` (runtime), `E5` (fee/penalty sensitivity). Writes res_E*.json. |
| e6.py | Robustness check of E2 with total failure (alpha = 1). |
| figs.py | Builds the figures from the result files. |
| export_dataset.py | Writes Petroleum_Synthetic_Dataset.xlsx and instance_petroleum.lp. |
| Petroleum_Synthetic_Dataset.xlsx | The synthetic dataset (suppliers, clusters, demand, parameters, all planning and test scenarios, stress tiers). |
| res_E1.json ... res_E6.json, nominal.json, validation_omkar.json | Result files behind every table and figure in Section 4 of the paper. |
| fig1_etc.png ... fig6_disruption.png | The figures used in the paper (made by figs.py). |
| instance_petroleum.lp | Petroleum instance in Patil & Valilai's format: `clingo model.lp instance_petroleum.lp --opt-mode=optN` runs their original encoding (w1=T1, w2=T2, w3=T3). |

Minimal use:
```python
from petro import *
P, B, par = make_dataset()
plan_s = gen_scenarios(60, 0.6, P, par, seed=101)      # planning scenarios at rho = 0.6
plan = solve_two_stage(P, B, par, plan_s, cvar=True)    # CVaR plan; cvar=False for risk-neutral
test_s = gen_scenarios(500, 0.6, P, par, seed=202)      # stress test before disruption
ev = solve_two_stage(P, B, par, test_s, x_fixed=plan['x'], gap=1e-7)
```
Units: kbbl, $k, weeks. Seeds: master 2026, planning 101, test 202.

Reproduce everything (from this folder):
```bash
pip install -r requirements.txt
python export_dataset.py                  # dataset + instance file
python experiments.py E1                  # then E2, E3 (needs E1), E4, E5
python e6.py                              # robustness check, alpha = 1
python figs.py                            # figures
python validate_omkar.py                  # needs Patil & Fatahi Valilai's repo in ../EAAI-main
```
The reference model and data: Patil & Fatahi Valilai (2026), https://doi.org/10.6084/m9.figshare.31305760 .
