"""
omkar_model.py
Faithful re-implementation of Patil & Fatahi Valilai (2026) ASP encoding (model.lp)
as an exact lexicographic 0-1 integer program solved with HiGHS (scipy.optimize.milp).

Why: clingo is not available in this environment. Every rule of model.lp is mapped 1:1:
  Block 1  {select(S,W)}, {select_backup(B,W)}             -> binaries x[s,w], y[b,w]
  Block 2  eff_cap(S,W,0) if disrupted, else cap_primary     -> data
  Block 3  demand integrity constraint                        -> sum effcap*x + cap_b*y >= D
  Block 4  backup_needed(W) (capacity OR social shortfall)    -> sum y >= 1 if needed, y = 0 otherwise
  Block 5  social / environmental threshold constraints       -> linear >= constraints
  Block 6  #minimize CB@2 (higher priority), -SS@1            -> lexicographic: min backup unit-cost, then max social
  Block 7  symmetry breaking  (b_i must be chosen before b_j) -> y[b_{k+1},w] <= y[b_k,w]
Scenarios are independent in model.lp, so each scenario is solved separately (same optimum).
"""
import re, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

def parse_lp(text):
    g = lambda pat: {a: int(v) for a, v in re.findall(pat, text)}
    return dict(
        prim=sorted(re.findall(r'primary\((\w+)\)', text)),
        back=sorted(re.findall(r'backup\((\w+)\)', text)),
        scen=sorted(set(re.findall(r'scenario\((\w+)\)', text))),
        cap_p=g(r'cap_primary\((\w+),\s*(\d+)\)'), cap_b=g(r'cap_backup\((\w+),\s*(\d+)\)'),
        cost_p=g(r'cost_primary\((\w+),\s*(\d+)\)'), cost_b=g(r'cost_backup\((\w+),\s*(\d+)\)'),
        soc_p=g(r'soc_primary\((\w+),\s*(\d+)\)'), soc_b=g(r'soc_backup\((\w+),\s*(\d+)\)'),
        env_p=g(r'env_primary\((\w+),\s*(\d+)\)'), env_b=g(r'env_backup\((\w+),\s*(\d+)\)'),
        demand=int(re.search(r'demand\((\d+)\)', text).group(1)),
        soc_t=int(re.search(r'soc_threshold\((\d+)\)', text).group(1)),
        env_t=int(re.search(r'env_threshold\((\d+)\)', text).group(1)),
        disrupted=re.findall(r'disrupted\((\w+),\s*(\w+)\)', text))

def solve_scenario(d, disrupted_set, demand=None):
    """Solve model.lp for ONE scenario. Returns dict or None if UNSATISFIABLE."""
    D = d['demand'] if demand is None else demand
    P, B = d['prim'], d['back']; nP, nB = len(P), len(B); n = nP + nB
    eff = np.array([0 if s in disrupted_set else d['cap_p'][s] for s in P], float)
    capb = np.array([d['cap_b'][b] for b in B], float)
    socv = np.array([d['soc_p'][s] for s in P] + [d['soc_b'][b] for b in B], float)
    envv = np.array([d['env_p'][s] for s in P] + [d['env_b'][b] for b in B], float)
    costb = np.array([0.0]*nP + [d['cost_b'][b] for b in B])
    need = (eff.sum() < D) or (socv[:nP].sum() < d['soc_t'])          # backup_needed(W)
    A, lo, hi = [], [], []
    A.append(np.r_[eff, capb]); lo.append(D); hi.append(np.inf)          # Block 3
    A.append(socv); lo.append(d['soc_t']); hi.append(np.inf)             # Block 5
    A.append(envv); lo.append(d['env_t']); hi.append(np.inf)
    if need:
        A.append(np.r_[np.zeros(nP), np.ones(nB)]); lo.append(1); hi.append(np.inf)
    ub = np.ones(n)
    if not need: ub[nP:] = 0                                              # :- not backup_needed, select_backup
    for k in range(nB-1):                                                 # Block 7 (index order b01<b02<...)
        r = np.zeros(n); r[nP+k+1] = 1; r[nP+k] = -1; A.append(r); lo.append(-np.inf); hi.append(0)
    A = np.array(A); integ = np.ones(n)
    # Priority 2: minimise backup unit-cost sum
    r1 = milp(costb, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(0, ub))
    if r1.status != 0: return None
    best = round(r1.fun)
    # Priority 1: maximise social score subject to priority-2 optimum
    A2 = np.vstack([A, costb]); lo2 = lo + [-np.inf]; hi2 = hi + [best + 1e-6]
    r2 = milp(-socv, constraints=LinearConstraint(A2, lo2, hi2), integrality=integ, bounds=Bounds(0, ub))
    x = np.round(r2.x).astype(int)
    return dict(primaries=[P[i] for i in range(nP) if x[i]], backups=[B[j] for j in range(nB) if x[nP+j]],
                backup_needed=bool(need), obj_backup_cost=best, obj_soc=int(round(-r2.fun)),
                eff_primary_cap=float(eff.sum()))

def solve_instance(text, demand=None):
    d = parse_lp(text); out = {}
    for w in d['scen']:
        dis = {s for s, ww in d['disrupted'] if ww == w}
        out[w] = solve_scenario(d, dis, demand)
    return d, out
