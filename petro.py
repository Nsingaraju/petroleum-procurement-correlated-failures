"""
petro.py  -  Synthetic petroleum procurement dataset, correlated-failure scenario generator,
the proposed correlation-aware two-stage model (risk-neutral and CVaR), and a common
recourse/dispatch evaluator used to score every plan on identical scenarios.
Units: volumes in kbbl (thousand barrels), money in $k (thousand USD), time in weeks.
"""
import numpy as np, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from scipy.stats import norm

SEED = 2026
T = 4
CLUSTERS = [  # name, n suppliers, base delivered price $/bbl, cap range kbbl/wk
    ("C1 Arabian Gulf (Strait of Hormuz corridor)", 8, 74.0, (90, 170)),
    ("C2 Red Sea / Suez corridor",                  5, 76.0, (60, 130)),
    ("C3 North Sea",                                5, 80.0, (50, 110)),
    ("C4 West Africa",                              5, 78.0, (50, 120)),
    ("C5 US Gulf Coast",                            5, 79.0, (60, 130)),
    ("C6 Mediterranean / CPC pipeline",             4, 77.0, (40, 100)),
    ("C7 Domestic refineries (pipeline-fed)",       4, 83.0, (60, 140)),
    ("C8 ARA / Baltic product imports",             4, 81.0, (40, 100)),
]
BACKUP_TYPES = ["Spot cargo (Atlantic basin)", "Spot cargo (East of Suez)", "Strategic reserve release",
                "Product swap with marketer", "Rail/truck emergency supply", "Spot cargo (Med)"]

def make_dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    P = []
    sid = 1
    for ci, (cname, n, price, (lo, hi)) in enumerate(CLUSTERS):
        for _ in range(n):
            cap = int(rng.integers(lo, hi + 1))
            P.append(dict(id=f"p{sid:02d}", cluster=ci + 1, cluster_name=cname, cap=cap,
                          cost=round(price + rng.uniform(-2, 2), 2),
                          fixed=round(cap * T * rng.uniform(2.0, 3.5), 1),   # capacity reservation / contract fee $k
                          soc=int(rng.integers(30, 96)), env=int(rng.integers(25, 96)),
                          lead=int(rng.integers(1, 4))))
            sid += 1
    B = []
    for j in range(12):
        B.append(dict(id=f"b{j+1:02d}", type=BACKUP_TYPES[j % len(BACKUP_TYPES)],
                      cap=int(rng.integers(60, 201)), cost=round(rng.uniform(80, 88), 2),
                      soc=int(rng.integers(30, 96)), env=int(rng.integers(25, 96))))
    D = np.array([2300, 2450, 2550, 2400], float)
    par = dict(T=T, demand=D, lam=0.25, h=0.6, pi=250.0, R=1500.0, I0=1500.0, Imax=4000.0,
               p=0.10, sev_lo=0.4, sev_hi=1.0, beta=0.95, gamma=0.5, n_min=1,
               soc_t=int(0.35 * sum(s['soc'] for s in P)), env_t=int(0.35 * sum(s['env'] for s in P)))
    return P, B, par

def gen_scenarios(n_scen, rho, P, par, seed):
    """Eq.(1)-(3): X_s = sqrt(rho) Z + sqrt(1-rho) eps_s ; fail if X_s > Phi^-1(1-p).
    Common random numbers: same seed -> same Z, eps, severity, onset for every rho."""
    rng = np.random.default_rng(seed)
    nP = len(P)
    Z = rng.standard_normal(n_scen); E = rng.standard_normal((n_scen, nP))
    sev = rng.uniform(par['sev_lo'], par['sev_hi'], (n_scen, nP))
    onset = rng.integers(1, 3, n_scen)               # disruption becomes visible in week 1 or 2
    X = np.sqrt(rho) * Z[:, None] + np.sqrt(1 - rho) * E
    delta = (X > norm.ppf(1 - par['p'])).astype(int)
    return dict(delta=delta, sev=sev * delta, onset=onset, rho=rho)

def eff_cap(P, scen, w, T=T):
    """k_tilde[s,t] = k_s (1 - alpha_s delta_s) for t >= onset, k_s before onset."""
    k = np.array([s['cap'] for s in P], float)
    out = np.tile(k[:, None], (1, T))
    t0 = scen['onset'][w]
    out[:, t0 - 1:] = (k * (1 - scen['sev'][w]))[:, None]
    return out

def backup_first_week(scen, w):
    """Backups can be activated only after a disruption is visible; delivery from the following week.
    With no disruption, earliest delivery is week 2."""
    return int(scen['onset'][w]) + 1 if scen['delta'][w].any() else 2

# ----------------------------------------------------------------------------- model builder
class Builder:
    def __init__(s): s.r, s.c, s.v, s.lo, s.hi, s.nrow = [], [], [], [], [], 0
    def row(s, cols, vals, lo, hi):
        s.r += [s.nrow] * len(cols); s.c += list(cols); s.v += list(vals); s.lo.append(lo); s.hi.append(hi); s.nrow += 1
    def A(s, ncol): return coo_matrix((s.v, (s.r, s.c)), shape=(s.nrow, ncol)).tocsr()

def solve_two_stage(P, B, par, scen, idx=None, cvar=False, n_min=1, n_exact=None, x_fixed=None,
                    y_fixed=None, time_limit=300, gap=0.005):
    """Proposed model, Eqs.(4)-(11) (+ fixed contracting cost) and optional CVaR objective Eqs.(13)-(15).
    x_fixed : evaluate a given first-stage portfolio (recourse only).
    y_fixed : list (per scenario) of backup sets fixed in advance (used to score the ASP baseline)."""
    nP, nB, TT = len(P), len(B), par['T']
    W = list(range(scen['delta'].shape[0])) if idx is None else list(idx)
    nW = len(W); prob = 1.0 / nW
    D = par['demand']; lam, h, pi, R = par['lam'], par['h'], par['pi'], par['R']
    cs = np.array([s['cost'] for s in P]); fs = np.array([s['fixed'] for s in P])
    cb = np.array([b['cost'] for b in B]) * (1 + lam); kb = np.array([b['cap'] for b in B], float)
    # variable layout
    nx = nP; per = nP * TT + nB * TT + nB + TT + TT + 1      # q, qb, y, u, I, L(scenario cost)
    base = nx; ncol = nx + nW * per + (1 + nW if cvar else 0)
    def iq(w, s, t): return base + w * per + s * TT + t
    def iqb(w, b, t): return base + w * per + nP * TT + b * TT + t
    def iy(w, b): return base + w * per + nP * TT + nB * TT + b
    def iu(w, t): return base + w * per + nP * TT + nB * TT + nB + t
    def iI(w, t): return base + w * per + nP * TT + nB * TT + nB + TT + t
    def iL(w): return base + w * per + per - 1
    izeta = nx + nW * per; ieta = lambda w: izeta + 1 + w
    c = np.zeros(ncol); lb = np.zeros(ncol); ub = np.full(ncol, np.inf); integ = np.zeros(ncol)
    c[:nx] = fs; ub[:nx] = 1; integ[:nx] = 1
    if x_fixed is not None: lb[:nx] = ub[:nx] = np.asarray(x_fixed, float)
    Bd = Builder()
    for wi, w in enumerate(W):
        kt = eff_cap(P, scen, w, TT); tb = backup_first_week(scen, w)
        for b in range(nB):
            j = iy(wi, b); ub[j] = 1; integ[j] = 1
            if y_fixed is not None: lb[j] = ub[j] = 1.0 if B[b]['id'] in y_fixed[wi] else 0.0
        for t in range(TT):
            ub[iI(wi, t)] = par['Imax']
            for s in range(nP):                        # Eq.(6): q <= k_tilde x
                Bd.row([iq(wi, s, t), s], [1, -kt[s, t]], -np.inf, 0)
            for b in range(nB):                        # Eq.(7) + activation lag
                if t + 1 < tb: ub[iqb(wi, b, t)] = 0
                Bd.row([iqb(wi, b, t), iy(wi, b)], [1, -kb[b]], -np.inf, 0)
            # Eq.(5) inventory balance: I_t - I_{t-1} - sum q - sum qb - u = -D_t
            cols = [iI(wi, t)] + [iq(wi, s, t) for s in range(nP)] + [iqb(wi, b, t) for b in range(nB)] + [iu(wi, t)]
            vals = [1] + [-1] * nP + [-1] * nB + [-1]
            rhs = -D[t] + (par['I0'] if t == 0 else 0)
            if t > 0: cols.append(iI(wi, t - 1)); vals.append(-1)
            Bd.row(cols, vals, rhs, rhs)
        # scenario cost L_w (Eq.4 bracket)
        cols = [iL(wi)]; vals = [1]
        for t in range(TT):
            cols += [iq(wi, s, t) for s in range(nP)]; vals += list(-cs)
            cols += [iqb(wi, b, t) for b in range(nB)]; vals += list(-cb)
            cols += [iI(wi, t), iu(wi, t)]; vals += [-h, -pi]
        cols += [iy(wi, b) for b in range(nB)]; vals += [-R] * nB
        Bd.row(cols, vals, 0, 0)
        c[iL(wi)] = prob
        lb[iL(wi)] = -np.inf
        if cvar:
            Bd.row([ieta(wi), iL(wi), izeta], [1, -1, 1], 0, np.inf)
            c[ieta(wi)] = par['gamma'] * prob / (1 - par['beta'])
    if cvar: c[izeta] = par['gamma']; lb[izeta] = -np.inf
    if x_fixed is None:                                   # Eq.(9) diversification floor
        if n_exact is not None: Bd.row(list(range(nP)), [1] * nP, n_exact, n_exact)
        elif n_min > 1: Bd.row(list(range(nP)), [1] * nP, n_min, np.inf)
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(Bd.A(ncol), Bd.lo, Bd.hi), integrality=integ,
               bounds=Bounds(lb, ub), options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))
    rt = time.perf_counter() - t0
    if res.x is None: return dict(status=res.status, msg=res.message, runtime=rt)
    x = res.x
    out = dict(status=res.status, runtime=rt, obj=res.fun, x=np.round(x[:nx]).astype(int),
               fixed_cost=float(fs @ np.round(x[:nx])), scen=[])
    for wi, w in enumerate(W):
        q = np.array([[x[iq(wi, s, t)] for t in range(TT)] for s in range(nP)])
        qb = np.array([[x[iqb(wi, b, t)] for t in range(TT)] for b in range(nB)])
        y = np.round([x[iy(wi, b)] for b in range(nB)]).astype(int)
        u = np.array([x[iu(wi, t)] for t in range(TT)]); I = np.array([x[iI(wi, t)] for t in range(TT)])
        out['scen'].append(dict(
            L=x[iL(wi)], proc=float((cs[:, None] * q).sum()), backup_proc=float((cb[:, None] * qb).sum()),
            hold=float(h * I.sum()), short_cost=float(pi * u.sum()), recov=float(R * y.sum()),
            shortage=float(u.sum()), fill=float(1 - u.sum() / D.sum()), n_backup=int(y.sum()),
            backups=[B[b]['id'] for b in range(nB) if y[b]], short_weeks=int((u > 1e-6).sum())))
    return out
