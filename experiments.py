import sys, json, time, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from petro import *
from omkar_model import solve_scenario

P, B, par = make_dataset()
nP = len(P); D = par['demand']
RHOS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
N_PLAN, N_TEST, SEED_PLAN, SEED_TEST = 60, 500, 101, 202
fs = np.array([p['fixed'] for p in P])

# ------------------------------------------------------------ Omkar ASP model on petroleum data
def omkar_dict(demand):
    return dict(prim=[p['id'] for p in P], back=[b['id'] for b in B],
                cap_p={p['id']: p['cap'] for p in P}, cap_b={b['id']: b['cap'] for b in B},
                cost_p={p['id']: int(round(p['cost'])) for p in P}, cost_b={b['id']: int(round(b['cost'])) for b in B},
                soc_p={p['id']: p['soc'] for p in P}, soc_b={b['id']: b['soc'] for b in B},
                env_p={p['id']: p['env'] for p in P}, env_b={b['id']: b['env'] for b in B},
                demand=demand, soc_t=par['soc_t'], env_t=par['env_t'])
OD = omkar_dict(int(D.max()))   # single-period model: demand point = peak weekly demand

def omkar_plan(scen):
    """Pre-disruption: solve on nominal state (no disruption) -> contracted primaries.
    After the disruption is observed: re-solve with disrupted(S,W) facts -> backup activations."""
    t0 = time.perf_counter(); nominal = solve_scenario(OD, set()); tn = time.perf_counter() - t0
    x = np.array([1 if p['id'] in nominal['primaries'] else 0 for p in P])
    ys, unsat, times = [], 0, []
    for w in range(scen['delta'].shape[0]):
        dis = {P[i]['id'] for i in np.where(scen['delta'][w])[0]}
        t0 = time.perf_counter(); r = solve_scenario(OD, dis); times.append(time.perf_counter() - t0)
        if r is None: unsat += 1; ys.append([b['id'] for b in B])   # UNSAT -> best effort: all backups
        else: ys.append(r['backups'])
    return x, ys, unsat, tn, float(np.mean(times))

def evaluate(x, scen, y_fixed=None, chunk=20):
    n = scen['delta'].shape[0]; S = []
    for a in range(0, n, chunk):
        idx = list(range(a, min(n, a + chunk)))
        yf = None if y_fixed is None else [y_fixed[i] for i in idx]
        r = solve_two_stage(P, B, par, scen, idx=idx, x_fixed=x, y_fixed=yf, gap=1e-7)
        S += r['scen']
    fixed = float(fs @ x)
    tot = np.array([fixed + s['L'] for s in S])
    q95 = np.quantile(tot, 0.95)
    return dict(
        n_suppliers=int(x.sum()), clusters=int(len({P[i]['cluster'] for i in np.where(x)[0]})),
        hormuz_share=float(sum(P[i]['cap'] for i in np.where(x)[0] if P[i]['cluster'] == 1) /
                           max(1, sum(P[i]['cap'] for i in np.where(x)[0]))),
        fixed=fixed, ETC=float(tot.mean()), CVaR95=float(tot[tot >= q95].mean()), P95=float(q95),
        proc=float(np.mean([s['proc'] for s in S])), backup_proc=float(np.mean([s['backup_proc'] for s in S])),
        hold=float(np.mean([s['hold'] for s in S])), short_cost=float(np.mean([s['short_cost'] for s in S])),
        recov=float(np.mean([s['recov'] for s in S])),
        fill=float(np.mean([s['fill'] for s in S])), min_fill=float(np.min([s['fill'] for s in S])),
        p_short=float(np.mean([s['shortage'] > 1e-3 for s in S])),
        E_short=float(np.mean([s['shortage'] for s in S])),
        short_weeks=float(np.mean([s['short_weeks'] for s in S])),
        n_backup=float(np.mean([s['n_backup'] for s in S])),
        _tot=tot.tolist(), _fill=[s['fill'] for s in S])

import os
STAGE = sys.argv[1]
RJ = f'./res_{STAGE}.json'
res = dict(meta=dict(RHOS=RHOS, N_PLAN=N_PLAN, N_TEST=N_TEST), E1={}, E2={}, E3={}, E4={}, plans={})
if STAGE == 'E1':
    # E1 correlation sweep
    plan_ind = solve_two_stage(P, B, par, gen_scenarios(N_PLAN, 0.0, P, par, SEED_PLAN))
    for rho in RHOS:
        sp = gen_scenarios(N_PLAN, rho, P, par, SEED_PLAN); st = gen_scenarios(N_TEST, rho, P, par, SEED_TEST)
        rn = solve_two_stage(P, B, par, sp); cv = solve_two_stage(P, B, par, sp, cvar=True)
        xo, yo, unsat, tn, ts = omkar_plan(st)
        row = {}
        row['ASP (Patil & Valilai)'] = evaluate(xo, st, yo); row['ASP (Patil & Valilai)'].update(unsat=unsat, plan_time=tn, react_time=ts)
        row['Proposed-IND (rho=0 planning)'] = evaluate(plan_ind['x'], st); row['Proposed-IND (rho=0 planning)']['plan_time'] = plan_ind['runtime']
        row['Proposed-RN'] = evaluate(rn['x'], st); row['Proposed-RN']['plan_time'] = rn['runtime']
        row['Proposed-CVaR'] = evaluate(cv['x'], st); row['Proposed-CVaR']['plan_time'] = cv['runtime']
        res['E1'][str(rho)] = row
        res['plans'][str(rho)] = dict(RN=rn['x'].tolist(), CVaR=cv['x'].tolist(), ASP=xo.tolist())
        print('rho', rho, {k: (round(v['ETC']/1e3, 1), round(v['CVaR95']/1e3, 1), round(v['fill']*100, 3), v['n_suppliers']) for k, v in row.items()}, flush=True)
    res['plans']['IND'] = plan_ind['x'].tolist()


if STAGE == 'E2':
    # E2 diversification threshold (Eq.12)
    nominal = solve_two_stage(P, B, par, dict(delta=np.zeros((1, nP), int), sev=np.zeros((1, nP)), onset=np.array([1]), rho=0))
    n_lean = int(nominal['x'].sum()); res['E2']['n_lean'] = n_lean
    NS = sorted(set([n_lean, 20, 24, 28, 32, 36, 40]))
    for rho in RHOS:
        sp = gen_scenarios(N_PLAN, rho, P, par, SEED_PLAN); st = gen_scenarios(N_TEST, rho, P, par, SEED_TEST)
        row = {}
        lean = evaluate(nominal['x'], st); row['lean'] = {k: v for k, v in lean.items() if not k.startswith('_')}
        for n in NS:
            pl = solve_two_stage(P, B, par, sp, n_exact=n)
            ev = evaluate(pl['x'], st); row[str(n)] = {k: v for k, v in ev.items() if not k.startswith('_')}
        res['E2'][str(rho)] = row
        print('E2 rho', rho, 'lean', round(row['lean']['ETC']/1e3, 1), {n: round(row[str(n)]['ETC']/1e3, 1) for n in NS}, flush=True)


if STAGE == 'E3':
    # E3 stress tiers (deterministic)
    e1 = json.load(open('./res_E1.json')); res['plans'] = e1['plans']
    def tier(fails, sev, onset=1):
        d = np.zeros((1, nP), int); s = np.zeros((1, nP))
        for i in fails: d[0, i] = 1; s[0, i] = sev
        return dict(delta=d, sev=s, onset=np.array([onset]), rho=None)
    idx_c = lambda c: [i for i, p in enumerate(P) if p['cluster'] == c]
    largest = int(np.argmax([p['cap'] for p in P]))
    rng = np.random.default_rng(7)
    partial = sorted(rng.choice(nP, 8, replace=False).tolist())
    TIERS = {
        'T1 Single largest supplier lost': tier([largest], 1.0),
        'T2 Partial multi-supplier (8 suppliers, 70% loss)': tier(partial, 0.7),
        'T3 Full cluster failure (Hormuz corridor)': tier(idx_c(1), 1.0),
        'T4 Compound corridor failure (Hormuz + Red Sea)': tier(idx_c(1) + idx_c(2), 1.0),
        'T5 Systemic shock (all suppliers, 60% loss)': tier(list(range(nP)), 0.6),
    }
    xo, _, _, _, _ = omkar_plan(gen_scenarios(1, 0, P, par, 1))
    plans = {'ASP (Patil & Valilai)': xo, 'Proposed-IND (rho=0 planning)': np.array(res['plans']['IND']),
             'Proposed-RN': np.array(res['plans']['0.6']['RN']), 'Proposed-CVaR': np.array(res['plans']['0.6']['CVaR'])}
    for tn, sc in TIERS.items():
        row = {}
        for pn, x in plans.items():
            yf = None
            if pn.startswith('ASP'):
                dis = {P[i]['id'] for i in np.where(sc['delta'][0])[0]}
                r = solve_scenario(OD, dis); yf = [[b['id'] for b in B]] if r is None else [r['backups']]
                unsat = r is None
            ev = evaluate(x, sc, yf); ev = {k: v for k, v in ev.items() if not k.startswith('_')}
            if pn.startswith('ASP'): ev['unsat'] = bool(unsat)
            row[pn] = ev
        res['E3'][tn] = row
        print(tn, {k: (round(v['ETC']/1e3, 1), round(v['fill']*100, 2), v['n_backup']) for k, v in row.items()}, flush=True)
    res['E3_meta'] = dict(largest=P[largest]['id'], partial=[P[i]['id'] for i in partial])


if STAGE == 'E4':
    # E4 runtime scalability
    for ns in [30, 60, 120, 240]:
        sp = gen_scenarios(ns, 0.6, P, par, SEED_PLAN)
        a = solve_two_stage(P, B, par, sp); b = solve_two_stage(P, B, par, sp, cvar=True)
        res['E4'][str(ns)] = dict(RN=a['runtime'], CVaR=b['runtime'], RN_n=int(a['x'].sum()))
        print('E4', ns, res['E4'][str(ns)], flush=True)


if STAGE == 'E5':
    # E5 sensitivity: reservation fee & shortage penalty (rho=0.6)
    st = gen_scenarios(N_TEST, 0.6, P, par, SEED_TEST); sp = gen_scenarios(N_PLAN, 0.6, P, par, SEED_PLAN)
    res['E5'] = {}
    base_fixed = [p['fixed'] for p in P]; base_pi = par['pi']
    for fee in [0.0, 0.5, 1.0, 1.5]:
        for pi in [100.0, 250.0, 500.0]:
            for i, p in enumerate(P): p['fixed'] = base_fixed[i] * fee
            fs[:] = [p['fixed'] for p in P]; par['pi'] = pi
            rn = solve_two_stage(P, B, par, sp)
            xo, yo, _, _, _ = omkar_plan(st)
            e_r = evaluate(rn['x'], st); e_o = evaluate(xo, st, yo)
            res['E5'][f'{fee}_{pi}'] = dict(fee=fee, pi=pi, RN_ETC=e_r['ETC'], ASP_ETC=e_o['ETC'], RN_fill=e_r['fill'],
                                           ASP_fill=e_o['fill'], RN_n=int(rn['x'].sum()), RN_CVaR=e_r['CVaR95'], ASP_CVaR=e_o['CVaR95'])
            print('E5', fee, pi, round(e_r['ETC']/1e3, 1), round(e_o['ETC']/1e3, 1), flush=True)
    for i, p in enumerate(P): p['fixed'] = base_fixed[i]
    par['pi'] = base_pi

json.dump(res, open(RJ, 'w'))
print('done', STAGE)
