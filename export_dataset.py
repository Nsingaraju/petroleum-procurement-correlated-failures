import sys, numpy as np, openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from petro import *
P, B, par = make_dataset(); nP = len(P)
RHOS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
wb = openpyxl.Workbook()
H = Font(bold=True, color="FFFFFF"); F = PatternFill("solid", fgColor="1F3864")
def sheet(name, header, rows, widths=None):
    ws = wb.create_sheet(name); ws.append(header)
    for c in ws[1]: c.font = H; c.fill = F; c.alignment = Alignment(wrap_text=True, vertical='center')
    for r in rows: ws.append(r)
    for i, h in enumerate(header, 1): ws.column_dimensions[get_column_letter(i)].width = (widths or {}).get(i, max(12, min(42, len(str(h)) + 4)))
    ws.freeze_panes = 'A2'; return ws
ws = wb.active; ws.title = 'README'
txt = [
 "Synthetic petroleum procurement dataset with correlated supplier failures",
 "Companion data for Section 4 (Evaluation) of 'Rethinking Supplier Selection Amidst Disruption with Agentic AI and Simulation'.",
 f"Generator: petro.py (make_dataset, gen_scenarios). Master seed {SEED}; planning scenarios seed 101; test (stress-test) scenarios seed 202.",
 "Units: volumes in kbbl (thousand barrels), capacities in kbbl/week, prices in $/bbl (= $k per kbbl), fixed costs in $k, horizon 4 weeks.",
 "The data are fictional. They are calibrated to plausible orders of magnitude, not to any real company or market.",
 "",
 "Sheets:",
 " Primary_Suppliers  - 40 crude/product sources in 8 shared-exposure clusters (cluster = region / transport corridor / sub-tier source)",
 " Backup_Suppliers   - 12 contingency sources (spot cargoes, strategic reserve, swaps, emergency rail/truck); price premium lambda applies",
 " Clusters           - cluster definitions",
 " Demand             - weekly depot demand D_t",
 " Parameters         - cost, inventory, disruption and risk parameters (Eq. 1-15 notation)",
 " Scenarios_Plan     - failure events of the 60 planning scenarios for each correlation level rho (only failed suppliers listed)",
 " Scenarios_Test     - failure events of the 500 out-of-sample stress-test scenarios for each rho (only failed suppliers listed)",
 " Scenario_Summary   - per-scenario onset week and number of failed suppliers / capacity lost",
 " Stress_Tiers       - five deterministic stress cases T1-T5",
 "",
 "Failure model (Eq. 1-3): X_s = sqrt(rho)*Z + sqrt(1-rho)*eps_s ; supplier fails if X_s > Phi^-1(1-p) ; k~_s = k_s(1 - alpha_s) from the onset week.",
 "Common random numbers: scenario w uses the same Z, eps, severity and onset for every rho, so differences across rho come from correlation alone.",
 "Backups can deliver only from the week after a disruption becomes visible (week 2 if there is no disruption).",
]
for t in txt: ws.append([t])
ws['A1'].font = Font(bold=True, size=14); ws.column_dimensions['A'].width = 140
sheet('Primary_Suppliers', ['supplier_id', 'cluster', 'cluster_name', 'capacity_kbbl_per_week', 'unit_cost_usd_per_bbl',
      'fixed_contract_cost_k_usd', 'social_score', 'environmental_score', 'lead_time_weeks'],
      [[p['id'], p['cluster'], p['cluster_name'], p['cap'], p['cost'], p['fixed'], p['soc'], p['env'], p['lead']] for p in P], {3: 44})
sheet('Backup_Suppliers', ['backup_id', 'type', 'capacity_kbbl_per_week', 'base_unit_cost_usd_per_bbl', 'effective_cost_with_premium',
      'social_score', 'environmental_score'],
      [[b['id'], b['type'], b['cap'], b['cost'], round(b['cost'] * (1 + par['lam']), 2), b['soc'], b['env']] for b in B], {2: 30})
cl = {}
for p in P: cl.setdefault(p['cluster'], []).append(p)
sheet('Clusters', ['cluster', 'name', 'n_suppliers', 'total_capacity_kbbl_per_week', 'share_of_primary_capacity', 'avg_cost_usd_per_bbl'],
      [[c, v[0]['cluster_name'], len(v), sum(p['cap'] for p in v), round(sum(p['cap'] for p in v) / sum(p['cap'] for p in P), 3),
        round(np.mean([p['cost'] for p in v]), 2)] for c, v in cl.items()], {2: 44})
sheet('Demand', ['week', 'demand_kbbl'], [[t + 1, float(par['demand'][t])] for t in range(T)])
pr = [['T', par['T'], 'planning periods (weeks)'], ['lambda', par['lam'], 'backup price premium'],
      ['h', par['h'], 'holding cost $/bbl/week'], ['pi', par['pi'], 'shortage / lost-sales penalty $/bbl'],
      ['R', par['R'], 'recovery cost per activated backup ($k)'], ['I0', par['I0'], 'initial inventory (kbbl)'],
      ['Imax', par['Imax'], 'tank capacity (kbbl)'], ['p', par['p'], 'marginal failure probability per supplier over the horizon'],
      ['alpha range', f"U({par['sev_lo']}, {par['sev_hi']})", 'severity: share of capacity lost'],
      ['onset', 'week 1 or 2 (uniform)', 'week in which the disruption becomes visible'],
      ['rho grid', ', '.join(map(str, RHOS)), 'pairwise latent failure correlation'],
      ['beta', par['beta'], 'CVaR confidence level'], ['gamma', par['gamma'], 'CVaR weight'],
      ['soc_threshold', par['soc_t'], 'social threshold (only used by the ASP baseline)'],
      ['env_threshold', par['env_t'], 'environmental threshold (only used by the ASP baseline)'],
      ['ASP demand point', int(par['demand'].max()), 'peak weekly demand, used by the single-period ASP baseline']]
sheet('Parameters', ['parameter', 'value', 'meaning'], pr, {3: 60})
rows_p, rows_t, summ = [], [], []
k = np.array([p['cap'] for p in P])
for rho in RHOS:
    for setname, n, seed, rows in [('plan', 60, 101, rows_p), ('test', 500, 202, rows_t)]:
        sc = gen_scenarios(n, rho, P, par, seed)
        for w in range(n):
            f = np.where(sc['delta'][w])[0]
            for i in f: rows.append([rho, f"{setname}_{w+1:03d}", P[i]['id'], P[i]['cluster'], round(float(sc['sev'][w, i]), 3), int(sc['onset'][w])])
            summ.append([rho, setname, f"{setname}_{w+1:03d}", int(sc['onset'][w]), len(f),
                         round(float((k * sc['sev'][w]).sum()), 1), round(float((k * sc['sev'][w]).sum() / k.sum()), 4)])
hdr = ['rho', 'scenario_id', 'failed_supplier', 'cluster', 'severity_alpha', 'onset_week']
sheet('Scenarios_Plan', hdr, rows_p); sheet('Scenarios_Test', hdr, rows_t)
sheet('Scenario_Summary', ['rho', 'set', 'scenario_id', 'onset_week', 'n_failed', 'capacity_lost_kbbl_per_week', 'share_capacity_lost'], summ)
idx_c = lambda c: [p['id'] for p in P if p['cluster'] == c]
largest = P[int(np.argmax(k))]['id']
rng = np.random.default_rng(7); partial = [P[i]['id'] for i in sorted(rng.choice(nP, 8, replace=False).tolist())]
tiers = [['T1', 'Single largest supplier lost', largest, 1.0, 1], ['T2', 'Partial multi-supplier', ', '.join(partial), 0.7, 1],
         ['T3', 'Full cluster failure (Hormuz corridor)', ', '.join(idx_c(1)), 1.0, 1],
         ['T4', 'Compound corridor failure (Hormuz + Red Sea)', ', '.join(idx_c(1) + idx_c(2)), 1.0, 1],
         ['T5', 'Systemic shock', 'all 40 suppliers', 0.6, 1]]
sheet('Stress_Tiers', ['tier', 'description', 'failed_suppliers', 'severity', 'onset_week'], tiers, {2: 44, 3: 80})
wb.save('./Petroleum_Synthetic_Dataset.xlsx')
print(len(rows_p), len(rows_t))

# Instance file in Patil & Valilai's exact .lp format (runs with their unmodified model.lp in clingo)
L = ["%% Petroleum instance - 40 primary / 12 backup / 3 scenarios (w1=T1, w2=T2, w3=T3 stress tiers)",
     f"%% Generated by petro.py, seed {SEED}. Costs rounded to integer $/bbl (ASP needs integers).", ""]
L.append(" ".join(f"primary({p['id']})." for p in P)); L.append(" ".join(f"backup({b['id']})." for b in B))
L.append("scenario(w1). scenario(w2). scenario(w3)."); L.append(""); L.append(f"demand({int(par['demand'].max())}).")
L.append(f"soc_threshold({par['soc_t']})."); L.append(f"env_threshold({par['env_t']})."); L.append("")
for p in P: L.append(f"cap_primary({p['id']}, {p['cap']}). cost_primary({p['id']}, {int(round(p['cost']))}). soc_primary({p['id']}, {p['soc']}). env_primary({p['id']}, {p['env']}).")
for b in B: L.append(f"cap_backup({b['id']}, {b['cap']}). cost_backup({b['id']}, {int(round(b['cost']))}). soc_backup({b['id']}, {b['soc']}). env_backup({b['id']}, {b['env']}).")
L.append("")
for w, ids in [('w1', [largest]), ('w2', partial), ('w3', idx_c(1))]:
    for i in ids: L.append(f"disrupted({i}, {w}).")
open('./instance_petroleum.lp', 'w').write("\n".join(L) + "\n")
