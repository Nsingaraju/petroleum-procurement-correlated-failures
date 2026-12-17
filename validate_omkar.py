import json, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omkar_model import solve_instance
ref = json.load(open('../EAAI-main/asp_results_paper.json'))
rows = []; ok = True
for r in ref:
    txt = open(f"../EAAI-main/instance_{r['scale']}.lp").read()
    d, out = solve_instance(txt, r['demand'])
    for w in ['w1','w2','w3']:
        mine = len(out[w]['backups']); theirs = r['scenarios'][w]['asp_backups_max']
        np_ = len(out[w]['primaries'])
        match = mine == theirs; ok &= match
        rows.append((r['scale'], r['demand'], w, theirs, mine, np_, match))
        print(r['scale'], r['demand'], w, 'paper_bk', theirs, 'reimpl_bk', mine, 'prim', np_, 'MATCH' if match else 'DIFF')
print('ALL MATCH' if ok else 'MISMATCH')
json.dump(rows, open('./validation_omkar.json','w'))
