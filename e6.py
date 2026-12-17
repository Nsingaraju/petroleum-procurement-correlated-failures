import sys, json, numpy as np
sys.argv=['x','E6']
exec(open('experiments.py').read().split("import os\nSTAGE")[0])
par['sev_lo']=par['sev_hi']=1.0
nominal = solve_two_stage(P, B, par, dict(delta=np.zeros((1, nP), int), sev=np.zeros((1, nP)), onset=np.array([1]), rho=0))
out={}
for rho in [0.0,0.6,0.95]:
    sp=gen_scenarios(N_PLAN,rho,P,par,SEED_PLAN); st=gen_scenarios(N_TEST,rho,P,par,SEED_TEST)
    row={'lean':{k:v for k,v in evaluate(nominal['x'],st).items() if not k.startswith('_')}}
    for n in [24,32,40]:
        pl=solve_two_stage(P,B,par,sp,n_exact=n); row[str(n)]={k:v for k,v in evaluate(pl['x'],st).items() if not k.startswith('_')}
    out[str(rho)]=row; print(rho,{k:(round(v['ETC']/1e3,1),round(v['E_short'],1)) for k,v in row.items()},flush=True)
json.dump(out,open('res_E6.json','w'))
