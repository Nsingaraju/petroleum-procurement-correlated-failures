import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'.'); from petro import *
P,B,par=make_dataset(); nP=len(P)
E1=json.load(open('res_E1.json'))['E1']; E2=json.load(open('res_E2.json'))['E2']; E3=json.load(open('res_E3.json'))['E3']
E4=json.load(open('res_E4.json'))['E4']; E5=json.load(open('res_E5.json'))['E5']; E6=json.load(open('res_E6.json'))
nom=solve_two_stage(P,B,par,dict(delta=np.zeros((1,nP),int),sev=np.zeros((1,nP)),onset=np.array([1]),rho=0))
print('nominal obj', nom['obj'], 'n', nom['x'].sum())
json.dump(dict(nominal_obj=nom['obj'], n=int(nom['x'].sum())), open('nominal.json','w'))
RH=[0.0,0.2,0.4,0.6,0.8,0.95]; M=['ASP (Patil & Valilai)','Proposed-IND (rho=0 planning)','Proposed-RN','Proposed-CVaR']
LAB={M[0]:'ASP baseline (Patil & Valilai)',M[1]:'Proposed, independence planning',M[2]:'Proposed, risk-neutral',M[3]:'Proposed, CVaR'}
COL=['#257de0','#f47230','#00b894','#f2a600']; MK=['o','s','^','D']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e5e5e5','font.family':'DejaVu Sans'})
def line(metric, ylabel, fn, title, scale=1e3):
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for m,c,mk in zip(M,COL,MK):
        ax.plot(RH,[E1[str(r)][m][metric]/scale for r in RH],color=c,marker=mk,lw=2,ms=7,label=LAB[m])
    ax.set_xlabel('Failure correlation ρ'); ax.set_ylabel(ylabel); ax.set_title(title,loc='left',fontsize=11)
    ax.legend(frameon=False,fontsize=8.5); fig.tight_layout(); fig.savefig(fn,dpi=200); plt.close(fig)
line('ETC','Expected total cost ($M, 4 weeks)','fig1_etc.png','Expected total cost, 500 out-of-sample scenarios per ρ')
line('CVaR95','CVaR95 of total cost ($M)','fig2_cvar.png','Tail cost (mean of worst 5% of scenarios)')
# fig3 non-procurement components at rho 0.6
r=E1['0.6']; comps=[('fixed','Contract fees'),('backup_proc','Backup procurement'),('recov','Backup activation'),('hold','Inventory holding'),('short_cost','Shortage penalty')]
fig,ax=plt.subplots(figsize=(6.6,3.4)); base=np.zeros(4); cc=['#257de0','#f47230','#00b894','#f2a600','#ec4647']
for (k,lab),c in zip(comps,cc):
    v=np.array([r[m][k]/1e3 for m in M]); ax.barh(range(4),v,left=base,color=c,edgecolor='white',lw=2,label=lab,height=0.6); base+=v
for i,m in enumerate(M): ax.text(base[i]+0.4,i,'%.1f'%base[i],va='center',fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels([LAB[m] for m in M]); ax.invert_yaxis(); ax.set_xlabel('\\$M per 4-week horizon (primary procurement excluded)')
ax.set_title('Cost beyond primary procurement, ρ = 0.6',loc='left',fontsize=11); ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(0.4,-0.22)); fig.tight_layout(); fig.savefig('fig3_decomp.png',dpi=200); plt.close(fig)
# fig4 diversification
fig,ax=plt.subplots(figsize=(6.4,3.8)); ns=['19','24','28','32','36','40']; seq=['#cce3fd','#9dc8f7','#6aabf1','#257de0','#1757ac','#0e3d7e']
for rr,c in zip(RH,seq):
    ax.plot([int(n) for n in ns],[E2[str(rr)][n]['ETC']/1e3 for n in ns],color=c,marker='o',lw=2,label=f'ρ = {rr}')
ax.set_xlabel('Number of contracted primary suppliers (diversification level)'); ax.set_ylabel('Expected total cost ($M)')
ax.set_title('Out-of-sample cost by diversification level',loc='left',fontsize=11); ax.legend(frameon=False,fontsize=8,ncol=2); fig.tight_layout(); fig.savefig('fig4_div.png',dpi=200); plt.close(fig)
# fig5 stress tiers
T=list(E3.keys()); fig,ax=plt.subplots(figsize=(6.6,3.9)); w=0.2
for i,(m,c) in enumerate(zip(M,COL)):
    ax.bar(np.arange(len(T))+(i-1.5)*w,[(E3[t][m]['ETC']-nom['obj'])/1e3 for t in T],w,color=c,edgecolor='white',lw=1,label=LAB[m])
ax.set_xticks(range(len(T))); ax.set_xticklabels(['T1 single','T2 partial\nmulti','T3 Hormuz\ncluster','T4 Hormuz +\nRed Sea','T5 systemic\n60%'],fontsize=8.5)
ax.set_ylabel('Cost above undisrupted optimum (\\$M)'); ax.set_title('Stress tiers: plans fixed before the shock',loc='left',fontsize=11)
ax.legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig('fig5_tiers.png',dpi=200); plt.close(fig)
# fig6 cost of correlated failure: disruption cost above nominal
fig,ax=plt.subplots(figsize=(6.4,3.6))
for m,c,mk in zip(M,COL,MK):
    ax.plot(RH,[(E1[str(r)][m]['ETC']-nom['obj'])/1e3 for r in RH],color=c,marker=mk,lw=2,ms=7,label=LAB[m])
ax.set_xlabel('Failure correlation ρ'); ax.set_ylabel('Expected disruption cost ($M)'); ax.set_title('Expected cost above the undisrupted optimum ($%.1fM)'%(nom['obj']/1e3),loc='left',fontsize=11)
ax.legend(frameon=False,fontsize=8.5); fig.tight_layout(); fig.savefig('fig6_disruption.png',dpi=200); plt.close(fig)
