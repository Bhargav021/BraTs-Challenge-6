import json,sys,numpy as np,warnings; warnings.simplefilter('ignore')
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score
R=json.load(open(sys.argv[1])); A=list(R[0][2]); fold=np.array([r[1] for r in R]); n=len(R)
V={a:np.array([[[np.nan if v is None else v for v in r[2][a][g]] for g in REGIONS] for r in R],float) for a in A}
def dd(m): return {g:dict(zip(CKPT_METRICS,m[j])) for j,g in enumerate(REGIONS)}
def sc(X,i): d=dd(np.nanmean(X[i],0)); return checkpoint_score(d),rare_score(d)
bt=np.random.default_rng(0).integers(0,n,(500,n)); al=np.arange(n); b0=np.array([sc(V['P0'],i) for i in bt])
def show(nm,X,fa=None):
    p=sc(X,al); q=np.array([sc(X,i) for i in bt])-b0; d=np.nanmean(X,0)[:,1]
    print(f'{nm:16} ckpt {p[0]:.4f} rare {p[1]:.4f} diff {p[1]-sc(V["P0"],al)[1]:+.4f} [{np.percentile(q[:,1],2.5):+.4f}, {np.percentile(q[:,1],97.5):+.4f}]',dict(zip(REGIONS,np.round(d,3).tolist())),'FA',fa)
print('n',n,CKPT_METRICS)
for a in A: show(a,V[a],np.sum([r[2][a]['fa'] for r in R],0).tolist())
for c in ('ET','CC','ED'):   # cross-fitted one-tissue offset
    O=['P0']+[a for a in A if a.startswith('bias_'+c)]; X=V['P0'].copy(); pick=[]
    for k in range(5):
        tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k); b=max(O,key=lambda a:sc(V[a],tr)[1]); X[te]=V[b][te]; pick.append(b)
    show('xfit '+c,X); print('   picks',pick)
