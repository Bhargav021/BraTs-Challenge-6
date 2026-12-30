"""Plain ED +1.5 offset (no condition) against the expected-Dice cut, patient by patient, strict scorer. Only patients whose post map changes are rescored; the rest keep P0 values from strict.npz."""
import sys,numpy as np,warnings; warnings.simplefilter('ignore')
from texture import L
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; B.apply_recipe('b0'); s=np.load(O+'strict.npz'); V0,F0=s['V'],s['FA']; n=len(L); K=np.array([k for k,_ in L]); V=V0[:,0].copy(); FA=F0[:,0].copy(); gate=np.zeros(n,bool); ch=np.zeros(n,bool); E=np.zeros(n)
for j,(k,c) in enumerate(L):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); lp=np.log(np.clip(p,1e-6,None)); raw=z['raw']; ix=z['ix'].astype(np.int64); shp=tuple(int(v) for v in z['shape']); E[j]=(z['gt']==4).sum(); gate[j]=(z['post']==4).any()
    q=lp[1:].copy(); q[3]+=1.5; new=np.where(raw>0,q.argmax(0)+1,0).astype(np.uint8)
    if (new==raw).all(): continue
    full=lambda v:(lambda a:(a.__setitem__(ix,v),a.reshape(shp))[1])(np.zeros(int(np.prod(shp)),np.uint8)); G=full(z['gt']); N=full(new); nz=np.argwhere((G>0)|(N>0)); bx=tuple(slice(max(a-2,0),b+3) for a,b in zip(nz.min(0),nz.max(0))); G=G[bx]; m=apply_rule(N[bx],CURRENT); b=apply_rule(full(raw)[bx],CURRENT)
    if (m==b).all(): continue
    ch[j]=True; sp=tuple(float(v) for v in z['spacing'])
    for i,l in enumerate(REGIONS.values()):
        if (np.isin(m,l)==np.isin(b,l)).all(): continue
        r=instance_scores(np.isin(G,l),np.isin(m,l),sp); V[j,i]=[np.nan if r[x] is None else float(r[x]) for x in CKPT_METRICS]
    FA[j]=[int(not (G==e).any() and (m==e).any()) for e in (1,3,4)]
np.savez(O+'crit_off.npz',V=V,FA=FA,gate=gate,ch=ch,E=E)
dd=lambda X:{g:dict(zip(CKPT_METRICS,q)) for g,q in zip(REGIONS,np.nanmean(X,0))}; sc=lambda X:np.array([checkpoint_score(dd(X)),rare_score(dd(X))]); D=list(REGIONS).index('ED')
P0,CUT=V0[:,0],V0[:,1]; G=np.where(gate[:,None,None],V,P0); H=np.where(gate[:,None,None],P0,V); rng=np.random.default_rng(0).integers(0,n,(2000,n))
print('changed',ch.sum(),'gated',gate.sum(),'changed but not gated',(ch&~gate).sum(),'of which true ED>10',(ch&~gate&(E>10)).sum(),'ED-free',(ch&~gate&(E==0)).sum())
for s_,a,b in (('+1.5 - P0',V,P0),('cut - P0',CUT,P0),('cut - (+1.5)',CUT,V),('+1.5 gated - P0',G,P0),('cut - (+1.5 gated)',CUT,G),('+1.5 only un-gated patients - P0',H,P0)):
    d=np.array([sc(a[i])-sc(b[i]) for i in rng]); q=np.array([np.nanmean(a[i][:,D],0)-np.nanmean(b[i][:,D],0) for i in rng]); print(f'{s_:34} ckpt/rare',(sc(a)-sc(b)).round(4),np.percentile(d,[2.5,97.5],0).T.round(4).tolist(),'ED F1/Dice/NSD',(np.nanmean(a[:,D],0)-np.nanmean(b[:,D],0)).round(4),'Dice CI',np.percentile(q[:,1],[2.5,97.5]).round(4),'folds rare',[round(float((sc(a[K==k])-sc(b[K==k]))[1]),4) for k in range(5)],flush=True)
print('FA +1.5',FA.sum(0),'n scored for ED: P0',np.isfinite(P0[:,D,1]).sum(),'+1.5',np.isfinite(V[:,D,1]).sum())
