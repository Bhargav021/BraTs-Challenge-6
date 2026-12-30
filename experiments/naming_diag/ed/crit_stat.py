"""Influence, honest nested choice between ED rules, and power of the 39-patient check. Saved per-patient strict values only."""
import json,numpy as np,warnings; warnings.simplefilter('ignore')
from texture import L
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; s=np.load(O+'strict.npz')['V']; o=np.load(O+'crit_off.npz'); g=o['gate']; E=o['E']; n=len(L); K=np.array([k for k,_ in L]); ids=[c for _,c in L]
A={'P0':s[:,0],'cut':s[:,1],'gated global offset':s[:,2],'+1.5':o['V'],'+1.5 gated':np.where(g[:,None,None],o['V'],s[:,0])}; N=list(A); X=np.stack([A[k] for k in N],1)
rs=[list(REGIONS).index(t) for t in ('ET','CC','ED')]; rare=lambda V:np.nanmean(V[:,rs],0).mean()
assert abs(rare(X[:,0])-.2772)<1e-3,rare(X[:,0])
for a in (1,3,4):
    f=rare(X[:,a])-rare(X[:,0]); inf=np.array([f-(rare(np.delete(X[:,a],j,0))-rare(np.delete(X[:,0],j,0))) for j in range(n)]); k=np.argsort(-inf); r=np.delete(np.arange(n),k[:1]); r3=np.delete(np.arange(n),k[:3]); D=X[:,a,3]-X[:,0,3]
    print(N[a],'gain %.4f'%f,'| top patient',ids[k[0]],'ED vox',int(E[k[0]]),'fold',K[k[0]],'ED F1/Dice/NSD P0',X[k[0],0,3].round(2),'new',X[k[0],a,3].round(2),'| without it %.4f'%(rare(X[r,a])-rare(X[r,0])),'without top 3 %.4f'%(rare(X[r3,a])-rare(X[r3,0])),'| ED Dice up/down',int((D[:,1]>1e-6).sum()),int((D[:,1]<-1e-6).sum()))
v=X[:,0].copy(); pk=[]
for k in range(5): b=max(range(5),key=lambda a:rare(X[K!=k,a])); pk.append(N[b]); v[K==k]=X[K==k,b]
rng=np.random.default_rng(0).integers(0,n,(2000,n)); d=[rare(v[i])-rare(X[i,0]) for i in rng]; print('rule chosen on 4 folds, scored on the 5th: picks',pk,'rare %+.4f'%(rare(v)-rare(X[:,0])),np.percentile(d,[2.5,97.5]).round(4))
val=set(p.split('/')[-1][:-4] for p in __import__('glob').glob('experiments/probes2/probs/R1/*.npz')); m=np.array([c in val for c in ids]); print('39 set: found',m.sum(),'ED>10',(E[m]>10).sum(),'P0 shows ED',g[m].sum(),'| already visible on P0 maps for these 39:',{q:round(float(rare(X[m,a])-rare(X[m,0])),4) for a,q in enumerate(N) if a})
r=np.random.default_rng(1); big=np.flatnonzero(E>10); sm=np.flatnonzero(E<=10)
for a in (1,3,4):
    d=[(lambda i:rare(X[i,a])-rare(X[i,0]))(np.r_[r.choice(big,7),r.choice(sm,32)]) for _ in range(3000)]; print(N[a],'39-patient draw (7 ED): sd %.4f'%np.std(d),'P(change>=0) %.2f'%np.mean(np.array(d)>=0),'if the true mean gain were 0: %.2f'%np.mean(np.array(d)-np.mean(d)>=0),'| 39-draw lets cut beat +1.5 by .002: %.2f'%np.mean([(lambda i:rare(X[i,1])-rare(X[i,3]))(np.r_[r.choice(big,7),r.choice(sm,32)])>=.002 for _ in range(1000)]) if a==1 else '')
