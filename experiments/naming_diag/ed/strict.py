"""Strict scorer, 259 patients. Arm cut: where P0 (after D-019) shows ED, ED = the voxels that maximise expected Dice under calibrated p_ED (calibration fitted on 4 other folds). Control off: same gate, one global ED offset picked on the 4 other folds."""
import numpy as np,time,warnings; warnings.simplefilter('ignore')
from sklearn.linear_model import LogisticRegression as LR
from texture import L
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
B.apply_recipe('b0'); t=time.time(); n=len(L); K=np.array([k for k,_ in L]); r=np.random.default_rng(0); X,Y,W,Q=[],[],[],[]
def get(k,c): z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); return z,np.log(np.clip(p,1e-6,None))
for j,(k,c) in enumerate(L): z,lp=get(k,c); N=lp.shape[1]; s=r.choice(N,min(2000,N),False); X.append(np.clip(lp[:,s],-12,0).T); Y.append(z['gt'][s]==4); W.append(np.full(len(s),N/len(s))); Q.append(np.full(len(s),j))
X,Y,W,Q=map(np.concatenate,(X,Y,W,Q)); F=[(lambda tr:LR(C=1,max_iter=500).fit(X[tr],Y[tr],sample_weight=W[tr]/W[tr].mean()))(K[Q]!=k) for k in range(5)]; print('calibrated',round(time.time()-t),'s',flush=True)
A=('P0','cut','off1.5','off2.5','off4'); V=np.full((n,5,len(REGIONS),len(CKPT_METRICS)),np.nan); FA=np.zeros((n,5,3),int); same=0
for j,(k,c) in enumerate(L):
    z,lp=get(k,c); raw=z['raw']; ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); gate=(z['post']==4).any(); P={'P0':raw}
    if gate:
        p=1/(1+np.exp(-(np.clip(lp,-12,0).T@F[k].coef_[0]+F[k].intercept_[0]))); o=np.sort(p)[::-1]; cut=o[(2*np.cumsum(o)/(np.arange(1,len(o)+1)+o.sum())).argmax()]
        P['cut']=np.where(p>=cut,4,np.where(raw==4,lp[:4].argmax(0),raw)).astype(np.uint8)
        for d in (1.5,2.5,4): q=lp[1:].copy(); q[3]+=d; P[f'off{d:g}']=np.where(raw>0,q.argmax(0)+1,0).astype(np.uint8)
    else: same+=1
    full=lambda v:(lambda a:(a.__setitem__(ix,v),a.reshape(shp))[1])(np.zeros(int(np.prod(shp)),np.uint8))
    G=full(z['gt']); nz=np.argwhere((G>0)|(np.max([full(v) for v in P.values()],0)>0)); bx=tuple(slice(max(a-2,0),b+3) for a,b in zip(nz.min(0),nz.max(0))); G=G[bx]; sp=tuple(float(s) for s in z['spacing']); cache={}
    for a,nm in enumerate(A):
        if nm not in P: V[j,a],FA[j,a]=V[j,0],FA[j,0]; continue
        m=apply_rule(full(P[nm])[bx],CURRENT)
        for i,l in enumerate(REGIONS.values()):
            pm=np.isin(m,l); key=(i,hash(pm.tobytes()))
            if key not in cache: s=instance_scores(np.isin(G,l),pm,sp); cache[key]=[np.nan if s[q] is None else float(s[q]) for q in CKPT_METRICS]
            V[j,a,i]=cache[key]
        FA[j,a]=[int(not (G==e).any() and (m==e).any()) for e in (1,3,4)]
dd=lambda X:{g:dict(zip(CKPT_METRICS,q)) for g,q in zip(REGIONS,np.nanmean(X,0))}; sc=lambda X:np.array([checkpoint_score(dd(X)),rare_score(dd(X))]); v,fa=V[:,0].copy(),FA[:,0].copy(); pk=[]
for k in range(5): b=max((0,2,3,4),key=lambda a:sc(V[K!=k,a])[1]); v[K==k],fa[K==k]=V[K==k,b],FA[K==k,b]; pk.append(A[b])
V=np.concatenate([V[:,:2],v[:,None]],1); FA=np.concatenate([FA[:,:2],fa[:,None]],1); print('unchanged patients',same,'control picks',pk,list(CKPT_METRICS)); np.savez('/tmp/claude-1000/s/401049168869/scratchpad/ed/strict.npz',V=V,FA=FA); rng=np.random.default_rng(0).integers(0,n,(2000,n))
for a,s in enumerate(('P0','cut','global offset')): print(f'{s:14} ckpt/rare',sc(V[:,a]).round(4),'Dice',dict(zip(REGIONS,np.nanmean(V[:,a],0)[:,1].round(3).tolist())),'FA ET CC ED',FA[:,a].sum(0))
for s,a,b in (('cut - P0',1,0),('offset - P0',2,0),('cut - offset',1,2)): d=np.array([sc(V[i,a])-sc(V[i,b]) for i in rng]); print(s,'ckpt/rare',(sc(V[:,a])-sc(V[:,b])).round(4),'95%',np.percentile(d,[2.5,97.5],0).T.round(4).tolist(),'folds rare',[round(float((sc(V[K==k,a])-sc(V[K==k,b]))[1]),4) for k in range(5)])
print(round(time.time()-t),'s')
