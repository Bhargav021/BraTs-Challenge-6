"""ED cut on both edges: b_in = ED offset inside P0's tumour (against NET etc.), b_out = ED offset outside it (against background), only for voxels connected to the tumour. Strict scorer; pick (b_in,b_out) on the 4 other folds."""
import os,sys,json,time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']]
CF=[(0,0)]+[(a,b) for a in (0,1.5) for b in (1,2,3.5,5)]+[(1.5,0)]
def one(a):
    k,c=a; z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); n=int(np.prod(shp)); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); lp=np.log(np.clip(p,1e-7,None)); raw,gt=z['raw'],z['gt']
    f=lambda v:(lambda q:(q.__setitem__(ix,v),q.reshape(shp))[1])(np.zeros(n,np.uint8)); G,R=f(gt),f(raw); T=raw>0
    miss=(gt==4)&~T; diag=[int((gt==4).sum()),int(miss.sum())]+[int((miss&(lp[4]-lp[0]>-t)).sum()) for t in (1,2,3.5,5)]+[int(((gt==0)&~T&(lp[4]-lp[0]>-t)).sum()) for t in (1,2,3.5,5)]
    nz=np.argwhere((G>0)|(R>0)); bx=tuple(slice(max(l-6,0),h+7) for l,h in zip(nz.min(0),nz.max(0))); g=G[bx]; sp=tuple(float(s) for s in z['spacing']); cache={}; out=[]
    for bi,bo in CF:
        q=lp.copy(); q[4]+=np.where(T,bi,bo); new=raw.copy()
        if bi: new[T]=q[1:,T].argmax(0)+1
        if bo: e=~T&(q[4]>q[:4].max(0)); new[e]=4
        m=f(new)[bx]
        if bo:
            lab,_=nd.label(m>0); keep=np.unique(lab[R[bx]>0]); m=np.where(np.isin(lab,keep[keep>0]),m,0).astype(np.uint8)
        m=apply_rule(m,CURRENT); row=[]
        for r,l in REGIONS.items():
            pm=np.isin(m,l); key=(r,hash(pm.tobytes()))
            if key not in cache: s=instance_scores(np.isin(g,l),pm,sp); cache[key]=[np.nan if s[x] is None else float(s[x]) for x in CKPT_METRICS]
            row.append(cache[key])
        out.append((row,int(not (G==4).any() and (m==4).any())))
    return k,diag,out
if __name__=='__main__':
    t=time.time(); B.apply_recipe('b0')
    with Pool(2) as p: Q=p.map(one,L,chunksize=2)
    K=np.array([q[0] for q in Q]); d=np.array([q[1] for q in Q]); V=np.array([[o[0] for o in q[2]] for q in Q],float); F=np.array([[o[1] for o in q[2]] for q in Q]); n=len(Q); al=np.arange(n)
    print('true ED',d[:,0].sum(),'outside tumour',d[:,1].sum(),'reachable at margin 1/2/3.5/5',d[:,2:6].sum(0),'true background taken',d[:,6:].sum(0))
    dd=lambda X,i:{g:dict(zip(CKPT_METRICS,r)) for g,r in zip(REGIONS,np.nanmean(X[i],0))}; sc=lambda X,i:np.array([checkpoint_score(dd(X,i)),rare_score(dd(X,i))])
    for j,c in enumerate(CF): print(c,'ckpt/rare',np.round(sc(V[:,j],al),4),'Dice ED %.3f WT %.3f'%tuple(np.nanmean(V[:,j],0)[[list(REGIONS).index('ED'),list(REGIONS).index('WT')],1]),'ED FA',F[:,j].sum())
    X,fa=V[:,0].copy(),F[:,0].copy(); pk=[]
    for k in range(5):
        tr=np.flatnonzero(K!=k); j=max(range(len(CF)),key=lambda j:sc(V[:,j],tr)[1]); X[K==k]=V[K==k,j]; fa[K==k]=F[K==k,j]; pk.append(CF[j])
    b=np.array([sc(X,i)-sc(V[:,0],i) for i in np.random.default_rng(0).integers(0,n,(1000,n))]); print('cross-fitted picks',pk,'diff ckpt/rare',np.round(sc(X,al)-sc(V[:,0],al),4),'95%',np.round(np.percentile(b,[2.5,97.5],0).T,4).tolist(),'ED FA',fa.sum(),round(time.time()-t),'s')
