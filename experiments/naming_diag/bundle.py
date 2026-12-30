"""Cut bundle, no retraining: ET offset, ED offset, shared brightness rule for CC. Each picked on the 4 other folds from one-axis arms, then applied together."""
import os,sys,json,time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np,warnings; warnings.simplefilter('ignore')
S=Path(__file__).parent; sys.path.insert(0,str(S))
from c_full import maps,D,CS
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
AX={'ET':(-1.5,-3.),'ED':(1.5,2.5),'CC':(4,8)}
def make(lp,raw,x,own,com,et,ed,w):
    T=raw>0; q=lp[1:].copy(); q[0]+=et; q[3]+=ed; new=np.where(T,q.argmax(0)+1,0).astype(np.uint8)
    if w and '3' in own:
        m=lp[3]-lp[2]; r=T&np.isin(new,(2,3))&(abs(m)<5); new[r]=np.where(m[r]+w*np.clip((x[r]-np.array(com['3'][1]))@np.array(com['3'][0]),-10,10)>0,3,2)
    return new
def score(a):
    k,cid,own,com,cfgs=a; z,lp=maps(k,cid); raw,g=z['raw'],z['gt']; ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); x=None
    if own: x=np.zeros((len(ix),4),np.float32); x[raw>0]=np.load(D/f'{cid}.npy')
    def full(v): q=np.zeros(int(np.prod(shp)),np.uint8); q[ix]=v; return q.reshape(shp)
    G=full(g); nz=np.argwhere((G>0)|(full(raw)>0)); bx=tuple(slice(max(p-2,0),q+3) for p,q in zip(nz.min(0),nz.max(0))); G=G[bx]; sp=tuple(float(s) for s in z['spacing']); cache={}; res=[]
    for cfg in cfgs:
        m=apply_rule(full(raw if not any(cfg) else make(lp,raw,x,own,com,*cfg))[bx],CURRENT); row=[]
        for r,l in REGIONS.items():
            pm=np.isin(m,l); key=(r,hash(pm.tobytes()))
            if key not in cache: s=instance_scores(np.isin(G,l),pm,sp); cache[key]=[np.nan if s[q] is None else float(s[q]) for q in CKPT_METRICS]
            row.append(cache[key])
        res.append((row,[int(not (G==c).any() and (m==c).any()) for c in (1,3,4)]))
    return res
if __name__=='__main__':
    t=time.time(); B.apply_recipe('b0'); RU=json.load(open(S/'c_rules.json')); n=len(RU); fold=np.array([r[1] for r in RU])
    com={k:{str(c):[np.mean([o[str(c)][j] for _,q,o in RU if q!=k and str(c) in o],0).tolist() for j in (0,1)] for c in CS} for k in range(5)}
    one=[(0,0,0)]+[(v,0,0) for v in AX['ET']]+[(0,v,0) for v in AX['ED']]+[(0,0,v) for v in AX['CC']]
    dd=lambda X,i:{g:dict(zip(CKPT_METRICS,q)) for g,q in zip(REGIONS,np.nanmean(X[i],0))}; sc=lambda X,i:(checkpoint_score(dd(X,i)),rare_score(dd(X,i)))
    with Pool(3) as p:
        R=p.map(score,[(k,c,o,com[k],one) for c,k,o in RU],chunksize=2); V=np.array([[a[0] for a in r] for r in R],float); F=np.array([[a[1] for a in r] for r in R]); pick={}
        for k in range(5):
            tr=np.flatnonzero(fold!=k); b=lambda js:max([0]+js,key=lambda j:sc(V[:,j],tr)[1]); pick[k]=(one[b([1,2])][0],one[b([3,4])][1],one[b([5,6])][2])
        print('picks (ET, ED, CC weight)',pick); Q=p.map(score,[(k,c,o,com[k],[pick[k]]) for c,k,o in RU],chunksize=2)
    X=np.array([r[0][0] for r in Q],float); FA=np.array([r[0][1] for r in Q]); al=np.arange(n); bt=np.random.default_rng(0).integers(0,n,(1000,n))
    for j,c in enumerate(one): print(c,'ckpt/rare',np.round(sc(V[:,j],al),4),'Dice',np.round(np.nanmean(V[:,j],0)[:,1],3),'FA',F[:,j].sum(0))
    q=np.array([np.subtract(sc(X,i),sc(V[:,0],i)) for i in bt]); print('BUNDLE ckpt/rare',np.round(sc(X,al),4),'Dice',np.round(np.nanmean(X,0)[:,1],3),'FA',FA.sum(0),'diff',np.round(np.subtract(sc(X,al),sc(V[:,0],al)),4),'95%',np.round(np.percentile(q,[2.5,97.5],0).T,4).tolist())
    print('per fold rare diff',[round(sc(X,np.flatnonzero(fold==k))[1]-sc(V[:,0],np.flatnonzero(fold==k))[1],4) for k in range(5)],round(time.time()-t),'s')
