"""Idea C, frozen setting from CRITIQUE section 4, strict scorer, 259 OOF patients. usage: c_full.py rules|score"""
import os,sys,json,time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np,warnings; warnings.simplefilter('ignore')
from src.data.preprocess import load_case,normalize
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
S=Path(__file__).parent; D=S/'c_x'; D.mkdir(exist_ok=True); CS=(3,4); W=(1,2,4); ARMS=('own','dir','dirmid')
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']]
def maps(k,cid):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12)
    return z,np.log(np.clip(p,1e-7,None))
def rule(a):
    k,cid=a; z,lp=maps(k,cid); raw=z['raw']; ix=z['ix'].astype(np.int64); T=raw>0; out={}; x=None
    for c in CS:
        m=lp[c]-lp[2]; d=T&np.isin(raw,(2,c)); s1,s0=d&(m>2),d&(m<-2)
        if s1.sum()<20 or s0.sum()<20: continue
        if x is None:
            cs=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); x=np.zeros((len(ix),4),np.float32)
            x[T]=np.asarray(normalize(cs['image'].numpy().reshape(4,-1)[:,ix[T]].astype(np.float32),cs['stats'],cs['mask'].numpy().reshape(-1)[ix[T]])).T
            np.save(D/f'{cid}.npy',x[T].astype(np.float16))
        m1,m0=x[s1].mean(0),x[s0].mean(0); out[c]=[np.linalg.solve((np.cov(x[s1].T)+np.cov(x[s0].T))/2+.05*np.eye(4),m1-m0).tolist(),((m1+m0)/2).tolist()]
    return cid,k,out
def score(a):
    k,cid,own,com=a; z,lp=maps(k,cid); raw,g=z['raw'],z['gt']; ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); T=raw>0
    P={'P0':raw}
    if own:
        x=np.zeros((len(ix),4),np.float32); x[T]=np.load(D/f'{cid}.npy')
        for arm in ARMS:
            for w in W:
                new=raw.copy()
                for c in own:
                    ci=int(c); m=lp[ci]-lp[2]; r=T&np.isin(raw,(2,ci))&(abs(m)<5)
                    b=np.array(own[c][0] if arm=='own' else com[c][0]); mid=np.array(com[c][1] if arm=='dirmid' else own[c][1])
                    new[r]=np.where(m[r]+w*np.clip((x[r]-mid)@b,-10,10)>0,ci,2)
                P[f'{arm}{w}']=new
    def full(v): q=np.zeros(int(np.prod(shp)),np.uint8); q[ix]=v; return q.reshape(shp)
    G=full(g); nz=np.argwhere((G>0)|(full(raw)>0)); bx=tuple(slice(max(p-2,0),q+3) for p,q in zip(nz.min(0),nz.max(0))); G=G[bx]; sp=tuple(float(s) for s in z['spacing']); cache={}; res={}
    for n,v in P.items():
        m=apply_rule(full(v)[bx],CURRENT); row=[]
        for r,l in REGIONS.items():
            pm=np.isin(m,l); key=(r,hash(pm.tobytes()))
            if key not in cache: s=instance_scores(np.isin(G,l),pm,sp); cache[key]=[np.nan if s[q] is None else float(s[q]) for q in CKPT_METRICS]
            row.append(cache[key])
        res[n]=(row,[int(not (G==c).any() and (m==c).any()) for c in (1,3,4)])
    return cid,k,res
if __name__=='__main__':
    t=time.time(); B.apply_recipe('b0')
    if sys.argv[1]=='rules':
        with Pool(2) as p: json.dump(p.map(rule,L,chunksize=4),open(S/'c_rules.json','w'))
        print('rules',round(time.time()-t)); sys.exit()
    RU=json.load(open(S/'c_rules.json')); com={k:{str(c):[np.mean([o[str(c)][j] for _,q,o in RU if q!=k and str(c) in o],0).tolist() for j in (0,1)] for c in CS} for k in range(5)}
    with Pool(3) as p: R=p.map(score,[(k,c,o,com[k]) for c,k,o in RU],chunksize=2)
    n=len(R); fold=np.array([r[1] for r in R]); N=['P0']+[f'{a}{w}' for a in ARMS for w in W]
    V={a:np.array([r[2].get(a,r[2]['P0'])[0] for r in R],float) for a in N}; F={a:np.array([r[2].get(a,r[2]['P0'])[1] for r in R]) for a in N}
    dd=lambda X,i:{g:dict(zip(CKPT_METRICS,q)) for g,q in zip(REGIONS,np.nanmean(X[i],0))}; sc=lambda X,i:(checkpoint_score(dd(X,i)),rare_score(dd(X,i))); al=np.arange(n); bt=np.random.default_rng(0).integers(0,n,(1000,n))
    X,FA={'P0':V['P0']},{'P0':F['P0']}
    for a in ARMS:
        X[a],FA[a]=V['P0'].copy(),F['P0'].copy(); pick=[]
        for k in range(5):
            tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k); w=max(['P0']+[f'{a}{w}' for w in W],key=lambda q:sc(V[q],tr)[1]); X[a][te],FA[a][te]=V[w][te],F[w][te]; pick.append(w)
        print(a,'picks',pick)
    print('edited patients',sum(bool(o) for _,_,o in RU))
    for a in X: print(f'{a:7} ckpt/rare',np.round(sc(X[a],al),4),'Dice',np.round(np.nanmean(X[a],0)[:,1],3),'FA ET CC ED',FA[a].sum(0))
    for a,b in (('own','P0'),('dir','P0'),('dirmid','P0'),('own','dirmid')):
        q=np.array([np.subtract(sc(X[a],i),sc(X[b],i)) for i in bt]); print(a,'-',b,'ckpt/rare',np.round(np.subtract(sc(X[a],al),sc(X[b],al)),4),'95%',np.round(np.percentile(q,[2.5,97.5],0).T,4).tolist())
    print(round(time.time()-t),'s')
