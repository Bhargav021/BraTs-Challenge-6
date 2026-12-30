"""CPU pilot: small residual naming network on top of FROZEN P0 out-of-fold maps. Outline unchanged; only tissue names inside the predicted tumour can change.
new logits = P0 tumour log-probs + r(x), r starts at 0 (= P0). Input: 4 MRI channels + 4 P0 log-probs + the patient's own mean of each over the predicted tumour.
usage: adapter.py roi | train FOLD | score"""
import os,sys,json,time
from pathlib import Path
import numpy as np
S=Path(__file__).parent; R=S/'roi'; PR=S/'ad_pred'; STEPS=int(os.environ.get('STEPS',1500)); W=16; P=32; LOG=int(os.environ.get('LOG',250))
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']]
def roi():
    from src.data.preprocess import load_case,normalize
    R.mkdir(exist_ok=True)
    for k,c in L:
        if (R/f'{c}.npz').exists(): continue
        z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); n=int(np.prod(shp))
        p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); full=lambda v,f=0,t=np.float32:(lambda a:(a.__setitem__(ix,v),a.reshape(shp))[1])(np.full(n,f,t))
        raw,gt=full(z['raw'],0,np.uint8),full(z['gt'],0,np.uint8); q=np.argwhere(raw>0); lo=np.maximum(q.min(0)-8,0); hi=np.minimum(q.max(0)+9,shp); bx=tuple(slice(a,b) for a,b in zip(lo,hi))
        d=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{c}.pt'); im=np.asarray(normalize(d['image'].numpy()[(slice(None),*bx)].astype(np.float32),d['stats'],d['mask'].numpy()[bx]))
        lp=np.stack([full(np.log(np.clip(p[j],1e-4,1)),np.log(1e-4))[bx] for j in range(1,5)])
        np.savez(R/f'{c}.npz',x=np.concatenate([im,lp]).astype(np.float16),raw=raw[bx],gt=gt[bx],lo=lo)
def net():
    import torch.nn as nn
    def c(i,o,d): return nn.Sequential(nn.Conv3d(i,o,3,padding=d,dilation=d),nn.LeakyReLU(.01,True))
    m=nn.Sequential(c(16,W,1),c(W,W,1),c(W,W,2),c(W,W,4),nn.Conv3d(W,4,1)); nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias); return m
def inp(x,T):
    import torch; m=(x*T).sum((1,2,3))/T.sum().clamp(min=1); return torch.cat([x,m[:,None,None,None].expand_as(x)])
def train(f):
    import torch,torch.nn.functional as F
    torch.set_num_threads(2); torch.manual_seed(f); rng=np.random.default_rng(f); m=net(); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=STEPS); t=time.time(); PR.mkdir(exist_ok=True)
    ld=lambda c:(lambda z:(np.load(R/f'{c}.npy',mmap_mode='r'),z['raw'],z['gt']))(np.load(R/f'{c}.npz')); D=[]
    for k,c in L:
        if k==f: continue
        x,raw,gt=ld(c); T=raw>0; use=T&(gt>0); D.append((x,T,np.where(use,gt.astype(np.int64)-1,-1).astype(np.int8),np.argwhere(use).astype(np.int16)[::4],np.array([(x[j][T].astype(np.float32)).mean() for j in range(8)])))
    D=[d for d in D if len(d[3])]; run=[0,0]; order=[]
    for s in range(STEPS):
        X,Y=[],[]
        for _ in range(4):
            if not order: order=list(rng.permutation(len(D)))
            x,T,y,v,mu=D[order.pop()]; a=v[rng.integers(len(v))]-P//2; sl=tuple(slice(max(i,0),i+P) for i in a); pd=[(max(-i,0),max(i+P-n,0)) for i,n in zip(a,T.shape)]
            q=np.pad(x[(slice(None),*sl)].astype(np.float32),[(0,0),*pd],mode='edge'); l=np.pad(y[sl],pd,constant_values=-1); g=np.concatenate([q[:4]*rng.uniform(.9,1.1,(4,1,1,1))+rng.normal(0,.1,(4,1,1,1)),q[4:]])
            g=np.concatenate([g,np.broadcast_to(mu[:,None,None,None],g.shape)]).astype(np.float32)
            for ax in range(3):
                if rng.random()<.5: g=np.flip(g,ax+1); l=np.flip(l,ax)
            X.append(g.copy()); Y.append(l.copy())
        X,Y=torch.from_numpy(np.stack(X)),torch.from_numpy(np.stack(Y)).long(); lg=X[:,4:8]+m(X); ce=F.cross_entropy(lg,Y,ignore_index=-1,reduction='none'); w=(Y>=0).float(); n=w.sum((1,2,3)).clamp(min=1); loss=((ce*w).sum((1,2,3))/n).mean()   # each patient counts once
        with torch.no_grad(): b=((F.cross_entropy(X[:,4:8],Y,ignore_index=-1,reduction='none')*w).sum((1,2,3))/n).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); run[0]+=loss.item(); run[1]+=b.item()
        if (s+1)%LOG==0: print(f,s+1,'CE %.3f, P0 %.3f'%(run[0]/LOG,run[1]/LOG),round(time.time()-t),'s',flush=True); run=[0,0]
    m.eval()
    with torch.no_grad():
        for k,c in L:
            if k!=f: continue
            x,raw,gt=ld(c); x=torch.from_numpy(np.asarray(x).astype(np.float32)); T=torch.from_numpy(raw>0); o=(x[4:8]+m(inp(x,T.float())[None])[0]); np.savez(PR/f'{c}.npz',o=o.numpy().astype(np.float16))
def one(a):
    from src.metrics.evaluate import CKPT_METRICS,REGIONS,instance_scores
    from src.pp_tune import CURRENT,apply_rule
    k,c=a; z=np.load(R/f'{c}.npz'); raw=z['raw']; mz=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); shp=tuple(int(s) for s in mz['shape']); f=lambda v:(lambda q:(q.__setitem__(mz['ix'],v),q.reshape(shp))[1])(np.zeros(int(np.prod(shp)),np.uint8))
    G,B0=f(mz['gt']),f(mz['raw']); N=B0.copy(); sl=tuple(slice(l,l+n) for l,n in zip(z['lo'],raw.shape)); nn=np.load(PR/f'{c}.npz')['o'].argmax(0)+1; N[sl]=np.where(raw>0,nn,N[sl]); nz=np.argwhere((G>0)|(B0>0)); bx=tuple(slice(max(p-2,0),q+3) for p,q in zip(nz.min(0),nz.max(0))); sp=tuple(float(s) for s in mz['spacing']); out=[]
    for m in (B0,N):
        m=apply_rule(m[bx],CURRENT); g=G[bx]; out.append(([[np.nan if (v:=s[q]) is None else float(v) for q in CKPT_METRICS] for l in REGIONS.values() for s in [instance_scores(np.isin(g,l),np.isin(m,l),sp)]],[int(not (g==e).any() and (m==e).any()) for e in (1,3,4)]))
    return k,out
def score():
    from multiprocessing import Pool
    from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,rare_score
    import warnings; warnings.simplefilter('ignore')
    A=[a for a in L if (PR/f'{a[1]}.npz').exists()]
    with Pool(3) as p: Q=p.map(one,A,chunksize=2)
    V=np.array([[o[0] for o in q[1]] for q in Q],float); FA=np.array([[o[1] for o in q[1]] for q in Q]); K=np.array([q[0] for q in Q]); n=len(Q); dd=lambda X:{g:dict(zip(CKPT_METRICS,r)) for g,r in zip(REGIONS,np.nanmean(X,0))}; sc=lambda X:np.array([checkpoint_score(dd(X)),rare_score(dd(X))])
    for j,nm in enumerate(('P0','adapter')): print(nm,'n',n,'ckpt/rare',np.round(sc(V[:,j]),4),'Dice',dict(zip(REGIONS,np.round(np.nanmean(V[:,j],0)[:,1],3).tolist())),'FA ET CC ED',FA[:,j].sum(0))
    b=np.array([sc(V[i,1])-sc(V[i,0]) for i in np.random.default_rng(0).integers(0,n,(1000,n))]); print('diff',np.round(sc(V[:,1])-sc(V[:,0]),4),'95%',np.round(np.percentile(b,[2.5,97.5],0).T,4).tolist(),'per fold rare',[round(float((sc(V[K==k,1])-sc(V[K==k,0]))[1]),4) for k in np.unique(K)])
if __name__=='__main__':
    {'roi':roi,'score':score}[sys.argv[1]]() if sys.argv[1]!='train' else train(int(sys.argv[2]))
