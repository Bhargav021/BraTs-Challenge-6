"""Idea C on ALL voxels (background included), one fixed setting (seed |margin|>2, a=2, doubtful |margin|<5), CC and ED, D-019 post-processing.
Global Dice per tissue + false-alarm cases. Random case order, stops at 48 s. MODE raw = as written; dir = patient direction but no midpoint shift control is in crit_3."""
import json,random,time;t0=time.time()
from pathlib import Path
import numpy as np
from src.data.preprocess import load_case,normalize
from src.pp_tune import B,CURRENT,apply_rule
B.apply_recipe('b0')
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']];random.Random(1).shuffle(L)
out=[]
for k,cid in L:
    if time.time()-t0>48: break
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz');g,raw=z['gt'],z['raw'];ix=z['ix'].astype(np.int64);shp=tuple(int(s) for s in z['shape'])
    lp=np.log(np.clip(z['p'].astype(np.float32),1e-7,None));T=raw>0;new=raw.copy();x=None;act=[0,0]
    for q,c in enumerate((3,4)):
        m=lp[c]-lp[2];d=T&np.isin(raw,(2,c));s1,s0=d&(m>2),d&(m<-2)
        if s1.sum()<20 or s0.sum()<20: continue
        act[q]=1
        if x is None:
            cs=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt');x=np.zeros((len(ix),4),np.float32)
            x[T]=np.asarray(normalize(cs['image'].numpy().reshape(4,-1)[:,ix[T]].astype(np.float32),cs['stats'],cs['mask'].numpy().reshape(-1)[ix[T]])).T
        m1,m0=x[s1].mean(0),x[s0].mean(0);b=np.linalg.solve((np.cov(x[s1].T)+np.cov(x[s0].T))/2+.05*np.eye(4),m1-m0)
        r=d&(abs(m)<5);new[r]=np.where(m[r]+2*np.clip((x[r]-(m1+m0)/2)@b,-10,10)>0,c,2)
    def full(v):a=np.zeros(int(np.prod(shp)),np.uint8);a[ix]=v;return a.reshape(shp)
    G=full(g);bx=tuple(slice(max(a-2,0),b+3) for a,b in zip(*(lambda q:(q.min(0),q.max(0)))(np.argwhere((G>0)|(full(raw)>0)))));G=G[bx];row=[]
    for v in (raw,new):
        P=apply_rule(full(v)[bx],CURRENT)
        for c in (1,3,4): n,p=(G==c).sum(),(P==c).sum();row.append((2*((G==c)&(P==c)).sum()/(n+p)) if n else (np.nan if not p else 0.))
        row+=[float(not (G==c).any() and (P==c).any()) for c in (3,4)]
    out.append(row+act+[(g==3).sum(),(g==4).sum()])
R=np.array(out,float);print('cases',len(R),'edited CC %d ED %d'%tuple(R[:,10:12].sum(0)),'FA CC %d>%d ED %d>%d'%(R[:,3].sum(),R[:,8].sum(),R[:,4].sum(),R[:,9].sum()),round(time.time()-t0),'s')
g=np.random.default_rng(0)
for nm,j in (('ET',0),('CC',1),('ED',2)):
    a,b=R[:,j],R[:,j+5]
    f=lambda i:np.nanmean(b[i])-np.nanmean(a[i]);bt=[f(i) for i in g.integers(0,len(R),(2000,len(R)))];print(nm,'n',np.isfinite(a).sum(),'Dice %.3f > %.3f diff %+.4f [%+.4f, %+.4f]'%(np.nanmean(a),np.nanmean(b),f(slice(None)),*np.percentile(bt,[2.5,97.5])))
    if j:
        h=R[:,11+j]>50;d=(b-a)[h];print('   present only n',h.sum(),'diff %+.4f'%np.nanmean(d),'up',(d>.005).sum(),'down',(d<-.005).sum())
