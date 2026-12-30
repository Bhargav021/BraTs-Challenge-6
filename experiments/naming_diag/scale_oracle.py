"""Exploratory, read-only. At what spatial scale is the naming error? Plus a cross-fitted global class bias."""
import os,sys,glob,json,time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,instance_scores,rare_score
from src.pp_tune import B,CURRENT,apply_rule
BI={'CC':3,'ED':4,'ET':1}
def blockmaj(gt,use,s):
    lab=np.zeros(gt.shape,np.uint8); sh=[int(np.ceil(n/s)) for n in gt.shape]
    b=sum((np.arange(n)//s).reshape([-1 if i==a else 1 for i in range(3)])*int(np.prod(sh[a+1:])) for a,n in enumerate(gt.shape))+np.zeros(gt.shape,int)
    h=np.zeros((int(np.prod(sh)),5)); np.add.at(h,(b[use],gt[use]),1); m=h.argmax(1); return m[b].astype(np.uint8)
def one(f):
    z=np.load(f); cid=Path(f).stem; shp=tuple(int(x) for x in z['shape']); n=int(np.prod(shp)); ix=z['ix']
    def full(v,fill=0,dt=np.uint8): a=np.full(n,fill,dt); a[ix]=v; return a.reshape(shp)
    gt,raw=full(z['gt']),full(z['raw']); nz=np.argwhere((gt>0)|(raw>0)); lo=np.maximum(nz.min(0)-2,0); hi=np.minimum(nz.max(0)+3,shp); box=tuple(slice(a,b) for a,b in zip(lo,hi))
    p=z['p'].astype(np.float32); p/=p.sum(0,keepdims=True)
    lp=np.stack([full(np.log(np.maximum(p[k],1e-6)),0. if k==0 else np.log(1e-6),np.float32)[box] for k in range(5)]); gt,raw=gt[box],raw[box]
    tum=raw>0; use=tum&(gt>0); arms={'P0':raw,'name_exact':np.where(use,gt,raw)}
    for s in (4,8,16,32): arms[f'name_block{s}']=np.where(use,blockmaj(gt,use,s),raw)
    # each connected piece of a predicted tissue gets its majority true tissue: the outline of the piece stays the network's
    pc=raw.copy()
    for c in (1,2,3,4):
        L,m=ndimage.label(raw==c,np.ones((3,3,3)))
        if m:
            h=np.zeros((m+1,5)); np.add.at(h,(L[use],gt[use]),1); q=h.argmax(1); q[h.sum(1)==0]=c; q[0]=0; pc=np.where(L>0,q[L],pc)
    arms['name_piece']=pc.astype(np.uint8)
    # contour-only oracle: fix names only within 2 voxels of a true tissue-tissue border that the network also drew nearby
    def border(a):
        e=np.zeros(a.shape,bool)
        for ax in range(3):
            d=np.diff(a,axis=ax)!=0; sl=[slice(None)]*3; sl[ax]=slice(0,-1); e[tuple(sl)]|=d; sl[ax]=slice(1,None); e[tuple(sl)]|=d
        return e
    near=lambda e:ndimage.binary_dilation(e,np.ones((3,3,3)),2) if e.any() else e
    arms['name_contour2']=np.where(use&near(border(np.where(use,gt,0)))&near(border(np.where(use,raw,0))),gt,raw)
    for nm,c in BI.items():
        for b in (-1.5,-.75,.75,1.5,2.5):
            q=lp[1:].copy(); q[c-1]+=b; arms[f'bias_{nm}_{b}']=np.where(tum,q.argmax(0)+1,0).astype(np.uint8)
    sp=tuple(float(s) for s in z['spacing']); cache={}; res={}
    for a,m in arms.items():
        m=apply_rule(m.astype(np.uint8),CURRENT); res[a]={}
        for r,labs in REGIONS.items():
            pm=np.isin(m,labs); key=(r,pm.tobytes().__hash__())
            if key not in cache:
                s=instance_scores(np.isin(gt,labs),pm,sp); cache[key]=[s[k] for k in CKPT_METRICS]
            res[a][r]=cache[key]
        res[a]['fa']=[int((gt==c).sum()==0 and (m==c).any()) for c in (1,3,4)]
    return cid,int(Path(f).parts[-3][-1]),res
if __name__=='__main__':
    t=time.time(); fs=sorted(glob.glob('experiments/probes3/runs/P0F*/maps/*.npz')); fs=fs[:int(sys.argv[2])] if len(sys.argv)>2 else fs
    B.apply_recipe('b0')
    with Pool(3) as p: R=list(p.imap_unordered(one,fs,chunksize=1))
    json.dump(R,open(sys.argv[1],'w'),default=lambda o:None if o is None else float(o)); print('done',len(R),time.time()-t)
