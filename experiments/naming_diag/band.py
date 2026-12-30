import os,sys,glob
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
import numpy as np,warnings; warnings.simplefilter('ignore')
from scipy import ndimage
from src.metrics.evaluate import CKPT_METRICS,instance_scores
from src.pp_tune import B,CURRENT,apply_rule
def border(a):
    e=np.zeros(a.shape,bool)
    for ax in range(3):
        d=np.diff(a,axis=ax)!=0; sl=[slice(None)]*3; sl[ax]=slice(0,-1); e[tuple(sl)]|=d; sl[ax]=slice(1,None); e[tuple(sl)]|=d
    return e
def one(f):
    z=np.load(f); shp=tuple(int(x) for x in z['shape']); n=int(np.prod(shp)); ix=z['ix']
    def full(v): a=np.zeros(n,np.uint8); a[ix]=v; return a.reshape(shp)
    gt,raw=full(z['gt']),full(z['raw']); nz=np.argwhere((gt>0)|(raw>0)); box=tuple(slice(max(a-2,0),b+3) for a,b in zip(nz.min(0),nz.max(0))); gt,raw=gt[box],raw[box]
    use=(raw>0)&(gt>0); near=lambda e:ndimage.binary_dilation(e,np.ones((3,3,3)),2) if e.any() else e
    band=near(border(np.where(use,gt,0)))&near(border(np.where(use,raw,0))); wrong=use&(gt!=raw)
    # tissue-tissue border only: outer tumour surface removed
    g2,r2=gt.copy(),raw.copy(); tt=lambda a:np.logical_or.reduce([border(np.where(use,a==c,0).astype(np.uint8))&near(use&(a>0)&(a!=c))&(a==c)&use for c in (1,2,3,4)])
    inner=near(tt(gt))&near(tt(raw))
    cov=[]
    for c in (1,3,4):
        m=wrong&((gt==c)|(raw==c)); t=use&(gt==c); cov.append([m.sum(),(m&band).sum(),(m&inner).sum(),t.sum(),(t&band).sum()])
    cov.append([wrong.sum(),(wrong&band).sum(),(wrong&inner).sum(),use.sum(),(use&band).sum()])
    s=[]; sp=tuple(float(q) for q in z['spacing'])
    for m in (raw,np.where(use&~band,gt,raw),np.where(use&inner,gt,raw)):
        m=apply_rule(m.astype(np.uint8),CURRENT); s.append([[np.nan if (v:=instance_scores(gt==c,m==c,sp)[k]) is None else v for k in CKPT_METRICS] for c in (1,3,4)])
    return cov,s
if __name__=='__main__':
    B.apply_recipe('b0'); fs=sorted(glob.glob('experiments/probes3/runs/P0F*/maps/*.npz'))
    with Pool(2) as p: R=list(p.imap_unordered(one,fs,chunksize=2))
    C=np.array([r[0] for r in R],float); V=np.array([r[1] for r in R],float)
    for j,t in enumerate(('ET','CC','ED','all')):
        q=C[:,j].sum(0); k=C[:,j,0]>0; print(t,'misnamed voxels in band %.2f'%(q[1]/q[0]),'(patient mean %.2f)'%np.mean(C[k,j,1]/C[k,j,0]),'near an inner tissue border %.2f'%(q[2]/q[0]),'| all true voxels in band %.2f'%(q[4]/q[3]))
    for i,a in enumerate(('P0','fix only OUTSIDE band','fix only near inner tissue border')): m=np.nanmean(V[:,i],0); print(a,'rare %.4f'%m.mean(),'Dice ET CC ED',np.round(m[:,1],3))
