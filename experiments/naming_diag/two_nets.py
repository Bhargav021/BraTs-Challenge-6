"""39 val patients, two networks that never saw them: R1 (B0 lineage) and P0F{k}. Shared or run-specific patient shift? Does averaging help?"""
import os,glob,json,sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from src.metrics.evaluate import CKPT_METRICS,REGIONS,checkpoint_score,instance_scores,rare_score
from src.pp_tune import B,CURRENT,apply_rule
def one(f):
    cid=Path(f).stem; g=glob.glob(f'experiments/probes3/runs/P0F*/maps/{cid}.npz')[0]
    srcs={'R1':f,'R4':f.replace('/R1/','/R4/'),'P0':g}; P={}; gt=None
    for k,q in srcs.items():
        z=np.load(q); shp=tuple(int(x) for x in z['shape']); n=int(np.prod(shp)); ix=z['ix']; p=z['p'].astype(np.float32); p/=p.sum(0,keepdims=True)
        a=np.zeros((5,n),np.float32); a[0]=1; a[:,ix]=p; P[k]=a.reshape(5,*shp)
        if gt is None: gt=np.zeros(n,np.uint8); gt[ix]=z['gt']; gt=gt.reshape(shp)
    P['R1+R4']=(P['R1']+P['R4'])/2; P['R1+P0']=(P['R1']+P['P0'])/2
    off={}
    tum=(P['R1'].argmax(0)>0)&(P['P0'].argmax(0)>0)
    for t,c in (('ET',1),('CC',3),('ED',4)):
        m=tum&(gt==2); q=tum&(gt==c); lo=lambda k,w:float(np.median(np.log(np.maximum(P[k][c][w],1e-6))-np.log(np.maximum(P[k][2][w],1e-6)))) if w.sum()>10 else None
        off[t]=[[lo(k,q) for k in ('R1','R4','P0')],[lo(k,m) for k in ('R1','R4','P0')]]
    nz=np.argwhere((gt>0)|(sum(P[k].argmax(0)>0 for k in P)>0)); box=tuple(slice(max(a-2,0),b+3) for a,b in zip(nz.min(0),nz.max(0)))
    sp=tuple(float(s) for s in z['spacing']); res={}
    for k in P:
        m=apply_rule(P[k].argmax(0)[box].astype(np.uint8),CURRENT)
        res[k]={r:[instance_scores(np.isin(gt[box],l),np.isin(m,l),sp)[q] for q in CKPT_METRICS] for r,l in REGIONS.items()}
        res[k]['fa']=[int((gt==c).sum()==0 and (m==c).any()) for c in (1,3,4)]
    return cid,off,res
if __name__=='__main__':
    B.apply_recipe('b0'); fs=sorted(glob.glob('experiments/probes2/probs/R1/*.npz'))
    with Pool(2) as p: R=p.map(one,fs,chunksize=1)
    V={k:np.array([[[np.nan if v is None else v for v in r[2][k][g]] for g in REGIONS] for r in R],float) for k in R[0][2]}
    def sc(k,i): m=np.nanmean(V[k][i],0); d={g:dict(zip(CKPT_METRICS,m[j])) for j,g in enumerate(REGIONS)}; return checkpoint_score(d),rare_score(d),[d[g]['global_dice'] for g in REGIONS]
    al=np.arange(len(R)); bt=np.random.default_rng(0).integers(0,len(R),(500,len(R)))
    for k in V:
        a=sc(k,al); print(f'{k:6} ckpt {a[0]:.4f} rare {a[1]:.4f}',dict(zip(REGIONS,np.round(a[2],3))),'FA',np.sum([r[2][k]['fa'] for r in R],0))
    for a,b in (('R1+P0','R1'),('R1+P0','P0'),('R1+R4','R1')):
        q=np.array([np.subtract(sc(a,i)[:2],sc(b,i)[:2]) for i in bt]); print(a,'-',b,'ckpt/rare',np.round(np.subtract(sc(a,al)[:2],sc(b,al)[:2]),4),np.round(np.percentile(q,[2.5,97.5],0),3).tolist())
    for t in ('ET','CC','ED'):
        for nm,j in (('in the tissue',0),('in NET',1)):
            M=np.array([r[1][t][j] for r in R if None not in r[1][t][j]],float)
            print(t,nm,'n',len(M),'patient-median margin corr: same lineage R1~R4 %.2f, independent R1~P0 %.2f'%(np.corrcoef(M[:,0],M[:,1])[0,1],np.corrcoef(M[:,0],M[:,2])[0,1]))
