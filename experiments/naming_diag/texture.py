"""Does fine-scale / frequency-band information name CC or ED better than network + brightness? 259 OOF patients, patient-held-out folds.
bands: difference-of-Gaussian (band-pass) energy at 3 scales per channel, local SD, depth from the predicted tumour surface. Controls: same model without them."""
import os,sys,json,time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from src.data.preprocess import load_case,normalize
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']]
def one(a):
    i,(k,cid)=a; z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); raw,gt=z['raw'],z['gt']
    p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); lp=np.log(np.clip(p,1e-6,None))
    T=np.zeros(shp,bool); T.ravel()[ix[raw>0]]=True; q=np.argwhere(T); lo=np.maximum(q.min(0)-10,0); hi=np.minimum(q.max(0)+11,shp); bx=tuple(slice(a,b) for a,b in zip(lo,hi))
    c=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); img=np.asarray(normalize(c['image'].numpy()[(slice(None),*bx)].astype(np.float32),c['stats'],c['mask'].numpy()[bx]))
    rng=np.random.default_rng(i); s=np.concatenate([rng.permutation(np.flatnonzero((raw>0)&(gt==g)))[:300] for g in (1,2,3,4)]); co=tuple(np.stack(np.unravel_index(ix[s],shp))-lo[:,None])
    F=[]
    for m in img:
        g=[m]+[nd.gaussian_filter(m,t,truncate=3) for t in (.7,1.4,2.8)]
        lows=g[3][co]; band=[(g[j]-g[j+1]) for j in range(3)]
        F.append(np.stack([m[co],nd.uniform_filter(m,3)[co],nd.uniform_filter(m,9)[co],lows]+[b[co] for b in band]+[np.log(nd.gaussian_filter(b*b,1.5,truncate=2)[co]+1e-4) for b in band],1))
    dep=nd.distance_transform_edt(T[bx])[co]
    return np.concatenate([np.full((len(s),1),i),np.full((len(s),1),k),gt[s][:,None],lp[:,s].T,np.concatenate(F,1),dep[:,None]],1).astype(np.float32)
if __name__=='__main__':
    t=time.time(); f=Path(__file__).parent/'texture.npy'
    if not f.exists():
        with Pool(3) as p: np.save(f,np.concatenate(p.map(one,list(enumerate(L)),chunksize=4)))
        print('features',round(time.time()-t),'s',flush=True)
    A=np.load(f); P,K,Y=A[:,0],A[:,1],A[:,2]; net=list(range(3,8)); low=[8+10*m+j for m in range(4) for j in range(4)]; hf=[8+10*m+j for m in range(4) for j in range(4,10)]; dep=[48]
    SETS={'net':net,'low':low,'low+bands':low+hf,'net+low':net+low,'net+low+bands':net+low+hf,'net+low+bands+depth':net+low+hf+dep}
    for nm,c in (('CC',3),('ED',4)):
        q=np.isin(Y,(c,2)); X,y,p,k=A[q],Y[q]==c,P[q],K[q]; _,inv=np.unique(np.stack([p,y]),axis=1,return_inverse=True); w=1/np.bincount(inv.ravel())[inv.ravel()]; S={}
        for n,cols in SETS.items():
            s=np.empty(len(y))
            for h in range(5):
                tr,te=k!=h,k==h; s[te]=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400)).fit(X[tr][:,cols],y[tr],logisticregression__sample_weight=w[tr]/w[tr].mean()).decision_function(X[te][:,cols])
            S[n]=s
        both=[u for u in np.unique(p) if (y[p==u]).sum()>=10 and (~y[p==u]).sum()>=10]; wi={n:np.array([roc_auc_score(y[p==u],S[n][p==u]) for u in both]) for n in S}
        ids=np.unique(p); mult=[np.bincount(b,minlength=len(ids)) for b in np.random.default_rng(0).integers(0,len(ids),(200,len(ids)))]; pi=np.searchsorted(ids,p)
        pool={n:roc_auc_score(y,S[n],sample_weight=w) for n in S}
        for n in S: print(nm,f'{n:22} pooled {pool[n]:.3f} within {wi[n].mean():.3f} n={len(both)}')
        for a,b in (('low+bands','low'),('net+low+bands','net+low'),('net+low+bands+depth','net+low+bands')):
            bt=[roc_auc_score(y,S[a],sample_weight=w*m[pi])-roc_auc_score(y,S[b],sample_weight=w*m[pi]) for m in mult]; d=wi[a]-wi[b]; bw=np.random.default_rng(0).choice(d,(2000,len(d))).mean(1)
            print('  ',nm,a,'-',b,'pooled %+.4f [%+.4f, %+.4f]'%(pool[a]-pool[b],*np.percentile(bt,[2.5,97.5])),'within %+.4f [%+.4f, %+.4f]'%(d.mean(),*np.percentile(bw,[2.5,97.5])),flush=True)
    print(round(time.time()-t),'s')
