"""Per layer: held-out AUC of a linear readout, patient-level CV inside each fold (each fold has its own network)."""
import os,sys,glob,json,warnings
os.environ['OMP_NUM_THREADS']='1'
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Pool
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
D=[(int(Path(f).name[0]),np.load(f)) for f in sorted(glob.glob(sys.argv[1]+'/*.npz'))]
D=[(k,{a:z[a] for a in z.files}) for k,z in D]
L=['raw','enc0','enc1','enc2','enc3','enc4','enc5','dec4','dec3','dec2','dec1','dec0','logit','dec0+raw','logit+raw']
def feat(d,l): return np.concatenate([d[a] for a in l.split('+')],1)
def job(a):
    l,c=a; S,Y,P,K=[],[],[],[]
    for k in range(5):
        F=[(i,d) for i,(kk,d) in enumerate(D) if kk==k]
        order=np.random.default_rng(0).permutation(len(F))
        for h in range(5):
            te=set(order[h::5]); X,y,w=[],[],[]
            for j,(i,d) in enumerate(F):
                if j in te: continue
                for v in (c,2):
                    m=d['y']==v
                    if m.sum()>=5: X.append(feat(d,l)[m]); y.append(np.full(m.sum(),v==c)); w.append(np.full(m.sum(),1/m.sum()))
            X,y,w=map(np.concatenate,(X,y,w)); 
            for v in (True,False): w[y==v]/=w[y==v].sum()
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=.01 if X.shape[1]>20 else 1,max_iter=1000)).fit(X,y,logisticregression__sample_weight=w*len(w))
            for j in te:
                i,d=F[j]
                for v in (c,2):
                    m=d['y']==v
                    if m.sum()>=5: S.append(clf.decision_function(feat(d,l)[m])); Y.append(np.full(m.sum(),v==c)); P.append(np.full(m.sum(),i)); K.append(np.full(m.sum(),k))
    S,Y,P,K=map(np.concatenate,(S,Y,P,K))
    pooled=np.mean([roc_auc_score(Y[K==k],S[K==k]) for k in range(5)])
    wi={int(p):roc_auc_score(Y[P==p],S[P==p]) for p in np.unique(P) if 0<Y[P==p].mean()<1}
    return l,c,pooled,wi
if __name__=='__main__':
    print('cases',len(D)); jobs=[(l,c) for c in (3,4) for l in L]
    with Pool(3) as p: R=p.map(job,jobs,chunksize=1)
    B={(l,c):w for l,c,_,w in R}
    for l,c,a,w in R:
        ref=B[('logit',c)]; dd=np.array([w[p]-ref[p] for p in w]); b=np.random.default_rng(0).choice(dd,(2000,len(dd))).mean(1)
        print('CC' if c==3 else 'ED',f'{l:10} pooled {a:.3f} | within-patient mean {np.mean(list(w.values())):.3f} n={len(w)} | minus logit {dd.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}]')
    sh=[(d['logit'],d['shift-24'],d['shift24'],d['y']) for _,d in D if 'shift24' in d]
    for c in (3,4):
        dl=[];sd=[]
        for a,s1,s2,y in sh:
            m=np.isin(y,(c,2))
            if (y==c).sum()<5: continue
            t=np.stack([(q[:,c]-q[:,2])[m] for q in (a,s1,s2)]); dl.append(np.nanmedian(np.abs(np.nanmean(t[1:]-t[0],1)))); sd.append(np.nanstd(t[0]))
        print('patch shift 24 voxels: whole-patient offset of margin, median',np.round(np.median(dl),2),'voxel SD of margin',np.round(np.median(sd),2),'cases',len(dl)) if dl else None
