"""Kill test for border-tolerant ED labels: refit an ED-vs-NET readout on P0's frozen inner features with (a) all training voxels, (b) voxels within 1 voxel of the true ED-NET border left out, (c) as many random voxels left out. Same held-out patients (5-fold inside each P0 fold)."""
import glob,json,numpy as np,torch,torch.nn.functional as F,warnings; warnings.simplefilter('ignore')
from pathlib import Path
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
from src.data.preprocess import load_case
torch.set_num_threads(1); D=[]
for f in sorted(glob.glob('experiments/naming_diag/feats/*.npz')):
    z=np.load(f); y=z['y']
    if (y==4).sum()<5 or (y==2).sum()<5: continue
    k,cid=int(Path(f).name[0]),Path(f).stem[2:]; lab=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt')['label'].long(); m=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); pr=np.zeros(lab.numel(),np.uint8); pr[m['ix']]=m['raw']; pr=torch.from_numpy(pr.reshape(lab.shape))
    pad=[v for d in reversed(lab.shape) for v in (max(0,128-d)//2,max(0,128-d)-max(0,128-d)//2)]; lab,pr=F.pad(lab,pad),F.pad(pr,pad); ct=torch.nonzero(pr>0).float().mean(0).round().int().tolist(); b=[min(max(0,a-64),d-128) for a,d in zip(ct,lab.shape)]; s=tuple(slice(a,a+128) for a in b); L,P=lab[s],pr[s]
    g=torch.Generator().manual_seed(0); idx=torch.cat([(v:=torch.nonzero((L==q)&(P>0)))[torch.randperm(len(v),generator=g)[:120]] for q in range(1,5)]); assert (L[tuple(idx.T)].numpy()==y).all(); i=tuple(idx.numpy().T); G=L.numpy()
    d=np.where(y==4,nd.distance_transform_edt(G!=2)[i],nd.distance_transform_edt(G!=4)[i]); u=(y==2)|(y==4); D.append((k,{l:z[l][u] for l in ('dec2','dec1','dec0','logit')},y[u]==4,d[u]<=1.5))
print('patients',len(D),'border share ED %.2f NET %.2f'%(np.mean([b[y].mean() for _,_,y,b in D]),np.mean([b[~y].mean() for _,_,y,b in D])),flush=True)
for l in ('logit','dec0','dec1','dec2'):
    S={a:[None]*len(D) for a in 'abc'}
    for k in range(5):
        I=[i for i,d in enumerate(D) if d[0]==k]; o=np.random.default_rng(0).permutation(len(I))
        for h in range(5):
            te=[I[j] for j in o[h::5]]; tr=[i for i in I if i not in te]
            if not te: continue
            for a in 'abc':
                X,Y,w=[],[],[]
                for i in tr:
                    _,f,y,b=D[i]
                    for v in (True,False):
                        m=y==v; r=b&m
                        if a=='b': m=m&~b
                        if a=='c': q=np.flatnonzero(m); m=np.zeros(len(y),bool); m[np.random.default_rng(i).permutation(q)[r.sum():]]=True
                        if m.sum()>=5: X.append(f[l][m]); Y.append(y[m]); w.append(np.full(m.sum(),1/m.sum()))
                X,Y,w=map(np.concatenate,(X,Y,w))
                for v in (True,False): w[Y==v]/=w[Y==v].sum()
                c=make_pipeline(StandardScaler(),LR(C=.01 if X.shape[1]>20 else 1,max_iter=1000)).fit(X,Y,logisticregression__sample_weight=w*len(w))
                for i in te: S[a][i]=c.decision_function(D[i][1][l])
    def wi(a,inn): return np.array([auc(d[2][m],s[m]) if (m:=(~d[3] if inn else np.ones(len(d[2]),bool))).any() and 0<d[2][m].mean()<1 else np.nan for d,s in zip(D,S[a])])
    for inn in (0,1):
        A={a:wi(a,inn) for a in 'abc'}; t=f'{l:6}'+(' interior voxels' if inn else ' all voxels     ')+' within-patient AUC all %.3f'%np.nanmean(A['a']); ok=np.flatnonzero(np.isfinite(A['a'])); rb=np.random.default_rng(0).choice(ok,(2000,len(ok)))
        for a,b in (('b','a'),('b','c')): x=A[a]-A[b]; t+=f" | {'border out minus '+('all' if b=='a' else 'random out')} {np.nanmean(x):+.3f} [{np.percentile(np.nanmean(x[rb],1),2.5):+.3f}, {np.percentile(np.nanmean(x[rb],1),97.5):+.3f}]"
        print(t,'n',len(ok),flush=True)
