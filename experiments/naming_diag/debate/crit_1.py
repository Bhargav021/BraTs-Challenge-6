"""Contrast finding (S2, S3): size, partial volume, label, clamp, selection. CC only, all true voxels, exact (no sampling)."""
import json,sys,time;t00=time.time()
import random
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score as auc
from src.data.preprocess import load_case,normalize
R=Path('.');B=Path('/home/bhargav/BraTS2025/cache_v2/base');out=[]
L=[(k,c) for k in range(5) for c in json.loads((R/f'configs/cv5/fold{k}.json').read_text())['val_ids']];random.Random(0).shuffle(L);seen=0
for k,cid in L:
        if time.time()-t00>48: break
        seen+=1
        z=np.load(R/f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz');g=z['gt']
        if (g==3).sum()<50 or (g==2).sum()<50: continue
        shp=tuple(int(s) for s in z['shape']);ix=z['ix'].astype(np.int64);c=load_case(B/f'{cid}.pt')
        x=normalize(c['image'].numpy().reshape(4,-1)[:,ix].astype(np.float32),c['stats'],c['mask'].numpy().reshape(-1)[ix])
        x=np.asarray(x);hi=((np.asarray(c['stats']['hi'])-np.asarray(c['stats']['mean']))/np.asarray(c['stats']['std']))[3]
        G=np.zeros(int(np.prod(shp)),np.uint8);G[ix]=g;G=G.reshape(shp);cc=G==3;bx=tuple(slice(max(a-6,0),b+7) for a,b in zip(*(lambda q:(q.min(0),q.max(0)))(np.argwhere(G>0))));e1=np.zeros(shp,np.float32);e2=np.full(shp,99,np.float32);e1[bx]=nd.distance_transform_edt(cc[bx]);e2[bx]=nd.distance_transform_edt(~cc[bx])
        d=e1.ravel()[ix];dn=e2.ravel()[ix]
        p=np.log(np.clip(z['p'].astype(np.float32),1e-7,None));m=p[3]-p[2];raw=z['raw'];C=g==3;N=g==2;t=x[3]
        core=C&(d>=2);far=N&(dn>3);ring=N&(dn<=3);T=raw>0;a=C&T;b=N&T
        med=lambda s:np.median(t[s]) if s.sum()>=20 else np.nan
        out.append([C.sum(),core.sum()/C.sum(),d[C].max(),(raw[C]==3).mean(),(raw[core]==3).mean() if core.sum()>=20 else np.nan,
          med(C)-med(N),med(core)-med(far),med(C)-med(ring),np.median(m[C]),np.median(m[N]),
          auc(C[C|N],m[C|N]),auc(C[C|N],t[C|N]),(t[C]>=hi-1e-3).mean(),(t[N]>=hi-1e-3).mean(),t[N].std(),med(C),med(N),hi,(raw[C]==0).mean()])
A=np.array(out,float);np.save(sys.argv[1],A);print('n',len(A),'cases seen',seen,round(time.time()-t00))
