"""Can patient-relative level features fix the level? Cross-fitted by fold; same learner with and without them. Exploratory.
abs = 4 margins to NET + 4 raw z; lev = patient-level quantiles of the margins; rel = margin and T2W standardised inside the predicted tumour."""
import numpy as np,sys,time
from sklearn.ensemble import HistGradientBoostingClassifier as H
t=time.time();z=np.load('experiments/probes3/t_check/auc/features.npz');M=z['meta'];X=z['X'];r=M[:,2]==0;M,X=M[r],X[r]
rng=np.random.default_rng(0);k=rng.random(len(M))<np.minimum(1,500/M[:,5]);M,X=M[k],X[k];w=M[:,4]/np.minimum(M[:,5],500.)
mg=X[:,[8,10,11,7]]-X[:,[9]];Z=X[:,:4];P,ii=np.unique(M[:,0],return_inverse=True);n=len(P);f=np.array([M[ii==i,1][0] for i in range(n)])
rel=np.zeros((len(M),6),np.float32);lev=np.zeros((len(M),9),np.float32);wt=np.zeros(len(M))
src=np.c_[mg[:,:3],Z[:,[0,2,3]]]
def wq(v,u,q): o=np.argsort(v);c=np.cumsum(u[o]);return v[o][np.minimum(np.searchsorted(c,np.array(q)*c[-1]),len(v)-1)]
for i in range(n):
    a=ii==i;wt[a]=w[a]/w[a].sum();Q=np.array([wq(src[a,j],w[a],[.05,.5,.95]) for j in range(6)]);rel[a]=(src[a]-Q[:,1])/np.maximum(Q[:,2]-Q[:,0],.5);lev[a]=Q[:3].ravel()
F={'abs':np.c_[mg,Z],'abs+lev':np.c_[mg,Z,lev],'abs+rel':np.c_[mg,Z,rel],'rel only':rel}
def dice(s,y): 
    I=np.bincount(ii,w*(s&y),n);return 2*I/np.maximum(np.bincount(ii,w*s,n)+np.bincount(ii,w*y,n),1)
for c,nm,j in ((3,'CC',1),(4,'ED',2)):
    y=M[:,3]==c;ny=np.bincount(ii,w*y,n);pos=ny>50;ab=ny==0;b0=X[:,7:12].argmax(1)==c;D0=dice(b0,y);ct=[np.median(X[y&(ii==i),3])-np.median(X[(M[:,3]==2)&(ii==i),3]) if pos[i] and ((M[:,3]==2)&(ii==i)).any() else np.nan for i in range(n)];low=np.array(ct)<np.nanquantile(ct,1/3)
    fa=lambda s:int((np.bincount(ii,w*s,n)[ab]>50).sum());print(nm,'n',pos.sum(),'P0 Dice %.3f low-contrast third %.3f FA %d'%(D0[pos].mean(),D0[pos&low].mean(),fa(b0)),flush=True);O={}
    for a,G in F.items():
        s=np.zeros(len(y),bool)
        for k in range(5):
            tr=f[ii]!=k;inn=(ii%2==0)
            h=[H(max_iter=60,max_leaf_nodes=8,learning_rate=.1,early_stopping=False,random_state=0).fit(G[tr&(inn==e)],y[tr&(inn==e)],sample_weight=wt[tr&(inn==e)]*1e3) for e in (True,False)]
            p=np.where(inn,h[1].predict_proba(G)[:,1],h[0].predict_proba(G)[:,1]);T=np.arange(.1,.8,.1)
            q=(h[0].predict_proba(G[~tr])[:,1]+h[1].predict_proba(G[~tr])[:,1])/2
            pt=pos&(f!=k);s[~tr]=q>T[np.argmax([dice(p>u,y)[pt].mean()-.0 for u in T])]
        O[a]=dice(s,y);d=(O[a]-D0)[pos];bs=np.random.default_rng(0).choice(d,(2000,len(d))).mean(1);e=(O[a]-O['abs'])[pos];be=np.random.default_rng(0).choice(e,(2000,len(e))).mean(1)
        print(f'  {a:9} Dice {O[a][pos].mean():.3f} vs P0 {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] vs abs {e.mean():+.3f} [{np.percentile(be,2.5):+.3f}, {np.percentile(be,97.5):+.3f}] low third {O[a][pos&low].mean():.3f} FA {fa(s)} t{time.time()-t:.0f}',flush=True)
