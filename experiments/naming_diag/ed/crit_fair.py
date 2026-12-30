"""Matched controls. All ED-Dice only, ED pieces <400 dropped, gate = P0 shows ED after D-019, everything fitted on the 4 other folds.
fixed t: one cut on the SAME calibrated p with the same reach as the expected-Dice cut. net rows: same, with the saved network correction r as an extra input, which removes the half-ED batch bias."""
import numpy as np,time,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as auc
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; t0=time.time(); n=len(L); K=np.array([k for k,_ in L]); s26=np.ones((3,3,3)); R={a:np.load(O+f'R_{a}.npy',mmap_mode='r') for a in ('point','ctx')}; r_=np.random.default_rng(0)
def get(j):
    k,c=L[j]; z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); shp=tuple(int(v) for v in z['shape']); co=np.stack(np.unravel_index(z['ix'].astype(np.int64),shp)); raw=z['raw']
    T=np.zeros(shp,np.float32); T[tuple(co)]=raw>0; q=[v//4 for v in shp]; T=T[:q[0]*4,:q[1]*4,:q[2]*4].reshape(q[0],4,q[1],4,q[2],4).mean((1,3,5)); o=np.round((np.argwhere(T>0).mean(0) if (T>0).any() else np.array(T.shape)/2)-16).astype(int)
    xy=(co-1.5)/4-o[:,None]; F=np.stack([*np.clip(np.log(np.clip(p,1e-6,None)),-12,0)]+[nd.map_coordinates(np.asarray(R[a][j]),xy,order=1,mode='nearest') for a in ('point','ctx')],1); return F,co,z['gt']==4,raw,(z['post']==4).any(),p[4]
X,Y,W,Q=[],[],[],[]
for j in range(n): F,co,g,raw,ga,_=get(j); s=r_.choice(len(g),min(2000,len(g)),False); X.append(F[s]); Y.append(g[s]); W.append(np.full(len(s),len(g)/len(s))); Q.append(np.full(len(s),j))
X,Y,W,Q=map(np.concatenate,(X,Y,W,Q)); COL={'P0':[0,1,2,3,4],'P0+point':[0,1,2,3,4,5],'P0+ctx':[0,1,2,3,4,6]}; M={}
for a,c in COL.items():
    M[a]=[LR(C=1,max_iter=500).fit(X[K[Q]!=k][:,c],Y[K[Q]!=k],sample_weight=(W/W.mean())[K[Q]!=k]) for k in range(5)]; h=np.empty(len(Y))
    for k in range(5): h[K[Q]==k]=M[a][k].predict_proba(X[K[Q]==k][:,c])[:,1]
    h=np.clip(h,1e-7,1-1e-7); print(a,'held-out log loss %.5f'%np.average(-np.where(Y,np.log(h),np.log(1-h)),weights=W),'AUC %.4f'%auc(Y,h,sample_weight=W),flush=True)
TS=(.1,.15,.2,.25,.3,.35,.4,.5); V=np.full((n,3,len(TS)+1),np.nan); U=np.full((n,3,len(TS)),np.nan); P=np.full(n,np.nan); E=np.zeros(n); S=np.zeros((n,2)); IO=np.zeros((n,2)); CT=np.full(n,np.nan)
def keep(co,s):
    r=np.zeros(len(s),bool)
    if s.sum()<400: return r
    c=co[:,s]-co[:,s].min(1)[:,None]; v=np.zeros(c.max(1)+1,bool); v[tuple(c)]=True; l,_=nd.label(v,s26); b=np.bincount(l.ravel()); b[0]=0; r[s]=(b>=400)[l][tuple(c)]; return r
dice=lambda g,s:np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
for j in range(n):
    F,co,g,raw,ga,p4=get(j); E[j]=g.sum(); b=keep(co,raw==4); P[j]=dice(g,b); V[j]=P[j]; U[j]=P[j]
    for a,(nm,c) in enumerate(COL.items()):
        f=M[nm][K[j]]; p=1/(1+np.exp(-(F[:,c]@f.coef_[0]+f.intercept_[0])))
        if nm=='P0': S[j]=p.sum(),p4.sum()
        for q,t in enumerate(TS):
            if ga or nm!='P0': U[j,a,q]=dice(g,keep(co,p>=t))
        if ga:
            V[j,a,:-1]=U[j,a]; o=np.sort(p)[::-1]; cu=o[(2*np.cumsum(o)/(np.arange(1,len(o)+1)+o.sum())).argmax()]; m=keep(co,p>=cu); V[j,a,-1]=dice(g,m)
            if nm=='P0': CT[j]=cu; ad=m&~b; IO[j]=(ad&(raw>0)).sum(),(ad&(raw==0)).sum()
rng=np.random.default_rng(1).integers(0,n,(2000,n)); f=lambda v:np.nanmean(v)
def rep(s,v,b): d=[f(v[i])-f(b[i]) for i in rng]; print(f'{s:46} {f(v):.4f} diff {f(v)-f(b):+.4f} [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] ED pts {f(v[E>10]):.3f} FA {int(((E==0)&np.isfinite(v)).sum())}',flush=True)
def cv(Z):
    v=np.empty(n); pk=[]
    for k in range(5): q=max(range(Z.shape[1]),key=lambda q:f(Z[K!=k,q])); v[K==k]=Z[K==k,q]; pk.append(TS[q])
    return v,pk
rep('P0',P,P); fx={}
for a,nm in enumerate(COL): v,pk=cv(V[:,a,:-1]); fx[nm]=v; rep(nm+' gated fixed t '+str(pk),v,P); rep(nm+' gated expected-Dice cut',V[:,a,-1],P)
rep('P0 expected-Dice cut minus P0 fixed t',V[:,0,-1],fx['P0']); rep('ctx fixed t minus P0 fixed t',fx['P0+ctx'],fx['P0']); rep('ctx cut minus P0 cut',V[:,2,-1],V[:,0,-1]); rep('ctx cut minus point cut',V[:,2,-1],V[:,1,-1])
for a in (1,2): v,pk=cv(U[:,a]); rep(list(COL)[a]+' UNgated fixed t '+str(pk),v,P)
G=np.isfinite(CT); print('cut value 10/50/90%',np.nanpercentile(CT,[10,50,90]).round(3),'| voxels the cut adds inside / outside P0 tumour',IO.sum(0),'| calibration, voxel sums: true',E.sum(),'calibrated',S[:,0].sum().round(),'softmax',S[:,1].sum().round(),'| log ratio predicted/true volume in 59, 10/50/90%',np.percentile(np.log(S[E>10,0]/E[E>10]),[10,50,90]).round(2)); print(round(time.time()-t0),'s')
