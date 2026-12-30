"""Non-network arms on fixed P0 maps, ED Dice only (ED pieces under 400 voxels dropped, as D-019). Everything fitted or chosen on the 4 other folds.
offsets: ED margin added inside P0's tumour (vs NET) and outside it (vs background). expected Dice: calibrated p, per-patient cut that maximises E[Dice], then emit ED only if q*d > F*(1-q)."""
import numpy as np,time,sys,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; t=time.time(); K=np.array([k for k,_ in L]); n=len(L); s26=np.ones((3,3,3)); D=[]; dist=[]
for k,c in L:
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); lp=np.log(np.clip(p,1e-6,None)); shp=tuple(int(v) for v in z['shape'])
    co=np.stack(np.unravel_index(z['ix'].astype(np.int64),shp)); lo=co.min(1); co=co-lo[:,None]; bx=tuple(co.max(1)+1); raw=z['raw']; g=z['gt']==4
    D.append(dict(lp=lp.astype(np.float32),co=co.astype(np.int16),bx=bx,g=g,raw=raw,loc=((co[:,raw>0].mean(1)+lo)/shp)))
    if g.sum()>10:
        T=np.zeros(bx,bool); T[tuple(co)]=raw>0; m=g&(z['post']==0); dist.append(nd.distance_transform_edt(~T)[tuple(co)][m] if m.any() else np.zeros(0))
print('loaded',round(time.time()-t),'s'); a=np.concatenate(dist); print('true ED called BG: distance to raw P0 tumour, share <=1, <=2, <=4, <=8, >8 mm, voxel-pooled:',[round(float((a<=v).mean()),2) for v in (1,2,4,8)],round(float((a>8).mean()),2),'| patient mean',[round(float(np.mean([(x<=v).mean() for x in dist if len(x)>9])),2) for v in (1,2,4,8)])
def keep(d,s):
    if s.sum()<400: return np.zeros(len(s),bool)
    c=d['co'][:,s].astype(int); c-=c.min(1)[:,None]; v=np.zeros(c.max(1)+1,bool); v[tuple(c)]=True; l,m=nd.label(v,s26); b=np.bincount(l.ravel()); b[0]=0; r=np.zeros(len(s),bool); r[s]=(b>=400)[l][tuple(c)]; return r
dice=lambda g,s:np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
IN,OUT=(0,1.5,2.5,4),(0,1,2,4); GR=[(i,o) for i in IN for o in OUT]; V=np.full((n,len(GR)),np.nan)
for j,d in enumerate(D):
    T=d['raw']>0; oth=np.delete(d['lp'],4,0).max(0); m=d['lp'][4]-oth
    for q,(i,o) in enumerate(GR): V[j,q]=dice(d['g'],keep(d,m+np.where(T,i,o)>0))
e=np.array([d['g'].sum() for d in D]); rng=np.random.default_rng(1).integers(0,n,(2000,n)); fa=lambda v:int(((e==0)&~np.isnan(v)).sum())
def rep(s,v,b=V[:,0]):
    x=[np.nanmean(v[i])-np.nanmean(b[i]) for i in rng]; f=[round(float(np.nanmean(v[K==k])-np.nanmean(b[K==k])),3) for k in range(5)]
    print(f'{s:44} ED Dice {np.nanmean(v):.3f} change {np.nanmean(v)-np.nanmean(b):+.3f} [{np.percentile(x,2.5):+.3f}, {np.percentile(x,97.5):+.3f}] FA {fa(v)} | >10 vox {np.nanmean(v[e>10]):.3f} folds {f}',flush=True)
rep('P0',V[:,0]); print('grid, not cross-fitted (rows inside, columns outside)\n',np.nanmean(V,0).reshape(4,4).round(3),'\nFA\n',np.array([fa(V[:,q]) for q in range(16)]).reshape(4,4))
def cv(cols):
    v=np.empty(n); pk=[]
    for k in range(5): b=max(cols,key=lambda q:np.nanmean(V[K!=k,q])); v[K==k]=V[K==k,b]; pk.append(GR[b])
    return v,pk
for s,c in (('offset inside only',[q for q in range(16) if GR[q][1]==0]),('offset outside only',[q for q in range(16) if GR[q][0]==0]),('offset inside + outside',range(16))): v,pk=cv(c); rep(s,v); print('   picks',pk)
rep('ORACLE pair per patient',np.where((e==0)&np.isnan(V).any(1),np.nan,np.nanmax(V,1)))
r=np.random.default_rng(0); X,Y,W,Q=[],[],[],[]
for j,d in enumerate(D): N=len(d['g']); s=r.choice(N,min(2000,N),False); X.append(np.clip(d['lp'][:,s],-12,0).T); Y.append(d['g'][s]); W.append(np.full(len(s),N/len(s))); Q.append(np.full(len(s),j))
X,Y,W,Q=map(np.concatenate,(X,Y,W,Q)); P=[None]*n; best=np.zeros(n); vol=np.zeros(n); S=[None]*n
for k in range(5):
    tr=K[Q]!=k; f=LR(C=1,max_iter=500).fit(X[tr],Y[tr],sample_weight=W[tr]/W[tr].mean())
    for j in np.flatnonzero(K==k): p=1/(1+np.exp(-(np.clip(D[j]['lp'],-12,0).T@f.coef_[0]+f.intercept_[0]))); o=np.sort(p)[::-1]; ed=2*np.cumsum(o)/(np.arange(1,len(o)+1)+o.sum()); b=ed.argmax(); best[j]=ed[b]; vol[j]=np.log(o.sum()+1); S[j]=keep(D[j],p>=o[b])
E=np.array([dice(D[j]['g'],S[j]) for j in range(n)]); rep('expected-Dice cut, always emitted',E); rep('expected-Dice cut, only where P0 emits (post hoc)',np.array([dice(D[j]['g'],S[j]&bool(keep(D[j],D[j]['raw']==4).any())) for j in range(n)]))
loc=np.array([d['loc'] for d in D]); loc[:,0]=abs(loc[:,0]-.5); tv=np.array([[np.log((d['raw']>0).sum()+1)]+[np.log((d['raw']==c).sum()+1) for c in (1,3)] for d in D]); y=e>10; ok=(e==0)|y
for s,F in (('P0 amounts',np.c_[best,vol]),('+ location',np.c_[best,vol,loc]),('+ location + tumour make-up',np.c_[best,vol,loc,tv])):
    q=np.empty(n); v=E.copy()
    for k in range(5): tr=(K!=k)&ok; f=make_pipeline(StandardScaler(),LR(C=.3)).fit(F[tr],y[tr]); q[K==k]=f.predict_proba(F[K==k])[:,1]
    for k in range(5):
        i=np.flatnonzero(K==k); drop=q[i]*best[i]<=np.nanmean(V[K!=k,0])*(1-q[i]); v[i[drop]]=np.where(e[i[drop]]>0,0.,np.nan)
    print('ED present (59 vs 169) AUC',s,round(auc(y[ok],q[ok]),3),'boot',np.percentile([auc(y[ok][b],q[ok][b]) for b in np.random.default_rng(0).integers(0,ok.sum(),(500,ok.sum()))],[2.5,97.5]).round(3)); rep('expected-Dice cut + emit rule, '+s,v)
print(round(time.time()-t),'s')
