"""1) Why 22 of 59 ED patients score 0, and whether a label-free patient sign separates them from false alarms. 2) Label-noise check: gain of cut / ctx net with voxels within 2 of the true ED border left out."""
import numpy as np,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as auc
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; n=len(L); K=np.array([k for k,_ in L]); s26=np.ones((3,3,3)); R=np.load(O+'R_ctx.npy'); r=np.random.default_rng(0)
def get(k,c):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); return z,p,np.log(np.clip(p,1e-6,None))
X,Y,W,Q=[],[],[],[]
for j,(k,c) in enumerate(L): z,p,lp=get(k,c); N=lp.shape[1]; s=r.choice(N,min(2000,N),False); X.append(np.clip(lp[:,s],-12,0).T); Y.append(z['gt'][s]==4); W.append(np.full(len(s),N/len(s))); Q.append(np.full(len(s),j))
X,Y,W,Q=map(np.concatenate,(X,Y,W,Q)); F=[(lambda t:LR(C=1,max_iter=500).fit(X[t],Y[t],sample_weight=W[t]/W[t].mean()))(K[Q]!=k) for k in range(5)]
def comp(c,s):
    v=np.zeros(c.max(1)+1,bool); v[tuple(c)]=s; l,_=nd.label(v,s26); l=l[tuple(c)]; b=np.bincount(l,minlength=1); b[0]=0; return l,b
dice=lambda g,s:np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
N1=['log soft ED volume','max p_ED','log raw ED voxels','log largest raw piece','mean p_ED in raw ED','log tumour volume','raw ED share of tumour','share of ET','share of CC']; f=[]; info=[]; D=np.full((n,3,2),np.nan)
for j,(k,c) in enumerate(L):
    z,p,lp=get(k,c); g,raw,post=z['gt']==4,z['raw'],z['post']==4; shp=tuple(int(v) for v in z['shape']); co=np.stack(np.unravel_index(z['ix'].astype(np.int64),shp)); lo=co.min(1); cc=co-lo[:,None]; E=raw==4; T=raw>0; l,b=comp(cc,E)
    f.append([np.log1p(p[4].sum()),p[4].max(),np.log1p(E.sum()),np.log1p(b.max()),p[4][E].mean() if E.any() else 0,np.log1p(T.sum()),E.sum()/max(T.sum(),1),(raw==1).sum()/max(T.sum(),1),(raw==3).sum()/max(T.sum(),1)]); info.append([g.sum(),E.sum(),(E&g).sum(),post.sum(),(post&g).sum(),b.max()])
    if g.sum()<=10: continue
    new=[post]*3
    if post.any():
        pc=1/(1+np.exp(-(np.clip(lp,-12,0).T@F[k].coef_[0]+F[k].intercept_[0]))); o=np.sort(pc)[::-1]; cut=pc>=o[(2*np.cumsum(o)/(np.arange(1,len(o)+1)+o.sum())).argmax()]
        A=np.zeros(shp,np.float32); A[tuple(co[:,T])]=1; A=A[tuple(slice(0,v//4*4) for v in shp)]; A=A.reshape(shp[0]//4,4,shp[1]//4,4,shp[2]//4,4).mean((1,3,5)); OR=np.round(np.argwhere(A>0).mean(0)-16).astype(int)
        net=lp[4]-np.log(np.clip(1-p[4],1e-6,1))+nd.map_coordinates(R[j],(co-1.5)/4-OR[:,None],order=1,mode='nearest')>0
        new=[post]+[(lambda lb:(lb[1]>=400)[lb[0]])(comp(cc,s)) for s in (cut,net)]
    v=np.zeros(cc.max(1)+9,bool); q=tuple(cc+4); v[q]=g; far=np.where(v,nd.distance_transform_edt(v),nd.distance_transform_edt(~v))[q]>2
    for a,s in enumerate(new): D[j,a]=dice(g,s),dice(g&far,s&far)
f,I=np.array(f),np.array(info); np.savez(O+'zero.npz',f=f,I=I,D=D); big=I[:,0]>10; d0=big&(I[:,4]==0); fa=(I[:,0]==0)&(I[:,3]>0); rem=(I[:,0]==0)&(I[:,1]>0)&(I[:,3]==0)
print('zero patients',d0.sum(),'| no raw ED',(d0&(I[:,1]==0)).sum(),'| raw ED all removed after post',(d0&(I[:,1]>0)&(I[:,3]==0)).sum(),'of which touched true ED',(d0&(I[:,2]>0)&(I[:,3]==0)).sum(),'| ED left but wrong place',(d0&(I[:,3]>0)).sum(),'of which raw touched true ED',(d0&(I[:,3]>0)&(I[:,2]>0)).sum(),'| true voxels quartiles',np.percentile(I[d0,0],[0,25,50,75,100]).astype(int))
rd=2*I[:,2]/np.maximum(I[:,0]+I[:,1],1); print('raw (unfiltered) ED Dice in the zero patients, sorted',np.sort(rd[d0]).round(2).tolist(),'mean',rd[d0].mean().round(3)); print('false-alarm patients',fa.sum(),'ED-free with raw ED fully removed',rem.sum())
z0=d0&(I[:,1]>0)&(I[:,3]==0)
for nm,a,b in (('zero vs false alarm',d0,fa),('zero with removed raw ED vs ED-free with removed raw ED',z0,rem),('found ED vs false alarm',big&~d0,fa)):
    x=np.r_[f[a],f[b]]; y=np.r_[np.ones(a.sum()),np.zeros(b.sum())]; au=np.array([auc(y,x[:,i]) for i in range(9)]); m=abs(au-.5); pm=[max(abs(auc(yy,x[:,i])-.5) for i in range(9)) for yy in (r.permutation(y) for _ in range(500))]
    print(nm,int(a.sum()),'vs',int(b.sum()),dict(zip(N1,au.round(2).tolist())),'| best, p after correction for 9 signs %.3f'%((np.array(pm)>=m.max()).mean()))
B=np.flatnonzero(big); bt=r.integers(0,len(B),(2000,len(B)))
for a,s in ((1,'cut'),(2,'ctx net gated')):
    for q,t in ((0,'all voxels'),(1,'without 2 voxels each side of true ED border')): x=np.nan_to_num(D[B,a,q])-np.nan_to_num(D[B,0,q]); print(f'{s:14}{t:46} change in the 59: {x.mean():+.3f} [{np.percentile(x[bt].mean(1),2.5):+.3f}, {np.percentile(x[bt].mean(1),97.5):+.3f}] up {(x>.005).sum()} down {(x<-.005).sum()} top 3 hold {np.sort(x)[-3:].sum()/max(x.sum(),1e-9):.2f} of net gain')
