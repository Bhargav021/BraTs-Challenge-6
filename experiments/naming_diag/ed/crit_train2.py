"""Cheap kill tests for training-side ideas. A: bound of border-softening. B: pressure on ED under region targets. C: does the patient's brightness explain P0's ED margin shift (needed for appearance randomisation to work)?"""
import numpy as np,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict,KFold
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; n=len(L); D=np.full((n,3),np.nan); E=np.zeros(n)
dice=lambda g,s:np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
for j,(k,c) in enumerate(L):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); g,m=z['gt'],z['post']; E[j]=(g==4).sum(); D[j]=dice(g==4,m==4)
    if E[j]<=10 or not (g==2).any(): continue
    T=(g>0)|(m>0); co=np.stack(np.unravel_index(z['ix'].astype(np.int64),tuple(int(v) for v in z['shape']))); lo=co[:,T].min(1); q=tuple(co[:,T]-lo[:,None]); G=np.zeros(co[:,T].max(1)+1-lo,np.uint8); G[q]=g[T]
    de=nd.distance_transform_edt(G!=4)[q]; dn=nd.distance_transform_edt(G!=2)[q]; gt,mt=g[T],m[T]; sw=((gt==4)&(mt==2))|((gt==2)&(mt==4))
    for a,r in enumerate((1.5,2.5)): x=mt.copy(); f=sw&(np.where(gt==4,dn,de)<=r); x[f]=gt[f]; D[j,a+1]=dice(gt==4,x==4)
b=E>10; print('A ED Dice, >10 vox: P0 / ED-NET swaps within 1 / 2 voxels of the true ED-NET border forgiven',np.nanmean(D[b],0).round(3),'| all',np.nanmean(D,0).round(3),'| 12 large zeros',np.nanmean(D[(E>400)&(D[:,0]<.01)],0).round(3))
C=np.load(O+'err.npz')['C']; ed=C[:,4].sum(1); tc=C[:,1:4].sum((1,2)); w=ed>10; pen=ed/(2*tc+ed); print('B loss for calling ALL ED core. TC Dice term, median over 59: %.3f, large zeros %.3f; ED Dice term: 1.0 (then averaged over classes)'%(np.median(pen[w]),np.median(pen[(ed>400)&(D[:,0]<.01)])))
X=np.load('experiments/naming_diag/texture.npy',mmap_mode='r'); pid=X[:,0].astype(int); gt=X[:,2]; mar=np.clip(X[:,7]-X[:,5],-15,15); ints=X[:,8:8+52]; col=[13*i for i in range(4)] if False else None
nf=(X.shape[1]-9)//4; sm=np.stack([X[:,8+nf*i+3] for i in range(4)],1); print('texture columns',X.shape[1],'per scan',nf)
def med(l,v): return np.array([np.median(v[(pid==p)&(gt==l)],0) if ((pid==p)&(gt==l)).sum()>=20 else np.full(v.shape[1:],np.nan) for p in range(n)])
ME,MN,SE,SN=med(4,mar),med(2,mar),med(4,sm),med(2,sm)
def r2(F,y,s):
    ok=np.isfinite(y)&np.isfinite(F).all(1); F,y=F[ok],y[ok]; o=[]
    for r in range(20): p=cross_val_predict(make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,3,9))),F,y,cv=KFold(5,shuffle=True,random_state=r)); o.append(1-((y-p)**2).sum()/((y-y.mean())**2).sum())
    print('C',s,'n',ok.sum(),'cross-validated R2 %.2f (repeat sd %.2f)'%(np.mean(o),np.std(o)))
r2(SE,ME,'margin at true ED from ED brightness'); r2(SN,ME,'margin at true ED from NET brightness'); r2(np.c_[SE,SN],ME,'margin at true ED from both'); r2(SE-SN,ME,'margin at true ED from ED minus NET brightness'); r2(SN,MN,'margin at true NET from NET brightness'); r2(np.log(ed+1)[:,None],ME,'margin at true ED from log ED volume'); r2(np.log(ed/(ed+tc)+1e-4)[:,None],ME,'margin at true ED from ED share of tumour')
