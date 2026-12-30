"""Does geometry or wide context name ED vs NET beyond P0's output? Voxels inside P0's tumour, 5 patient folds, each patient-class weighs 1. Control: same columns shuffled inside the patient (keeps patient level, kills position)."""
import numpy as np,time,warnings; warnings.simplefilter('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score as auc
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; A=np.load('experiments/naming_diag/texture.npy'); G=np.load(O+'geo.npy'); t=time.time()
q=np.isin(A[:,2],(2,4)); A,G=A[q],G[q]; p,k,y=A[:,0].astype(int),A[:,1],A[:,2]==4; rng=np.random.default_rng(0)
sh=np.arange(len(y)); [sh.__setitem__(np.flatnonzero(p==u),rng.permutation(np.flatnonzero(p==u))) for u in np.unique(p)]
net,geo,ctx,mir,lev=A[:,3:8],G[:,:12],G[:,12:35],G[:,35:43],G[:,43:]
S={'net':net,'geo only':geo,'net+geo':np.c_[net,geo],'net+ctx':np.c_[net,ctx],'net+mirror':np.c_[net,mir],'net+level':np.c_[net,lev],'net+all':np.c_[net,G],'net+all shuffled':np.c_[net,G[sh]]}
_,inv=np.unique(np.stack([p,y]),axis=1,return_inverse=True); w=1/np.bincount(inv.ravel())[inv.ravel()]
both=[u for u in np.unique(p) if y[p==u].sum()>=10 and (~y[p==u]).sum()>=10]; B=[np.flatnonzero(p==u) for u in both]; n=p.max()+1; M=[np.bincount(b,minlength=n) for b in rng.integers(0,n,(300,n))]
R={}
for m in ('LR','HGB'):
    for s,X in S.items():
        o=np.empty(len(y))
        for h in range(5):
            tr,te=k!=h,k==h
            f=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=300)).fit(X[tr],y[tr],logisticregression__sample_weight=w[tr]/w[tr].mean()) if m=='LR' else H(max_iter=80,learning_rate=.06,max_leaf_nodes=8,min_samples_leaf=300,l2_regularization=10).fit(X[tr],y[tr],sample_weight=w[tr]/w[tr].mean())
            o[te]=f.decision_function(X[te])
        wi=np.array([auc(y[b],o[b]) for b in B]); R[m,s]=(wi,o); r=R[m,'net']
        line=f'{m:4}{s:18} pooled {auc(y,o,sample_weight=w):.3f} within {wi.mean():.3f}'
        if s!='net':
            bt=[auc(y,o,sample_weight=w*c[p])-auc(y,r[1],sample_weight=w*c[p]) for c in M]; d=wi-r[0]; bw=rng.choice(d,(2000,len(d))).mean(1)
            line+=f' | minus net: pooled {auc(y,o,sample_weight=w)-auc(y,r[1],sample_weight=w):+.3f} [{np.percentile(bt,2.5):+.3f}, {np.percentile(bt,97.5):+.3f}] within {d.mean():+.3f} [{np.percentile(bw,2.5):+.3f}, {np.percentile(bw,97.5):+.3f}]'
        print(line,round(time.time()-t),'s',flush=True)
print('patients with both',len(both),'ED voxel patients',len(np.unique(p[y])))
