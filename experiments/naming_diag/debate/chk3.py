import numpy as np
from scipy.stats import spearmanr
z=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True);M=z['meta'];X=z['X'];r=M[:,2]==0;M,X=M[r],X[r]
S={}
for c,nm in ((3,'CC'),(4,'ED'),(1,'ET')):
    R=[]
    for i in range(259):
        a=M[:,0]==i;p=a&(M[:,3]==c);q=a&(M[:,3]==2)
        if p.sum()<50 or q.sum()<50: continue
        g=X[:,7+c]-X[:,9];S.setdefault(nm,set()).add(i)
        R.append([(g[p]>0).mean(),np.median(g[p]),np.median(g[q]),*(np.median(X[p,:4],0)-np.median(X[q,:4],0)),np.percentile(X[p,3],90)-np.percentile(X[p,3],10)])
    R=np.array(R);lo,hi=R[:,0]<.2,R[:,0]>.6
    print(nm,'n',len(R),'recall<0.2:',lo.sum(),'recall>0.6:',hi.sum())
    b=np.random.default_rng(0)
    for j,k in enumerate(('t1c','t1n','t2f','t2w')):
        y=R[:,3+j];bs=[spearmanr(y[s],R[s,1])[0] for s in b.integers(0,len(R),(500,len(R)))]
        print('  contrast',k,'low-recall median %.2f'%np.median(y[lo]),'high-recall %.2f'%np.median(y[hi]),'p10/p90 %.2f %.2f'%tuple(np.percentile(y,[10,90])),'rho with margin %.2f [%.2f, %.2f]'%(spearmanr(y,R[:,1])[0],*np.percentile(bs,[2.5,97.5])))
    A=np.c_[np.ones(len(R)),R[:,2]];co=np.linalg.lstsq(A,R[:,1],rcond=None)[0];res=R[:,1]-A@co
    print('  tissue margin on NET margin: slope %.2f R2 %.2f'%(co[1],1-res.var()/R[:,1].var()))
print('CC or ED patients',len(S['CC']|S['ED']))
