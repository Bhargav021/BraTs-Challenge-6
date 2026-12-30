import numpy as np
from sklearn.metrics import roc_auc_score as auc
z=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True);M=z['meta'];X=z['X'];r=M[:,2]==0;M,X=M[r],X[r]
for c,nm in ((3,'CC'),(4,'ED')):
    R=[]
    for i in range(259):
        a=M[:,0]==i;p=a&(M[:,3]==c);q=a&(M[:,3]==2)
        if p.sum()<50 or q.sum()<50: continue
        s=p|q;g=X[s,7+c]-X[s,9];y=M[s,3]==c;t=X[s,3]
        R.append([(g[y]>0).mean(),auc(y,g),auc(y,t),(g[y]>0).sum()])
    R=np.array(R)
    for n,m in (('recall<0.2',R[:,0]<.2),('0.2-0.6',(R[:,0]>=.2)&(R[:,0]<=.6)),('>0.6',R[:,0]>.6)):
        print(nm,n,m.sum(),'within-patient AUC net median %.3f, T2W alone %.3f'%tuple(np.median(R[m,1:3],0)),'patients with >=20 sampled true seeds',(R[m,3]>=20).sum())
