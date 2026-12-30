import numpy as np
from scipy.stats import spearmanr
z=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True)
M=z['meta'];X=z['X'];C=list(z['cols']);print(C,np.unique(M[:,2]),np.unique(M[:,3]))
net=[i for i,c in enumerate(C) if not c.startswith(('z_','rel'))];print([C[i] for i in net],np.median(X[:,net],0))
r=M[:,2]==M[:,2].min()   # first region
print('region0 used',M[:,2].min())
zi=[C.index(c) for c in C if c.startswith('z_')]
L=X[:,net]
def marg(c):   # log p_c - log p_NET ; columns must be log p in class order
    return L[:,ci[c]]-L[:,ci[2]]
ci={}
for c,n in ((0,'bg'),(1,'et'),(2,'net'),(3,'cc'),(4,'ed')):
    for j,i in enumerate(net):
        if C[i].lower().split('_')[-1]==n: ci[c]=j
ci={k:k for k in range(5)}
rng=np.random.default_rng(0)
def ridge(A,y,l=3.):
    k=np.arange(len(y))%5;k=rng.permutation(k);p=np.zeros(len(y))
    for f in range(5):
        t=k!=f;m,s=A[t].mean(0),A[t].std(0)+1e-6;B=(A-m)/s;b=np.linalg.solve(B[t].T@B[t]+l*np.eye(B.shape[1]),B[t].T@(y[t]-y[t].mean()));p[~t]=B[~t]@b+y[t].mean()
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
for c,nm in ((3,'CC'),(4,'ED'),(1,'ET')):
    mg=marg(c);R=[]
    for i in range(259):
        a=r&(M[:,0]==i);p=a&(M[:,3]==c);q=a&(M[:,3]==2)
        if p.sum()<50 or q.sum()<50: continue
        u,v=mg[p],mg[q]
        g=np.quantile(np.r_[u,v],np.linspace(.01,.99,99));wp,wn=M[p,4][0],M[q,4][0]
        tp=(u[:,None]>g).mean(0);fp=(v[:,None]>g).mean(0)
        dice=2*tp*wp/(wp+tp*wp+fp*wn)
        t0=(u>0).mean();f0=(v>0).mean()
        R.append([np.median(u),np.median(v),g[np.argmax(tp-fp)],g[np.argmax(dice)],2*t0*wp/(wp+t0*wp+f0*wn),dice.max(),np.log(wp),np.log(wp/wn),*np.median(X[q][:,zi],0),*np.median(X[p][:,zi],0),*(np.median(X[p][:,zi],0)-np.median(X[q][:,zi],0))])
    R=np.array(R);print('\n',nm,'patients',len(R))
    print(' balanced cut p10/50/90',np.percentile(R[:,2],[10,50,90]).round(1),' Dice cut',np.percentile(R[:,3],[10,50,90]).round(1))
    print(' voxel Dice CC-vs-NET at cut 0 %.3f, own Dice cut %.3f'%(R[:,4].mean(),R[:,5].mean()))
    for k,n in ((0,'med margin in tissue'),(1,'med margin in NET'),(3,'Dice cut')):
        y=R[:,k];print(' ',n,'SD %.1f'%y.std(),'rho log volume %.2f'%spearmanr(y,R[:,6])[0],'rho log(vol/NET) %.2f'%spearmanr(y,R[:,7])[0],
          'rho NET z',[round(spearmanr(y,R[:,8+j])[0],2) for j in range(4)],'rho tissue-NET contrast',[round(spearmanr(y,R[:,16+j])[0],2) for j in range(4)],
          'xfit R2: NET z %.2f, tissue z %.2f, contrast %.2f, contrast+logvol %.2f'%tuple(np.mean([ridge(R[:,s],y) for _ in range(20)]) for s in ([8,9,10,11],[12,13,14,15],[16,17,18,19],[16,17,18,19,6])))
