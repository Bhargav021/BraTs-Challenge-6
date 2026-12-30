"""Sampled voxels in predicted tumour, weighted back to true counts (n_all/n_sampled). CC/ED/ET vs NET margin only."""
import numpy as np
from scipy.stats import spearmanr
z=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True);M=z['meta'];X=z['X'];r=M[:,2]==0;M,X=M[r],X[r]
for c,nm in ((3,'CC'),(4,'ED'),(1,'ET')):
    mg=X[:,7+c]-X[:,9];w=M[:,4]/M[:,5];P=[]
    for i in range(259):
        a=M[:,0]==i
        if a.sum()<50: continue
        g=mg[a];y=M[a,3]==c;ww=w[a];o=np.argsort(g);q=g[o][np.searchsorted(np.cumsum(ww[o]),.95*ww.sum())]
        P.append((M[a,1][0],q,g,y,ww))
    f=np.array([p[0] for p in P]);q95=np.array([p[1] for p in P]);n=np.array([p[4][p[3]].sum() for p in P]);pos=n>50;ab=n==0
    u=np.array([np.median(p[2][p[3]]) if h else np.nan for p,h in zip(P,pos)]);v=np.array([np.median(p[2][~p[3]]) if (~p[3]).any() else np.nan for p in P])
    ok=pos&~np.isnan(v);print('\n',nm,'present',pos.sum(),'absent',ab.sum(),'| corr(median margin tissue, median margin rest) pearson %.2f spearman %.2f'%(np.corrcoef(u[ok],v[ok])[0,1],spearmanr(u[ok],v[ok])[0]),'SD %.1f %.1f'%(u[ok].std(),v[ok].std()))
    cuts=np.arange(-12,6.1,1.);D=np.zeros((len(P),len(cuts)));A=np.zeros_like(D)
    for i,p in enumerate(P):
        for j,k in enumerate(cuts):
            s=p[2]>k;ps=p[4][s].sum();D[i,j]=2*p[4][s&p[3]].sum()/max(ps+n[i],1);A[i,j]=ps>50
    j0=np.argmin(abs(cuts));print(' cut 0 Dice %.3f FA %d/%d | own best cut %.3f'%(D[pos,j0].mean(),A[ab,j0].sum(),ab.sum(),D[pos].max(1).mean()))
    T=np.arange(-6,8.1,1.)
    def pick(t): return [(q95>t0) for t0 in T]
    out=np.zeros(len(P));fa=np.zeros(len(P));ch=[]
    best=lambda S,tr:max(((S(a,b)[0][tr&pos].mean(),a,b) for a in T for b in range(len(cuts)) if S(a,b)[1][tr&ab].sum()<=A[tr&ab,j0].sum()),default=(0,99,j0))
    def S(a,b):
        h=q95>a;return np.where(h,D[:,b],D[:,j0]),np.where(h,A[:,b],A[:,j0])
    for k in range(5):
        tr=f!=k;_,a,b=best(S,tr);d,x=S(a,b);out[~tr]=d[~tr];fa[~tr]=x[~tr];ch.append((float(a),float(cuts[b])))
    dd=(out-D[:,j0])[pos];bt=np.random.default_rng(0).choice(dd,(2000,len(dd))).mean(1)
    print(' presence-gated cut, cross-fitted: Dice %.3f diff %+.3f [%.3f, %.3f] FA %d | (gate, cut) per fold'%(out[pos].mean(),dd.mean(),*np.percentile(bt,[2.5,97.5]),fa[ab].sum()),ch)
