import numpy as np,sys
from scipy.stats import spearmanr,rankdata
A=np.load(sys.argv[1]);n=['vol','corefrac','maxdepth','recall','recall_core','con','con_core','con_ring','mC','mN','aucnet','auct2','clampC','clampN','sdN','t2C','t2N','hi','bgfrac']
D={k:A[:,i] for i,k in enumerate(n)};rec=D['recall'];g=np.random.default_rng(0);N=len(A)
for nm,s in (('recall<.2',rec<.2),('mid',(rec>=.2)&(rec<=.6)),('recall>.6',rec>.6)): print(nm,s.sum(),{k:round(float(np.nanmedian(v[s])),2) for k,v in D.items()})
def ps(x,y,Z):
    ok=np.isfinite(x)&np.isfinite(y)
    r=lambda v:rankdata(v[ok]);Q=np.c_[np.ones(ok.sum()),*[r(q) for q in Z]] if Z else np.ones((ok.sum(),1))
    f=lambda v:v-Q@np.linalg.lstsq(Q,v,rcond=None)[0];return np.corrcoef(f(r(x)),f(r(y)))[0,1]
def ci(x,y,Z):
    b=[ps(x[i],y[i],[q[i] for q in Z]) for i in g.integers(0,N,(1000,N))];return '%.2f [%.2f, %.2f]'%(ps(x,y,Z),*np.nanpercentile(b,[2.5,97.5]))
for c in ('con','con_core','con_ring'):
    for y in ('mC','recall','recall_core'): print(c,y,'plain',ci(D[c],D[y],[]),'| given vol,depth',ci(D[c],D[y],[D['vol'],D['maxdepth']]))
for v in ('vol','corefrac','maxdepth'): print(v,'vs recall',ci(D[v],rec,[]),'vs contrast',ci(D[v],D['con'],[]))
print('AUC net - T2W by contrast tertile (selection not on network), and by recall, and by T2W AUC')
for k in ('con','con_core','auct2','recall','vol'):
    v=D[k];q=np.nanpercentile(v,[33.3,66.7]);o=[]
    for s in (v<=q[0],(v>q[0])&(v<=q[1]),v>q[1]): o.append((int(s.sum()),round(np.median(D['aucnet'][s]),3),round(np.median(D['auct2'][s]),3),'T2W wins',int((D['auct2'][s]>D['aucnet'][s]).sum()),'recall',round(np.median(rec[s]),2)))
    print(k,o)
print('T2W wins all',(D['auct2']>D['aucnet']).sum(),'mean AUC net %.3f t2 %.3f'%(D['aucnet'].mean(),D['auct2'].mean()))
print('NET median margin pct',np.percentile(D['mN'],[5,25,50,75,95]).round(1))
