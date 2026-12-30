"""Is 'gain must survive without 2 voxels each side of the true ED border' a fair test? Power against a KNOWN true improvement, and rescoring under altered ED borders. 59 ED patients, plain ED Dice."""
import numpy as np,time,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegression as LR
from texture import L
t0=time.time(); n=len(L); K=np.array([k for k,_ in L]); s26=np.ones((3,3,3)); r=np.random.default_rng(0)
def get(j):
    k,c=L[j]; z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); return z,np.log(np.clip(p,1e-6,None))
X,Y,W,Q=[],[],[],[]
for j in range(n): z,lp=get(j); N=lp.shape[1]; s=r.choice(N,min(2000,N),False); X.append(np.clip(lp[:,s],-12,0).T); Y.append(z['gt'][s]==4); W.append(np.full(len(s),N/len(s))); Q.append(np.full(len(s),j))
X,Y,W,Q=map(np.concatenate,(X,Y,W,Q)); F=[(lambda t:LR(C=1,max_iter=500).fit(X[t],Y[t],sample_weight=W[t]/W[t].mean()))(K[Q]!=k) for k in range(5)]
def keep(v): l,_=nd.label(v,s26); b=np.bincount(l.ravel()); b[0]=0; return (b>=400)[l]
dice=lambda g,s:0. if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
FR=(.05,.1,.2); ARM=['cut','+1.5']+[f'known-true fix of {int(100*f)}% of missed ED' for f in FR]; VIEW=['all voxels','drop 1','drop 2','random border jitter','ED grown 1','ED shrunk 1']; R=[]; info=[]; AD=np.zeros((2,2,3))
for j in range(n):
    z,lp=get(j); g,raw,post=z['gt'],z['raw'],z['post']
    if (g==4).sum()<=10: continue
    f=F[K[j]]; pc=1/(1+np.exp(-(np.clip(lp,-12,0).T@f.coef_[0]+f.intercept_[0]))); o=np.sort(pc)[::-1]; cut=pc>=o[(2*np.cumsum(o)/(np.arange(1,len(o)+1)+o.sum())).argmax()]; q=lp[1:].copy(); q[3]+=1.5; off=(raw>0)&(q.argmax(0)==3)
    if not (post==4).any(): cut=post==4
    co=np.stack(np.unravel_index(z['ix'].astype(np.int64),tuple(int(v) for v in z['shape']))); u=(g==4)|(post==4)|cut|off; lo=co[:,u].min(1)-6; hi=co[:,u].max(1)+7; ins=((co>=lo[:,None])&(co<hi[:,None])).all(0); i=tuple(co[:,ins]-lo[:,None])
    vol=lambda v:(lambda a:(a.__setitem__(i,v[ins]),a)[1])(np.zeros(hi-lo,bool))
    G,P=vol(g==4),vol(post==4); S=[P,keep(vol(cut)) if (post==4).any() else P,keep(vol(off))]; sd=np.where(G,nd.distance_transform_edt(G),-nd.distance_transform_edt(~G)); miss=G&~P
    nz=nd.gaussian_filter(r.standard_normal(G.shape),2)[miss]  # spatially smooth pick, blind to the distance from the border
    for fr in FR: a=P.copy(); m=np.zeros(miss.sum(),bool); m[np.argsort(-nz)[:round(fr*len(nz))]]=True; a[miss]=m; S.append(a)
    jit=[]
    for _ in range(4): h=nd.gaussian_filter(r.standard_normal(G.shape),2); jit.append(sd-np.sign(sd)*.5+h/h.std()>0)
    row=[]
    for s in S: row.append([dice(G,s)]+[dice(G&(abs(sd)>d),s&(abs(sd)>d)) for d in (1,2)]+[np.mean([dice(x,s) for x in jit]),dice(sd>-1.01,s),dice(sd>1.01,s)])
    R.append(row); info.append([G.sum(),(sd>1).sum(),(sd>2).sum(),np.mean([dice(G,x) for x in jit])])
    for a in (0,1):
        ad,rm=S[a+1]&~P,P&~S[a+1]
        for b,m in enumerate((ad,rm)): AD[a,b]+=[(m&(sd>2)).sum(),(m&(abs(sd)<=2)).sum(),(m&(sd<-2)).sum()]
        if a==0: pass
R,I=np.array(R),np.array(info); m=len(R); bt=np.random.default_rng(0).integers(0,m,(4000,m))
print('patients',m,'| share of true ED within 2 voxels of its border: pooled %.2f patient mean %.2f; within 1: pooled %.2f mean %.2f'%(1-I[:,2].sum()/I[:,0].sum(),1-(I[:,2]/I[:,0]).mean(),1-I[:,1].sum()/I[:,0].sum(),1-(I[:,1]/I[:,0]).mean()),'| no true ED left after drop 2:',(I[:,2]==0).sum(),'under 100 voxels left:',(I[:,2]<100).sum(),'| jittered against original ED Dice %.2f'%I[:,3].mean())
print('P0 Dice per view',dict(zip(VIEW,R[:,0].mean(0).round(3))))
for a,s in enumerate(ARM):
    for v,t in enumerate(VIEW): x=R[:,a+1,v]-R[:,0,v]; c=np.percentile(x[bt].mean(1),[2.5,97.5]); print(f'{s:36}{t:22}{x.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] sd {x.std():.3f}',flush=True)
for a in (0,1): print(ARM[a],'added voxels: deep true ED / within 2 of border / deep not ED',AD[a,0].astype(int),'removed',AD[a,1].astype(int))
print(round(time.time()-t0),'s')
np.savez('/tmp/claude-1000/s/401049168869/scratchpad/ed/crit_band.npz',R=R,I=I)
for a in (1,2):
    for v in (0,2): x=np.sort(R[:,a,v]-R[:,0,v]); print('influence',ARM[a-1],VIEW[v],'mean %.4f without top 1 %.4f without top 3 %.4f | up %d down %d'%(x.mean(),x[:-1].mean(),x[:-3].mean(),(x>.005).sum(),(x<-.005).sum()))
for v in (0,2,5): x=R[:,2,v]-R[:,1,v]; print('+1.5 minus cut',VIEW[v],'%+.4f'%x.mean(),np.percentile(x[bt].mean(1),[2.5,97.5]).round(4))
rt=(R[:,3,2]-R[:,0,2]).mean()/(R[:,3,0]-R[:,0,0]).mean(); s=(R[:,1,2]-R[:,0,2]).std()/m**.5; e=.0217*rt
from math import erf
print('share of a true gain that survives drop 2: %.2f; so expected for the cut %.4f, SE %.4f, chance the lower bound is above 0: %.2f'%(rt,e,s,.5*(1+erf((e/s-1.96)/2**.5))))
