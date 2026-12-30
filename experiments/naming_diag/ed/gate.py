"""Post hoc: networks of net.py used only where P0 already shows ED. Compares with the expected-Dice cut (strict.npz). ED Dice only."""
import numpy as np
from scipy import ndimage as nd
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; OR=np.load(O+'net_in.npz')['OR']; R={a:np.load(O+f'R_{a}.npy') for a in ('point','ctx')}; S=np.load(O+'strict.npz')['V'][:,:2,3,1]; n=len(L); V=np.full((n,4),np.nan); V[:,:2]=S; s26=np.ones((3,3,3)); E=np.zeros(n)
def keep(co,s):
    r=np.zeros(len(s),bool)
    if s.sum()<400: return r
    c=co[:,s]-co[:,s].min(1)[:,None]; v=np.zeros(c.max(1)+1,bool); v[tuple(c)]=True; l,_=nd.label(v,s26); b=np.bincount(l.ravel()); b[0]=0; r[s]=(b>=400)[l][tuple(c)]; return r
for j,(k,c) in enumerate(L):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); g=z['gt']==4; E[j]=g.sum()
    if not (z['post']==4).any(): V[j,2:]=V[j,0]; continue
    p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); m=np.log(np.clip(p[4],1e-6,1)/np.clip(1-p[4],1e-6,1)); co=np.stack(np.unravel_index(z['ix'].astype(np.int64),tuple(int(s) for s in z['shape']))); xy=(co-1.5)/4-OR[j][:,None]
    for a,r in enumerate(('point','ctx')): s=keep(co,m+nd.map_coordinates(R[r][j],xy,order=1,mode='nearest')>0); V[j,2+a]=np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
bt=np.random.default_rng(1).integers(0,n,(2000,n)); f=lambda v:np.nanmean(v,0)
for a,s in enumerate(('P0','cut','point gated','ctx gated')): print(f'{s:12} ED Dice {f(V)[a]:.3f} >10 vox {np.nanmean(V[E>10,a]):.3f} FA {int(((E==0)&~np.isnan(V[:,a])).sum())}',end=' ')or [print('| minus',t,'%+.3f [%+.3f, %+.3f]'%(f(V)[a]-f(V)[b],*np.percentile([f(V[i])[a]-f(V[i])[b] for i in bt],[2.5,97.5])),end=' ') for b,t in ((0,'P0'),(1,'cut'),(2,'point'))] and print()
G=np.array([ (np.nan if np.isnan(x) else x) for x in V[:,1]]); print('ceiling of presence on top of cut: drop the 29 false alarms -> ED Dice',round(float(np.nanmean(np.where(E==0,np.nan,G))),3))
