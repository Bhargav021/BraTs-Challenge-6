"""CPU kill test of the attached ED network. Rules in PRE-NET.md. ED margin' = P0 margin + upsample(r), r from a small net on 4 mm grids of scans, mirrored scans, P0 maps, place. Folds by patient."""
import numpy as np,time,os,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from texture import L
O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; t=time.time(); n=len(L); K=np.array([k for k,_ in L]); C=32
def marg(z):
    p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12); return p,np.log(np.clip(p[4],1e-6,1)/np.clip(1-p[4],1e-6,1))
def prep():
    from src.data.preprocess import load_case,normalize
    X=np.zeros((n,19,C,C,C),np.float16); Y=np.zeros((n,C,C,C),np.float16); W=np.zeros((n,C,C,C),bool); OR=np.zeros((n,3),int)
    pool=lambda a:(lambda s:a[:s[0]*4,:s[1]*4,:s[2]*4].reshape(s[0],4,s[1],4,s[2],4).mean((1,3,5)))([v//4 for v in a.shape])
    for j,(k,cid) in enumerate(L):
        z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); p,m=marg(z); N=int(np.prod(shp))
        f=lambda v,b=0.:(lambda a:(a.__setitem__(ix,v),pool(a.reshape(shp)))[1])(np.full(N,b,np.float32))
        c=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); mask=c['mask'].numpy(); im=normalize(c['image'].numpy().astype(np.float32),c['stats'],mask); im=[pool(np.asarray(v,np.float32)) for v in im]; T=f((z['raw']>0).astype(np.float32)); h=np.flatnonzero(pool(mask.astype(np.float32)).max((1,2))>.5); e=h.min()+h.max()
        mi=[v[np.clip(e-np.arange(v.shape[0]),0,v.shape[0]-1)] for v in im]; g=list(np.meshgrid(*[np.arange(s)/s-.5 for s in T.shape],indexing='ij')); g[0]=abs(g[0])
        ch=im+mi+[f(p[0],1.)]+[f(p[i]) for i in range(1,5)]+[f(m,-13.8)/5,T]+g+[np.full(T.shape,np.log(T.sum()+1)/5)]; o=np.round((np.argwhere(T>0).mean(0) if (T>0).any() else np.array(T.shape)/2)-C/2).astype(int); OR[j]=o
        a=np.maximum(o,0); b=np.minimum(o+C,T.shape); s=tuple(slice(u,v) for u,v in zip(a,b)); d=tuple(slice(u-w,v-w) for u,v,w in zip(a,b,o))
        for i,v in enumerate(ch): X[j,i][d]=v[s]
        Y[j][d]=f((z['gt']==4).astype(np.float32))[s]; W[j][d]=nd.binary_dilation(T>0)[s]
        if j%60==0: print('prep',j,round(time.time()-t),'s',flush=True)
    np.savez(O+'net_in.npz',X=X,Y=Y,W=W,OR=OR)
if not os.path.exists(O+'net_in.npz'): prep()
import torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(1); z=np.load(O+'net_in.npz')
if not os.path.exists(O+'X.npy'): np.save(O+'X.npy',z['X'])
XM=np.load(O+'X.npy',mmap_mode='r'); Y,W=(torch.from_numpy(z[k].astype(np.float32)) for k in 'YW'); OR=z['OR']; NC=XM.shape[1]
class XX:
    def __getitem__(s,i): return torch.from_numpy(np.asarray(XM[i],np.float32))
X=XX()
class U(nn.Module):
    def __init__(s,ctx):
        super().__init__(); s.ctx=ctx; k=3 if ctx else 1; c=lambda i,o,st=1:nn.Sequential(nn.Conv3d(i,o,k,st,k//2),nn.InstanceNorm3d(o,affine=True) if ctx else nn.Identity(),nn.LeakyReLU(.01))
        s.a=c(NC,8 if ctx else 16)
        if ctx: s.b,s.c,s.u,s.v=nn.Sequential(c(8,16,2),c(16,16)),nn.Sequential(c(16,32,2),c(32,32)),c(48,16),c(24,16)
        else: s.b=nn.Sequential(c(16,32),c(32,16))
        s.o=nn.Conv3d(16,1,1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x):
        a=s.a(x)
        if not s.ctx: return s.o(s.b(a))[:,0]
        b=s.b(a); up=lambda v:F.interpolate(v,scale_factor=2,mode='trilinear'); return s.o(s.v(torch.cat([up(s.u(torch.cat([up(s.c(b)),b],1))),a],1)))[:,0]
def loss(m,y,w):
    ce=(F.binary_cross_entropy_with_logits(m,y,reduction='none')*w).sum((1,2,3))/w.sum((1,2,3)).clamp(min=1); p=torch.sigmoid(m)*w; has=(y*w).sum((1,2,3))>.2; dc=1-2*(p*y).sum((1,2,3))/(p.sum((1,2,3))+(y*w).sum((1,2,3))).clamp(min=1e-3); return ce,dc,has
M=5*torch.from_numpy(np.stack([np.asarray(XM[i,13],np.float32) for i in range(n)])); RR={}
for arm,ctx in (('point',False),('ctx',True)):
    if arm=='point' and os.path.exists(O+'R_point.npy'): RR[arm]=np.load(O+'R_point.npy'); continue
    R=np.zeros((n,C,C,C),np.float32); tl=[]
    for f in range(5):
        torch.manual_seed(f); rng=np.random.default_rng(f); net=U(ctx); opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-2); S=300; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=S); tr=np.flatnonzero(K!=f); pos=tr[[bool((Y[i]*W[i]).sum()>.2) for i in tr]]; neg=np.setdiff1d(tr,pos); acc=[]
        for s in range(S):
            i=np.r_[rng.choice(pos,3,False),rng.choice(neg,3,False)]; x=X[i].clone(); x[:,:8]=x[:,:8]*torch.from_numpy(rng.uniform(.9,1.1,(6,8,1,1,1)).astype(np.float32)); y,w=Y[i],W[i]; m=M[i]
            if rng.random()<.5: x,y,w,m=x.flip(2),y.flip(1),w.flip(1),m.flip(1)
            if ctx: q=[slice(v,v+24) for v in rng.integers(0,9,3)]; x,y,w,m=x[(...,*q)],y[(...,*q)],w[(...,*q)],m[(...,*q)]
            ce,dc,h=loss(m+net(x),y,w); l=ce.mean()+dc[h].mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            if s>=S-100:
                with torch.no_grad(): c0,d0,_=loss(m,y,w); acc.append([l.item(),(c0.mean()+d0[h].mean()).item()])
        net.eval()
        with torch.no_grad(): te=np.flatnonzero(K==f); R[te]=torch.cat([net(X[i:i+1]) for i in te]).numpy()
        tl.append(np.mean(acc,0)); print(arm,f,'train loss last 100 steps %.3f, P0 %.3f'%tuple(tl[-1]),round(time.time()-t),'s',flush=True)
    RR[arm]=R; np.save(O+f'R_{arm}.npy',R)
def ho(R): ce,dc,h=loss(M+R,Y,W); return ce.numpy(),np.where(h,dc.numpy(),np.nan)
for a,r in (('P0',0.),*[(a,torch.from_numpy(r)) for a,r in RR.items()]): c,d=ho(r); print('held out',a,'CE %.4f soft Dice loss %.4f sum %.4f'%(c.mean(),np.nanmean(d),c.mean()+np.nanmean(d)))
np.savez(O+'net_out.npz',**RR); s26=np.ones((3,3,3)); V=np.full((n,3),np.nan); E=np.zeros(n)
def keep(co,s):
    r=np.zeros(len(s),bool)
    if s.sum()<400: return r
    c=co[:,s]-co[:,s].min(1)[:,None]; v=np.zeros(c.max(1)+1,bool); v[tuple(c)]=True; l,_=nd.label(v,s26); b=np.bincount(l.ravel()); b[0]=0; r[s]=(b>=400)[l][tuple(c)]; return r
for j,(k,cid) in enumerate(L):
    q=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); p,m=marg(q); co=np.stack(np.unravel_index(q['ix'].astype(np.int64),tuple(int(s) for s in q['shape']))); g=q['gt']==4; E[j]=g.sum(); xy=(co-1.5)/4-OR[j][:,None]
    for a,s in enumerate([q['raw']==4]+[m+nd.map_coordinates(RR[r][j],xy,order=1,mode='nearest')>0 for r in ('point','ctx')]): s=keep(co,s); V[j,a]=np.nan if not(g.any() or s.any()) else 2*(g&s).sum()/(g.sum()+s.sum())
bt=np.random.default_rng(1).integers(0,n,(2000,n)); mn=lambda v:np.nanmean(v,0)
for a,s in enumerate(('P0','point','ctx')): d=[mn(V[b])[a]-mn(V[b])[0] for b in bt]; print(f'{s:6} ED Dice {mn(V)[a]:.3f} change {mn(V)[a]-mn(V)[0]:+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}] FA {int(((E==0)&~np.isnan(V[:,a])).sum())} | >10 vox {np.nanmean(V[E>10,a]):.3f} folds',[round(float(mn(V[K==f])[a]-mn(V[K==f])[0]),3) for f in range(5)])
d=[mn(V[b])[2]-mn(V[b])[1] for b in bt]; print('ctx - point %+.3f [%+.3f, %+.3f]'%(mn(V)[2]-mn(V)[1],*np.percentile(d,[2.5,97.5]))); print(round(time.time()-t),'s')
