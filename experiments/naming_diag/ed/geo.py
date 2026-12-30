"""Geometry and wide context at the SAME sampled voxels as texture.npy (seed = patient index). All from P0's prediction and the scans, never from labels."""
import numpy as np,time,warnings; warnings.simplefilter('ignore')
from scipy import ndimage as nd
from texture import L
from src.data.preprocess import load_case,normalize
A=np.load('experiments/naming_diag/texture.npy'); O='/tmp/claude-1000/s/401049168869/scratchpad/ed/'; t=time.time(); out=[]; t0=0
G=['depth','depth/max','dist ET','dist CC','dist centroid/r','tumour frac s3','tumour frac s8','|x-mid|','y','z','head depth','side sign']
def pool(a,f=4): s=tuple(n//f*f for n in a.shape); a=a[:s[0],:s[1],:s[2]]; return a.reshape(s[0]//f,f,s[1]//f,f,s[2]//f,f).mean((1,3,5))
for i,(k,cid) in enumerate(L):
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); ix=z['ix'].astype(np.int64); shp=tuple(int(s) for s in z['shape']); raw,gt=z['raw'],z['gt']; p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12)
    rng=np.random.default_rng(i); s=np.concatenate([rng.permutation(np.flatnonzero((raw>0)&(gt==g)))[:300] for g in (1,2,3,4)]); co=np.stack(np.unravel_index(ix[s],shp)); row=A[t0:t0+len(s)]; t0+=len(s)
    assert (row[:,0]==i).all() and (row[:,2]==gt[s]).all()
    c=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); mask=c['mask'].numpy().astype(bool); img=np.asarray(normalize(c['image'].numpy().astype(np.float32),c['stats'],mask),np.float32)
    lab=np.zeros(shp,np.uint8); lab.ravel()[ix]=raw; T=lab>0; q=np.argwhere(T); lo=np.maximum(q.min(0)-4,0); bx=tuple(slice(a,b) for a,b in zip(lo,q.max(0)+5)); cb=tuple(co-lo[:,None])
    dep=nd.distance_transform_edt(T[bx]); r=(3*T.sum()/(4*np.pi))**(1/3); far=lambda m:(nd.distance_transform_edt(~m)[cb] if m.any() else np.full(len(s),60.)).clip(0,60)
    x4=np.stack([pool(m) for m in img]); m4=pool(mask.astype(np.float32)); T4=pool(T.astype(np.float32)); at=lambda v,xy=co:nd.map_coordinates(v,(xy-1.5)/4,order=1,mode='nearest')
    h=np.argwhere(m4>.5); a,b=h.min(0),h.max(0)+1; u=x4[1]*(m4>.5); best=max(np.arange(a[0]+b[0]-7,a[0]+b[0]+7),key=lambda e:np.corrcoef(*[w.ravel() for w in (lambda idx:(u[idx],u[e-idx]))(np.arange(max(0,e-u.shape[0]+1),min(u.shape[0],e+1)))])[0,1])   # midline: mirror x -> best-x at 4 mm
    mid=best*2+1.5+0.; mir=co.copy().astype(float); mir[0]=2*mid-co[0]; cen=q.mean(0); n1=nd.gaussian_filter
    geo=[dep[cb],dep[cb]/dep.max(),far(lab[bx]==1),far(lab[bx]==3),np.linalg.norm(co-cen[:,None],axis=0)/r,at(n1(T4,.75)),at(n1(T4,2)),abs(co[0]-mid)/80,(co[1]/4-a[1])/(b[1]-a[1]),(co[2]/4-a[2])/(b[2]-a[2]),at(nd.distance_transform_edt(m4>.5)),np.sign((co[0]-mid)*(cen[0]-mid))]
    P=np.zeros((5,int(np.prod(shp))),np.float32); P[0]=1; P[:,ix]=p; P4=np.stack([pool(v.reshape(shp)) for v in P]); wide=[at(n1(v,sg)) for v in P4 for sg in (1,2,4)]+[at(n1(v,sg)) for v in x4 for sg in (2,4)]
    mi=[at(v,mir) for v in x4]; wide+=mi+[at(v)-w for v,w in zip(x4,mi)]; wide+=[np.full(len(s),v[T].mean()) for v in img]+[np.full(len(s),v) for v in p[1:].sum(1)/p[1:].sum()]+[np.full(len(s),np.log(T.sum()))]
    out.append(np.stack(geo+wide,1).astype(np.float32))
    if i%40==0: print(i,round(time.time()-t),'s',flush=True)
np.save(O+'geo.npy',np.concatenate(out)); print(np.concatenate(out).shape,A.shape,round(time.time()-t),'s')
