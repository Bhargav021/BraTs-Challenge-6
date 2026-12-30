"""(1) Are ED-called-NET errors a border-label effect? Distance of true ED voxels to the nearest true core voxel (ET/NET/CC). (2) ED Dice of B0 snapshots on val. (3) B0 val against P0 OOF on the same patients."""
import json,glob,numpy as np
from scipy import ndimage as nd
from texture import L
A=[];M=[]
for k,c in L:
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); g=z['gt']
    if (g==4).sum()<=10: continue
    shp=tuple(int(v) for v in z['shape']); co=np.stack(np.unravel_index(z['ix'].astype(np.int64),shp)); T=g>0; lo=co[:,T].min(1); hi=co[:,T].max(1)+1; G=np.zeros(hi-lo,np.uint8); G[tuple(co[:,T]-lo[:,None])]=g[T]; core=(G>0)&(G<4)
    d=nd.distance_transform_edt(~core) if core.any() else np.full(G.shape,99.); e=g==4; q=d[tuple(co[:,e]-lo[:,None])]; bad=z['post'][e]==2; hit=z['post'][e]==4
    A.append([(e.sum())]+[bad.sum()]+[(bad&(q<=v)).sum() for v in (1.5,2.5,4.5)]+[(q<=v).sum() for v in (1.5,2.5,4.5)]+[(hit&(q<=v)).sum() for v in (1.5,2.5,4.5)])
A=np.array(A,float); w=A[:,1]>50; print('patients',len(A),'with >50 ED-called-NET voxels',w.sum()); print('share of ED-called-NET errors within 1/2/4 voxels of true core: patient mean',(A[w,2:5]/A[w,1:2]).mean(0).round(2),'pooled',(A[:,2:5].sum(0)/A[:,1].sum()).round(2)); print('share of ALL true ED in the same bands: patient mean',(A[w,5:8]/A[w,:1]).mean(0).round(2),'pooled',(A[:,5:8].sum(0)/A[:,0].sum()).round(2))
B=glob.glob('experiments/b0/selection_d018/sel/ep*/scorecard.json'); P={}
for k in range(5): P.update(json.load(open(f'experiments/probes3/runs/P0F{k}/scorecard.json'))['cases'])
e=np.load(W:='/tmp/claude-1000/s/401049168869/scratchpad/ed/err.npz'); gv=dict(zip(e['ids'],e['C'][:,4].sum(1))); f=lambda x:0. if x is None else x
for b in sorted(B):
    c=json.load(open(b))['cases']; i=[q for q in c if gv[q]>10]; print(b.split('/')[-2],'n',len(i),'val ED Dice in patients >10 vox %.3f'%np.mean([f(c[q]['ED']['global_dice']) for q in i]),'P0 same patients %.3f'%np.mean([f(P[q]['ED']['global_dice']) for q in i]))
v=np.array([gv[c] for _,c in L]); p=np.array([f(P[c]['ED']['global_dice']) for _,c in L]); z=(v>10)&(p<.01); print('P0 zero patients',z.sum(),'with <=400 vox',(z&(v<=400)).sum(),'>400',(z&(v>400)).sum(),'; non-zero with <=400',((v>10)&(v<=400)&(p>=.01)).sum())
