"""Exploratory, read-only: per-layer features of the out-of-fold P0 network, one 128^3 patch centred on the predicted tumour."""
import os,sys,json,time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(3)
if 'FOLDS' not in os.environ:   # two independent shards at once; 2 x 3 threads stays inside the laptop limit
    import subprocess
    ps=[subprocess.Popen([sys.executable,*sys.argv],env={**os.environ,'FOLDS':f}) for f in (('0,1,2','4,3') if int([l for l in open('/proc/meminfo') if 'MemAvailable' in l][0].split()[1])>8e6 else ('0,1,2,3,4',))]
    sys.exit(max(q.wait() for q in ps))
R=Path('/home/bhargav/BraTS2025/BraTs-Challenge-6'); OUT=Path(sys.argv[1]); LIM=int(sys.argv[2]) if len(sys.argv)>2 else None
from src.infer import B
from src.data.preprocess import load_case, normalize
B.apply_recipe('b0'); torch.set_num_threads(3)
def crop(full,lo): return full[(...,*(slice(a,a+128) for a in lo))]
t0=time.time(); n=0
for k in map(int,os.environ['FOLDS'].split(',')):
    model=None
    ids=json.loads((R/f'configs/cv5/fold{k}.json').read_text())['val_ids']
    done=len(list(OUT.glob(f'{k}_*.npz')))
    for cid in ids:
        if done>=16: break
        f=OUT/f'{k}_{cid}.npz'
        if f.exists(): continue
        g_=np.load(R/f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz')['gt']
        if max((g_==3).sum(),(g_==4).sum())<=10: continue
        if LIM and n>=LIM: sys.exit()
        if model is None:
            ck=torch.load(R/f'experiments/probes3/runs/P0F{k}/snapshots/ep072.pt',map_location='cpu',weights_only=False)
            B.apply_input_spec(ck['flags']['input'],None); model=B.build_model(); model.load_state_dict(ck['model'],strict=True); model.eval()
        c=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); img=normalize(c['image'],c['stats'],c['mask']).float(); lab=c['label'].long()
        z=np.load(R/f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); pr=np.zeros(lab.numel(),np.uint8); pr[z['ix']]=z['raw']; pr=torch.from_numpy(pr.reshape(lab.shape))
        pad=[v for d in reversed(lab.shape) for v in (max(0,128-d)//2,max(0,128-d)-max(0,128-d)//2)]
        img,lab,pr=F.pad(img,pad),F.pad(lab,pad),F.pad(pr,pad)
        ct=torch.nonzero(pr>0).float().mean(0).round().int().tolist()
        base=[min(max(0,a-64),d-128) for a,d in zip(ct,lab.shape)]
        x=crop(img,base)[None]; L=crop(lab,base); P=crop(pr,base)
        g=torch.Generator().manual_seed(0)
        idx=torch.cat([(v:=torch.nonzero((L==q)&(P>0)))[torch.randperm(len(v),generator=g)[:120]] for q in range(1,5)])
        feats={}; hs=[]
        def at(t): 
            s=128//t.shape[2]; i=(idx//s).unbind(1); return t[0][:,i[0],i[1],i[2]].T.float().numpy().astype(np.float32)
        def hook(name): return lambda m,i,o: feats.__setitem__(name,at(o))
        st={}
        for j,e in enumerate(model.enc): hs.append(e.register_forward_hook(hook(f'enc{j}')))
        for j,d in enumerate(model.dec): hs.append(d.register_forward_hook(hook(f'dec{len(model.dec)-1-j}')))
        # statistics that InstanceNorm removes (first norm layer of stages 0 and 1)
        for j in (0,1,2):
            nl=[m for m in model.enc[j].modules() if isinstance(m,torch.nn.InstanceNorm3d)][0]
            hs.append(nl.register_forward_hook(lambda m,i,o,j=j: st.__setitem__(f'in{j}',np.concatenate([i[0].mean((2,3,4))[0].numpy(),i[0].std((2,3,4))[0].numpy()]))))
        with torch.no_grad():
            t1=time.time(); lg=model(x)[1]; print('fwd',round(time.time()-t1,1),end=' ')
            for h in hs: h.remove()
            out={'raw':at(torch.cat([x,F.avg_pool3d(x,3,1,1),F.avg_pool3d(x,9,1,4)],1)),'logit':at(lg),'y':L[tuple(idx.T)].numpy().astype(np.uint8),'gtvox':np.bincount(lab.numpy().ravel(),minlength=5),**feats,**st}
            # same voxels, shifted patch: does the InstanceNorm context move the tissue margin?
            if n%8==0:
                for s in (-24,24):
                    lo=[min(max(0,b+s),d-128) for b,d in zip(base,lab.shape)]; j=idx+torch.tensor(base)-torch.tensor(lo); ok=((j>=8)&(j<120)).all(1)
                    l2=model(crop(img,lo)[None])[1][0]; r=np.full((len(idx),5),np.nan,np.float32); jj=j[ok].unbind(1); r[ok.numpy()]=l2[:,jj[0],jj[1],jj[2]].T.numpy(); out[f'shift{s}']=r
        np.savez(f,**out); n+=1; done+=1
        print(k,cid,round(time.time()-t0),flush=True)
