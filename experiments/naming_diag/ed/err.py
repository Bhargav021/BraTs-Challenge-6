"""Where is ED Dice lost? P0 out-of-fold maps after D-019 post-processing. Plain per-patient ED Dice; both-empty patients are left out, as in the strict scorer."""
import json,time; from pathlib import Path
import numpy as np
L=[(k,c) for k in range(5) for c in json.loads(Path(f'configs/cv5/fold{k}.json').read_text())['val_ids']]
d=lambda a,b:np.nan if not (a.any() or b.any()) else 2*(a&b).sum()/(a.sum()+b.sum())
t=time.time(); R=[]; C=[]; CR=[]
for k,c in L:
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); g,m,raw=z['gt'],z['post'],z['raw']; E=g==4; M=m==4; i=lambda *a:np.isin(m,a); T=m>0
    v={'P0':M,'raw argmax':raw==4,'fix ED called NET':M|(E&(m==2)),'fix ED called ET/CC':M|(E&i(1,3)),'fix ED called BG':M|(E&(m==0)),'fix NET called ED':M&~(g==2),'fix BG called ED':M&~(g==0),'fix ET/CC called ED':M&~np.isin(g,(1,3)),
       'fix both NET-ED errors':(M|(E&(m==2)))&~(g==2),'all names inside P0 tumour':E&T,'true ED or nothing: drop false-alarm cases only':M if E.any() else M&False}
    R.append([d(E,x) for x in v.values()]); C.append(np.bincount(g*5+m,minlength=25).reshape(5,5)); CR.append(np.bincount(g*5+raw,minlength=25).reshape(5,5))
N=list(v); R=np.array(R); C=np.array(C); CR=np.array(CR); n=len(R); e=C[:,4].sum(1); big=e>10; rng=np.random.default_rng(0).integers(0,n,(2000,n)); np.savez('/tmp/claude-1000/s/401049168869/scratchpad/ed/err.npz',R=R,C=C,CR=CR,ids=[c for _,c in L],fold=[k for k,_ in L])
print('patients',n,'any ED',(e>0).sum(),'>10 voxels',big.sum(),'false-alarm cases',((e==0)&(C[:,:,4].sum(1)>0)).sum())
mean=lambda x:np.nanmean(x,0)
bt=np.array([mean(R[b])-mean(R[b])[0] for b in rng])
for j,s in enumerate(N): print(f'{s:48} ED Dice {mean(R)[j]:.3f}  change {mean(R)[j]-mean(R)[0]:+.3f} [{np.percentile(bt[:,j],2.5):+.3f}, {np.percentile(bt[:,j],97.5):+.3f}]  patients with >10 vox {np.nanmean(R[big,j]):.3f}')
q=C[big][:,4]/e[big][:,None]; print('true ED called BG/ET/NET/CC/ED, mean over 59:',q.mean(0).round(3),' voxel-pooled:',(C[big][:,4].sum(0)/e.sum()).round(3))
pe=C[:,:,4]; w=pe.sum(1)>0; print('predicted ED is truly BG/ET/NET/CC/ED, mean over',w.sum(),(pe[w]/pe[w].sum(1,keepdims=True)).mean(0).round(3),' voxel-pooled',(pe.sum(0)/pe.sum()).round(3))
D=R[big,0]; gap=np.nan_to_num(R[big,N.index('all names inside P0 tumour')]-D); o=np.argsort(-gap); print('Dice in the 59, sorted:',np.sort(D).round(2).tolist())
print('naming gap: top 10 / 20 / 30 patients hold',[round(gap[o[:j]].sum()/gap.sum(),2) for j in (10,20,30)],'effective n',round(gap.sum()**2/(gap**2).sum(),1))
lo=D<.2; print('patients with Dice < 0.2:',lo.sum(),'hold',round(gap[lo].sum()/gap.sum(),2),'of the gap; ED share of true tumour, median',np.round(np.median((e/C[:,1:].sum((1,2)))[big][lo]),3),'vs others',np.round(np.median((e/C[:,1:].sum((1,2)))[big][~lo]),3))
print(round(time.time()-t),'s')
