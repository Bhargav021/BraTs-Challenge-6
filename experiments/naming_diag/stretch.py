"""Critic step 1: label-free T2W stretch inside the PREDICTED tumour, same centred window, edited vs unedited. x' = med_NET + 1.5 (x - med_NET), clipped to the cap."""
import os,sys,json,time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from src.infer import B
from src.data.preprocess import load_case, normalize
from src.pp_tune import CURRENT, apply_rule
B.apply_recipe('b0'); torch.set_num_threads(3)
S=Path(__file__).parent; OUT=S/'stretch.jsonl'; t0=time.time()
d=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True); M,X=d['meta'],d['X']; ids=d['case_ids']
con={}; free=[]
for i,c in enumerate(ids):
    g=(M[:,0]==i)&(M[:,2]==1); a,b=g&(M[:,3]==3),g&(M[:,3]==2); fold=int(M[M[:,0]==i][0,1])
    if a.sum()>=50 and b.sum()>=50: con[str(c)]=(float(np.median(X[a,3])-np.median(X[b,3])),fold)
    elif not a.any(): free.append((str(c),fold))
o=sorted(con,key=lambda c:con[c][0]); rng=np.random.default_rng(0); third=len(o)//3
pick=[(c,con[c][1],'low') for c in rng.permutation(o[:third])[:16]]+[(c,con[c][1],'other') for c in rng.permutation(o[third:])[:14]]+[(*free[i],'free') for i in rng.permutation(len(free))[:20]]
done={json.loads(l)['id'] for l in open(OUT)} if OUT.exists() else set(); model=None; cur=None
for cid,k,grp in sorted(pick,key=lambda p:p[1]):
    if cid in done: continue
    if cur!=k:
        ck=torch.load(f'experiments/probes3/runs/P0F{k}/snapshots/ep072.pt',map_location='cpu',weights_only=False); B.apply_input_spec(ck['flags']['input'],None); model=B.build_model(); model.load_state_dict(ck['model'],strict=True); model.eval(); cur=k
    c=load_case(f'/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt'); img=normalize(c['image'],c['stats'],c['mask']).float(); lab=c['label'].long()
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{cid}.npz'); pr=np.zeros(lab.numel(),np.uint8); pr[z['ix']]=z['raw']; pr=torch.from_numpy(pr.reshape(lab.shape))
    ct=torch.nonzero(pr>0).float().mean(0).round().int().tolist(); lo=[min(max(0,a-64),n-128) for a,n in zip(ct,lab.shape)]
    cr=lambda v:v[(...,*(slice(a,a+128) for a in lo))]; x,L,P=cr(img)[None].clone(),cr(lab).numpy(),cr(pr); rec={'id':cid,'grp':grp}
    y=x.clone(); T=P>0; t2=x[0,3]; med=t2[P==2].median(); y[0,3]=torch.where(T,(med+1.5*(t2-med)).clamp(max=t2.max()),t2)
    with torch.no_grad():
        for n,v in (('base',x),('edit',y)):
            m=apply_rule(model(v)[1][0].argmax(0).numpy().astype(np.uint8),CURRENT)
            rec[n]={q:dict(dice=float(2*((m==e)&(L==e)).sum()/max((m==e).sum()+(L==e).sum(),1)),rec=float(((m==e)&(L==e)).sum()/max((L==e).sum(),1)),pred=int((m==e).sum()),gt=int((L==e).sum())) for q,e in (('ET',1),('CC',3),('ED',4))}
    open(OUT,'a').write(json.dumps(rec)+'\n')
R=[json.loads(l) for l in open(OUT)]; g=lambda grp,n,q,f:np.array([r[n][q][f] for r in R if r['grp'] in grp])
for grp in (('low',),('other',),('low','other')):
    for q in ('CC','ET','ED'):
        h=g(grp,'base',q,'gt')>50; a,b=g(grp,'base',q,'dice')[h],g(grp,'edit',q,'dice')[h]; bt=np.random.default_rng(0).choice(b-a,(2000,h.sum())).mean(1) if h.sum() else [0]
        print(grp,q,'n',h.sum(),'Dice %.3f > %.3f diff %+.3f [%+.3f, %+.3f]'%(a.mean(),b.mean(),(b-a).mean(),*np.percentile(bt,[2.5,97.5])),'median recall %.2f > %.2f'%(np.median(g(grp,'base',q,'rec')[h]),np.median(g(grp,'edit',q,'rec')[h])))
f=('free',); print('CC-free',len(g(f,'base','CC','pred')),'false-alarm cases',(g(f,'base','CC','pred')>0).sum(),'>',(g(f,'edit','CC','pred')>0).sum(),'new',((g(f,'base','CC','pred')==0)&(g(f,'edit','CC','pred')>0)).sum(),round(time.time()-t0),'s')
