"""Does B0 fit ED in patients it was TRAINED on, and are those the patients P0 fails on out of fold? Scorecards only."""
import json,numpy as np
A=json.load(open('experiments/b0/scorecards/train_ep090_post/scorecard.json'))['cases']; R=json.load(open('experiments/b0/scorecards/train_ep090_raw/scorecard.json'))['cases']; V=json.load(open('experiments/b0/scorecards/val_ep090_post/scorecard.json'))['cases']
P={}
for k in range(5): P.update(json.load(open(f'experiments/probes3/runs/P0F{k}/scorecard.json'))['cases'])
vol=lambda d:sum(l['vol_mm3'] for l in d['lesions'] if l.get('vol_mm3'))
z=lambda d:0. if d is None else d
for t,m in (('ET',10),('CC',10),('ED',10)):
    e=np.load('/tmp/claude-1000/s/401049168869/scratchpad/ed/err.npz'); C=e['C']; i={'ET':1,'CC':3,'ED':4}[t]; gv=dict(zip(e['ids'],C[:,i].sum(1)))
    ids=[c for c in A if gv[c]>m]; a=np.array([z(A[c][t]['global_dice']) for c in ids]); r=np.array([z(R[c][t]['global_dice']) for c in ids]); o=np.array([z(P[c][t]['global_dice']) for c in ids])
    b=np.random.default_rng(0).integers(0,len(ids),(2000,len(ids))); lo=o<.05
    print(t,'n',len(ids),'trained-on Dice post %.3f raw %.3f'%(a.mean(),r.mean()),'P0 OOF same patients %.3f'%o.mean(),'gap %.3f'%(a-o).mean(),np.percentile((a-o)[b].mean(1),[2.5,97.5]).round(3),'| trained-on Dice<.2:',(a<.2).sum(),'raw',(r<.2).sum(),'| OOF zero n',lo.sum(),'their trained-on Dice',a[lo].mean().round(3),'median',np.median(a[lo]).round(3),'others',a[~lo].mean().round(3),'corr',np.corrcoef(a,o)[0,1].round(2))
    if t=='ED':
        for c,x,y,w in sorted(zip(ids,a,r,o),key=lambda q:q[3]): print(f'  vol {gv[c]:6d} trained {x:.2f} raw {y:.2f} OOF {w:.2f}')
    f=[c for c in A if gv[c]==0]; print('   tissue-free: false alarm trained-on',sum(A[c][t]['pred_any'] for c in f),'P0 OOF',sum(P[c][t]['pred_any'] for c in f),'of',len(f))
