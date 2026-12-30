import json,glob,statistics as s
R={}
for f in range(5):
    p=f'probes3/runs/P0F{f}/metrics_v18.jsonl'
    R[f]=[json.loads(l) for l in open(p)]
print('ep  lr  train_loss  val_loss  (mean 5 folds; val=1 patch per case) et net cc ed')
for a in range(0,72,6):
    def m(k):
        v=[r[k] for f in R for r in R[f][a:a+6] if r.get(k) is not None]
        return s.mean(v)
    print(a+1,a+6,*(f'{m(k):.4f}' for k in('lr','seg_loss','val_loss','dice_et','dice_net','dice_cc','dice_ed')))
for f in R: print(f,[round(s.mean(r['seg_loss'] for r in R[f][i:i+6]),3) for i in(48,54,60,66)],[round(s.mean(r['val_loss'] for r in R[f][i:i+6]),3) for i in(48,54,60,66)])
c=json.load(open('probes3/runs/P0F0/scorecard.json'));print(c.keys())
for k,v in c.items(): print(k,str(v)[:700])
