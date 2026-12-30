import json
from collections import defaultdict
C={}
for f in range(5): C.update(json.load(open(f'probes3/runs/P0F{f}/scorecard.json'))['cases'])
print(len(C))
for t in('ET','CC','ED'):
    rows=[]
    for c,d in C.items():
        r=d[t]; v=sum(l['vox'] for l in r['lesions'])
        if r['gt_any'] or r['pred_any']: rows.append((v,r['global_dice'],r['pred_any']))
    n=len(rows); tot=sum(1-r[1] for r in rows)
    print(t,'scored',n,'dice %.3f'%(sum(r[1] for r in rows)/n))
    for lo,hi,nm in((0,0,'false alarm'),(1,10,'speck1-10'),(11,400,'11-400'),(401,2000,'401-2000'),(2001,10000,'2001-10000'),(10001,10**9,'>10000')):
        q=[r for r in rows if lo<=r[0]<=hi]
        if q:
            z=[r for r in q if r[1]<.01]
            print('  %-12s n %3d meanDice %.3f share_of_lost %.2f zeros %d drop_in_mean %.3f'%(nm,len(q),sum(r[1] for r in q)/len(q),sum(1-r[1] for r in q)/tot,len(z),sum(1-r[1] for r in q)/n))
