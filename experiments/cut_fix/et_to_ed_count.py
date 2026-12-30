import json,numpy as np,collections
RU=json.load(open('experiments/naming_diag/c_rules.json'))
ids=[c for c,_,_ in RU]; pat=collections.defaultdict(set)
for c,k,_ in RU: pat[c.rsplit('-',1)[0]].add(k)
print('cases',len(ids),'patients',len(pat),'patients in >1 fold',sum(len(v)>1 for v in pat.values()),'with CC rule',sum('3' in o for *_,o in RU))
tot=np.zeros(3,int); n=0
for c,k,_ in RU:
    z=np.load(f'experiments/probes3/runs/P0F{k}/maps/{c}.npz'); raw=z['raw']; p=z['p'].astype(np.float32); p/=np.maximum(p.sum(0),1e-12)
    lp=np.log(np.clip(p,1e-7,None)); T=raw>0; q=lp[1:,T].copy(); q[0]-=1.5; new=q.argmax(0)+1; e=raw[T]==1
    m=(e&(new==4)).sum(); tot+=(e.sum()-(e&(new==1)).sum(), m, (raw==4).sum()); n+=m>0
print('ET voxels renamed, of which to ED, P0 ED voxels:',tot.tolist(),'patients with ET->ED',n)
