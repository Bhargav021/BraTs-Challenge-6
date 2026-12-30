import numpy as np,json,glob,os,random
S='/tmp/claude-1000/s/782365771010/scratchpad/dkfz/'
R='experiments/probes3/runs/'
P={};V={}
for f in range(5): P.update(json.load(open(R+f'P0F{f}/scorecard.json'))['cases'])
for i in range(5):
  for g in sorted(glob.glob(R+f'P0F{i}/preds/*PED*.npz')):
    z=np.load(g);gt=z['gt'];r=z['pred_raw'];p=z['pred_post'];q={}
    for t,l in(('ET',1),('CC',3),('ED',4)):
      G=gt==l;A=r==l;B=p==l;n=int(G.sum())
      q[t]=dict(n=n,raw=int(A.sum()),post=int(B.sum()),dr=2*int((A&G).sum())/max(1,n+int(A.sum())),dp=2*int((B&G).sum())/max(1,n+int(B.sum())))
    V[os.path.basename(g)[:-4]]=q
D={}
for t in('nnUNetPlans','nnUNetResEncUNetMPlans'):
  D[t]={c['prediction_file'].split('/')[-1][:19]:c['metrics'] for f in range(5) for c in json.load(open(S+f'nnUNetTrainer__{t}__3d_fullres.f{f}.json'))['metric_per_case']}
A,B=D.values();ids=sorted(P);L={'ET':'1','CC':'3','ED':'4'}
json.dump(V,open('/tmp/claude-1000/s/458763519572/scratchpad/v.json','w'))
def boot(v,seed=0):
  v=np.array(v);b=v[np.random.default_rng(seed).integers(0,len(v),(4000,len(v)))].mean(1);return '%.3f [%.3f, %.3f]'%(v.mean(),*np.percentile(b,[2.5,97.5]))
for t in L:
  l=L[t];pos=[i for i in ids if V[i][t]['n']>10];neg=[i for i in ids if V[i][t]['n']==0];big=[i for i in pos if V[i][t]['n']>400]
  print('\n',t,'check post dice vs scorecard',max(abs(V[i][t]['dp']-(P[i][t]['global_dice'] or 0)) for i in pos))
  for nm,s in(('tissue',pos),('>400',big)):
    print(' ',nm,len(s),'P0 post %.3f raw %.3f | plain %.3f M %.3f'%tuple(np.mean(x) for x in([V[i][t]['dp'] for i in s],[V[i][t]['dr'] for i in s],[A[i][l]['Dice'] for i in s],[B[i][l]['Dice'] for i in s])),'| plain-raw',boot([A[i][l]['Dice']-V[i][t]['dr'] for i in s]),'| plain-post',boot([A[i][l]['Dice']-V[i][t]['dp'] for i in s]))
  print('  FA any: raw P0',sum(V[i][t]['raw']>0 for i in neg),'post',sum(V[i][t]['post']>0 for i in neg),'plain',sum(A[i][l]['n_pred']>0 for i in neg),'M',sum(B[i][l]['n_pred']>0 for i in neg))
  def allD(f,g):
    x=[f(i) for i in ids if V[i][t]['n']+g(i)>0];return '%.3f n%d'%(np.mean(x),len(x))
  print('  all-patient strict Dice: post',allD(lambda i:V[i][t]['dp'],lambda i:V[i][t]['post']),'raw',allD(lambda i:V[i][t]['dr'],lambda i:V[i][t]['raw']),'plain',allD(lambda i:A[i][l]['Dice'] or 0,lambda i:A[i][l]['n_pred']),'M',allD(lambda i:B[i][l]['Dice'] or 0,lambda i:B[i][l]['n_pred']))
  print('  volume pred/true pooled in tissue pts: post %.2f raw %.2f plain %.2f M %.2f'%tuple(sum(x)/sum(V[i][t]['n'] for i in pos) for x in([V[i][t]['post'] for i in pos],[V[i][t]['raw'] for i in pos],[A[i][l]['n_pred'] for i in pos],[B[i][l]['n_pred'] for i in pos])))
# --- vote vs own-volume gate
def table(drop,idx,t):
  s=[[],[],[]]
  for i in idx:
    c=P[i][t]
    d=c['pred_any'] and drop(i,t)
    if d:
      n=V[i][t]['n']
      if n==0: continue
      v=(0. if any(q['vox']>10 for q in c['lesions']) else None,0.,0.)   # scorer: only specks and nothing predicted -> f1_ckpt None
    elif c['gt_any'] or c['pred_any']: v=(c['f1_ckpt'],c['global_dice'],c['global_nsd'])
    else: continue
    for a,x in zip(s,v):
      if x is not None:a.append(x)
  return np.mean([np.mean(a) for a in s])
votes={(i,t):(A[i][L[t]]['n_pred']>0)+(B[i][L[t]]['n_pred']>0) for i in ids for t in L}
rng=np.random.default_rng(1);bs=[[ids[j] for j in rng.integers(0,259,259)] for _ in range(1000)]
none=lambda i,t:False
base=[{t:table(none,b,t) for t in L} for b in bs]
def rep(nm,drop):
  d={t:table(drop,ids,t)-table(none,ids,t) for t in L}
  q=np.array([[table(drop,b,t)-x[t] for t in L] for b,x in zip(bs,base)])
  fa={t:sum(P[i][t]['pred_any'] and not drop(i,t) for i in ids if V[i][t]['n']==0) for t in L}
  lost={t:sum(P[i][t]['pred_any'] and drop(i,t) for i in ids if V[i][t]['n']>10) for t in L}
  td={t:round(np.mean([0 if P[i][t]['pred_any'] and drop(i,t) else V[i][t]['dp'] for i in ids if V[i][t]['n']>10]),3) for t in L}
  print(f"\n{nm}: rare {sum(d.values())/3:+.4f} [{np.percentile(q.mean(1),2.5):+.4f}, {np.percentile(q.mean(1),97.5):+.4f}] parts",{t:f'{d[t]/3:+.4f}' for t in L},'FA',fa,'emptied',lost,'Dice in tissue',td)
rep('vote k1',lambda i,t:votes[i,t]<1);rep('vote k2',lambda i,t:votes[i,t]<2)
rep('vote k1 only FA patients (oracle)',lambda i,t:votes[i,t]<1 and V[i][t]['n']==0)
# own-volume gate removing at least as many FA patients as k1
th={}
for t in L:
  k=sum(P[i][t]['pred_any'] and votes[i,t]<1 for i in ids)   # same number of patients emptied in total
  vs=sorted(V[i][t]['post'] for i in ids if P[i][t]['pred_any']);th[t]=vs[k-1];print(t,'k1 empties',k,'of',len(vs),'own volume cut',th[t])
rep('own volume, same count emptied',lambda i,t:V[i][t]['post']<=th[t])
