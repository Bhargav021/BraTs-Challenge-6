import json,numpy as np
S='/tmp/claude-1000/s/782365771010/scratchpad/dkfz/';P={}
for f in range(5): P.update(json.load(open(f'experiments/probes3/runs/P0F{f}/scorecard.json'))['cases'])
V=json.load(open('/tmp/claude-1000/s/458763519572/scratchpad/v.json'));M=('f1_ckpt','global_dice','global_nsd');L={'ET':'1','CC':'3','ED':'4'}
b=lambda n:0 if n==0 else 1 if n<=10 else 2 if n<=400 else 3
def sc(t,fix):
  s=[[],[],[]]
  for i in P:
    c=P[i][t];k=b(V[i][t]['n'])
    if not(c['gt_any'] or c['pred_any']):continue
    if k in fix:
      if k==0:continue
      v=(None if k==1 else 1.,1.,1.) if fix[k]=='full' else (None,0.,0.)
    else:v=[c[m] for m in M]
    for a,x in zip(s,v):
      if x is not None:a.append(x)
  return [np.mean(a) for a in s]
base={t:sc(t,{}) for t in L}
for nm,fix in(('remove all false alarms',{0:1}),('predict nothing on specks',{1:'none'}),('FA + nothing on specks',{0:1,1:'none'}),('perfect 1-10',{1:'full'}),('perfect 11-400',{2:'full'}),('perfect >400',{3:'full'}),('perfect all but specks',{0:1,1:'none',2:'full',3:'full'})):
  r={t:sc(t,fix) for t in L}
  print(f"{nm:28s} rare {np.mean([np.mean(r[t]) for t in L]):.4f} ({np.mean([np.mean(r[t])-np.mean(base[t]) for t in L]):+.4f})",{t:f'Dice {r[t][1]:.3f} ({r[t][1]-base[t][1]:+.3f})' for t in L})
D=[{c['prediction_file'].split('/')[-1][:19]:c['metrics'] for f in range(5) for c in json.load(open(S+f'nnUNetTrainer__{t}__3d_fullres.f{f}.json'))['metric_per_case']} for t in('nnUNetPlans','nnUNetResEncUNetMPlans')]
for t in('CC','ED'):
  z=[i for i in P if V[i][t]['n']>10 and V[i][t]['dp']<.05]
  print(t,'failed',len(z),'<=400:',sum(V[i][t]['n']<=400 for i in z),'raw>=.05',sum(V[i][t]['dr']>=.05 for i in z))
  for i in sorted(z,key=lambda i:-V[i][t]['n']):
    if V[i][t]['n']>400: print('  ',V[i][t]['n'],'raw %.2f plain %.2f M %.2f'%(V[i][t]['dr'],D[0][i][L[t]]['Dice'],D[1][i][L[t]]['Dice']))
  f=[i for i in P if V[i][t]['n']==0 and V[i][t]['post']>0]
  print(' FA volume median',np.median([V[i][t]['post'] for i in f]),'shared any DKFZ',sum(any(d[i][L[t]]['n_pred']>0 for d in D) for i in f))
