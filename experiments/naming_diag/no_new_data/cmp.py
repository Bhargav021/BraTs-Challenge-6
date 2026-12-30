import json,glob,random,sys,os
from collections import Counter
base='/home/bhargav/BraTS2025/BraTs-Challenge-6/experiments/probes3/runs/'
P={}
for f in range(5): P.update(json.load(open(base+f'P0F{f}/scorecard.json'))['cases'])
D={}
for t in('nnUNetPlans','nnUNetResEncUNetMPlans'):
    D[t]={}
    for f in range(5):
        for c in json.load(open(f'{sys.argv[1]}/nnUNetTrainer__{t}__3d_fullres.f{f}.json'))['metric_per_case']:
            D[t][os.path.basename(c['prediction_file'])[:19]]=c['metrics']
A,B=D['nnUNetPlans'],D['nnUNetResEncUNetMPlans']
ids=sorted(set(P)&set(A)&set(B)); print('P0',len(P),'dkfz',len(A),'shared',len(ids))
def ci(v):
    r=random.Random(0);n=len(v);b=sorted(sum(r.choices(v,k=n))/n for _ in range(4000));return '%.3f [%.3f, %.3f]'%(sum(v)/n,b[100],b[3900])
def corr(x,y):
    n=len(x);a=sum(x)/n;b=sum(y)/n
    return sum((i-a)*(j-b) for i,j in zip(x,y))/(sum((i-a)**2 for i in x)*sum((j-b)**2 for j in y))**.5
for t,l in(('ET','1'),('CC','3'),('ED','4')):
    vol={i:sum(q['vox'] for q in P[i][t]['lesions']) for i in ids}
    mis=[i for i in ids if vol[i]!=A[i][l]['n_ref']]
    pos=[i for i in ids if vol[i]>10]; neg=[i for i in ids if vol[i]==0]
    p={i:P[i][t]['global_dice'] or 0 for i in pos}; a={i:A[i][l]['Dice'] or 0 for i in pos}; b={i:B[i][l]['Dice'] or 0 for i in pos}
    print(f'\n{t}: label volumes differ in {len(mis)} of {len(ids)}; patients with >10 voxels {len(pos)}')
    print('  Dice there: P0 %.3f | DKFZ plain %.3f | ResEnc M %.3f'%tuple(sum(x.values())/len(pos) for x in(p,a,b)))
    print('  plain - P0',ci([a[i]-p[i] for i in pos]),'| corr P0~plain %.2f P0~M %.2f plain~M %.2f'%(corr([p[i] for i in pos],[a[i] for i in pos]),corr([p[i] for i in pos],[b[i] for i in pos]),corr([a[i] for i in pos],[b[i] for i in pos])))
    print('  best of three per patient (oracle) %.3f'%(sum(max(p[i],a[i],b[i]) for i in pos)/len(pos)))
    z=[i for i in pos if p[i]<.05]; big=[i for i in z if vol[i]>400]
    print('  P0 <0.05:',len(z),'| also <0.05 in plain',sum(a[i]<.05 for i in z),'in both',sum(a[i]<.05 and b[i]<.05 for i in z),'| of those >400 vox:',len(big),'also in both',sum(a[i]<.05 and b[i]<.05 for i in big))
    fa=[{i for i in neg if P[i][t]['pred_any']},{i for i in neg if A[i][l]['n_pred']>0},{i for i in neg if B[i][l]['n_pred']>0}]
    print('  false alarm patients of',len(neg),':',[len(x) for x in fa],'all three',len(fa[0]&fa[1]&fa[2]),' DKFZ over 400 voxels',[sum(X[i][l]['n_pred']>400 for i in neg) for X in(A,B)])

print('\n=== vote on presence: P0 map kept only if at least k of the 2 DKFZ networks also predict the tissue ===')
gain={1:[],2:[]}
# rare_score as mean over tissues of mean over scored cases of (f1_ckpt, gdice, gnsd): report pieces for global Dice, and rare_score proxy
def val(i,t,drop):
    c=P[i][t]
    if drop:
        if vol0[t][i]==0: return None
        return (0.,0.,0.)
    if not(c['gt_any'] or c['pred_any']): return None
    return tuple((c[k] if c[k] is not None else None) for k in('f1_ckpt','global_dice','global_nsd'))
vol0={t:{i:sum(q['vox'] for q in P[i][t]['lesions']) for i in ids} for t in('ET','CC','ED')}
L={'ET':'1','CC':'3','ED':'4'}
def score(sample,k,t):
    s=[[],[],[]]
    for i in sample:
        votes=(A[i][L[t]]['n_pred']>0)+(B[i][L[t]]['n_pred']>0)
        v=val(i,t,k>0 and P[i][t]['pred_any'] and votes<k)
        if v is None: continue
        for a,x in zip(s,v):
            if x is not None: a.append(x)
    return [sum(a)/len(a) for a in s]
r=random.Random(1); boots=[r.choices(ids,k=len(ids)) for _ in range(1000)]
for k in(0,1,2):
    out=[];
    for t in L:
        sc=score(ids,k,t); fa=sum(1 for i in ids if vol0[t][i]==0 and P[i][t]['pred_any'] and (k==0 or (A[i][L[t]]['n_pred']>0)+(B[i][L[t]]['n_pred']>0)>=k))
        pos=[i for i in ids if vol0[t][i]>10]
        lost=[i for i in pos if k and P[i][t]['pred_any'] and (A[i][L[t]]['n_pred']>0)+(B[i][L[t]]['n_pred']>0)<k]
        out.append((sum(sc)/3,sc[1])); print(k,t,'f1 %.3f dice %.3f nsd %.3f'%tuple(sc),'false alarms',fa,'true-tissue patients emptied',len(lost),'their P0 Dice',[round(P[i][t]['global_dice'],2) for i in lost])
    print('  rare %.4f'%(sum(x[0] for x in out)/3))
    if k:
        d=[]
        for b in boots:
            d.append(sum(sum(score(b,k,t))/3-sum(score(b,0,t))/3 for t in L)/3)
        d.sort(); print('  rare_score change CI',round(d[25],4),round(d[975],4))
    for t in L if k else ():
        dd=sorted(score(b,k,t)[1]-score(b,0,t)[1] for b in boots); print('  ',t,'Dice change CI %.3f %.3f'%(dd[25],dd[975]))
