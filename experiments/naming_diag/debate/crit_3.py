"""Idea C on the stored samples (weights = n_all/n_sampled, voxels in predicted tumour): seeds from the network, per-patient LDA on 4 raw z, added to the margin. Voxel Dice, cross-fitted (a, thr)."""
import numpy as np
z=np.load('experiments/probes3/t_check/auc/features.npz',allow_pickle=True);M=z['meta'];X=z['X'];r=M[:,2]==0;M,X=M[r],X[r]
import sys
MODE=sys.argv[1]
for c,nm in ((3,'CC'),(4,'ED')):
    mg=X[:,7+c]-X[:,9];top=X[:,7:12].argmax(1);w=M[:,4]/M[:,5];A_=(0,.5,1.,2.,4.);T_=(2.,);C_=(5.,1e9)
    PREV=None;rec=[];rows=[];act=0;fold=[]
    for i in range(259):
        a=M[:,0]==i
        if a.sum()<50: continue
        g,x,y,ww,tp=mg[a],X[a,:4],M[a,3]==c,w[a],top[a];d=np.isin(tp,(2,c));res=[];fold.append(M[a,1][0]);used=False
        for t in T_:
            s1,s0=d&(g>t),d&(g<-t);llr=np.zeros(len(g))
            if s1.sum()>=20 and s0.sum()>=20:
                used=True
                m1,m0=np.average(x[s1],0,ww[s1]),np.average(x[s0],0,ww[s0]);S=(np.cov(x[s1].T,aweights=ww[s1])+np.cov(x[s0].T,aweights=ww[s0]))/2+.05*np.eye(4);b=np.linalg.solve(S,m1-m0);own=b;b=PREV if MODE=='other' and PREV is not None else b;PREV=own;llr=np.clip((x-(m1+m0)/2)@b,-10,10)
            for al in A_:
                for lim in C_:
                    p=tp==c;q=d&(abs(g)<lim);p=np.where(q,g+al*llr>0,p);P=ww[p].sum();n=ww[y].sum();res.append((2*ww[p&y].sum()/max(P+n,1),float(n==0 and P>50),n))
        rows.append(res);act+=used;rec.append((p0:=((tp==c)&y))[:].dot(ww)/max(ww[y].sum(),1))
    R=np.array(rows);f=np.array(fold);n=R[:,0,2];pos=n>50;ab=n==0;D=R[:,:,0];F=R[:,:,1];keys=[(t,al,l) for t in T_ for al in A_ for l in C_]
    out=np.zeros(len(f));fa=out.copy();pick=[]
    for k in range(5):
        tr=f!=k;j=max((j for j in range(len(keys)) if F[tr&ab,j].sum()<=F[tr&ab,0].sum()+2),key=lambda j:D[tr&pos,j].mean());out[~tr]=D[~tr,j];fa[~tr]=F[~tr,j];pick.append(keys[j])
    dd=(out-D[:,0])[pos];b=np.random.default_rng(0).choice(dd,(2000,len(dd))).mean(1);J=D[pos].mean(0);jb=J.argmax()
    print(nm,'patients with seeds',act,'present',pos.sum(),'base Dice %.3f FA %d'%(J[0],F[ab,0].sum()),'| best in-sample',keys[jb],'%.3f FA %d'%(J[jb],F[ab,jb].sum()),'| cross-fitted diff %+.4f [%+.4f, %+.4f] FA %d'%(dd.mean(),*np.percentile(b,[2.5,97.5]),fa[ab].sum()),pick)
    rec=np.array(rec)[pos];print('  MODE',MODE,'gain by base recall <.2 / mid / >.6',[(int(s.sum()),round(float(dd[s].mean()),3)) for s in (rec<.2,(rec>=.2)&(rec<=.6),rec>.6)],'patients up/down',int((dd>.005).sum()),int((dd<-.005).sum()))
    for t in T_: print('  thr',t,{al:(round(J[keys.index((t,al,1e9))],3),int(F[ab,keys.index((t,al,1e9))].sum())) for al in A_})
