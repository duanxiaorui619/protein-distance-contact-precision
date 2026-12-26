"""Recompute the discovery contrasts from archived long-range losses and hit counts."""
import numpy as np
import hashlib
from inference import table,OLD_SEEDS
from readout import ARCHES,MODES
FIELDS="A B hits delta20 delta40 D long_full long_constant precision_full precision_constant hits_full hits_constant".split()

def discovery(home,emit):
    panel=sorted(table(home/"cohort.csv"),key=lambda x:x["cluster"])
    assert len(panel)==300 and sum(int(r["retained"]) for r in panel)==262
    assert len({r["cluster"] for r in panel})==300
    source=table(home/"archived_readouts.csv")
    index={(r["architecture"],r["mode"],int(r["seed"]),r["sample_id"]):r for r in source}
    assert len(index)==len(source)==9000
    chains=[];summary=[];by_seed=[]
    for arch in ARCHES:
        matrix=[]
        for r in panel:
            sid=r["sample_id"]
            k=min(int(r["length"])//5,int(r["long_pairs"]))
            v=[]
            for seed in OLD_SEEDS:
                f,c=[index[arch,m,seed,sid] for m in MODES]
                assert k==int(f["k"])==int(c["k"]) and k>0
                x,y=[float(m["long40"]) for m in (f,c)]
                a,b=[float(m["hits"]) for m in (f,c)]
                u,w=[100.*n/k for n in (a,b)]
                initial=float(c["macro20"])-float(f["macro20"])
                final=float(c["macro40"])-float(f["macro40"])
                vec=[y-x,u-w,a-b,initial,final,final-initial,x,y,u,w,a,b]
                v.append(vec)
                chains.append(dict(architecture=arch,sample_id=sid,retained=r["retained"],seed=seed,**dict(zip(FIELDS,vec))))
            matrix.append(v)
        z=np.array(matrix)
        for sample in ("all","retained"):
            selected=z if sample=="all" else z[[r["retained"]=="1" for r in panel]]
            n=len(selected)
            for seed,vec in zip(OLD_SEEDS,selected.mean(0)):
                by_seed.append(dict(sample=sample,n=n,architecture=arch,seed=seed,**dict(zip(FIELDS,vec)),opposite=int(vec[0]<0<vec[1])))
            m=selected.mean(1)
            # The historical hit columns are integral. Within a chain all fits used the same budget.
            assert np.all(selected[:,:,10:12]==np.rint(selected[:,:,10:12]))
            a=m[:,0]
            b=selected[:,:,2].astype(np.int64).sum(1)
            assert np.all((b==0)|(np.sign(b)==np.sign(m[:,1])))
            assert np.all(abs(m[b==0,1])<1.e-10)
            m=np.column_stack((m,(a<0)&(b>0),(a>0)&(b<0)))
            # Historical readback uses its original set-specific index and cluster order.
            draw=np.random.Generator(np.random.PCG64(20261223)).integers(0,n,size=(10000,n))
            h=hashlib.sha256(draw.astype("<i8").tobytes()).hexdigest()
            reps=np.concatenate([m[q].mean(1) for q in np.split(draw,50)])
            lo,hi=np.quantile(reps,(.025,.975),axis=0)
            for i,metric in enumerate(FIELDS+["Aneg_Bpos","Apos_Bneg"]):
                p=m[:,i]
                summary.append(dict(sample=sample,n=n,architecture=arch,measure=metric,estimate=p.mean(),sd=p.std(ddof=1),low=lo[i],high=hi[i],index_sha256=h))
    emit("discovery_summary",summary)
    emit("discovery_repeats",by_seed)
    emit("discovery_chains",chains)