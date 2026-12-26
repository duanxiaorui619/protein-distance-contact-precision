"""Paired chain bootstrap, estimands, simultaneous family and sensitivity analyses."""
from pathlib import Path
import csv, io, math, hashlib
import numpy as np
from readout import ARCHES, MODES, ORIGINS, QUOTAS, WINDOWS, PARTS

PRIMARY = ("archive","pairtrack","40")
OLD_SEEDS = tuple(range(20261023,20261028))
NEW_SEEDS = (192481032,317284731,790424019,145621157,671395803)
QUANTILES = (.05,.25,.5,.75,.95)
SIGNS = ("A_neg_B_pos","A_pos_B_neg","A_pos_B_pos","A_neg_B_neg","A_zero","B_zero")

def table(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def formatted(rows):
    o=io.StringIO(newline="")
    writer=csv.DictWriter(o,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        assert row.keys()==rows[0].keys()
        writer.writerow({k:("" if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in row.items()})
    return o.getvalue().encode("utf8")

def metadata(home):
    rows=table(home/"chains.csv")
    tags={x["sample_id"]:x for x in table(home/"metadata.csv")}
    closest={x["sample_id"]:x for x in table(home/"historical_nearest.csv")}
    denominator={}
    for row in table(home/"top_neighbors.csv"):
        value=int(row["query_self"])
        assert value>0 and value==denominator.setdefault(row["query"],value)
    out=[]
    for r in rows:
        sid=r["sample_id"]
        m=tags[sid]
        out.append(dict(sample_id=sid,cluster=r["cluster"],length=int(r["length"]),resolved=int(r["resolved"]),
                    supported=int(m["supported"]),release_group=m["release_group"],
                    relative_score=int(closest[sid]["raw_score"])/denominator[sid]))
    assert len(set(r["cluster"] for r in out))==len(out)
    assert [r["cluster"] for r in out]==sorted(r["cluster"] for r in out)
    return out

def divide(x,y):
    x,y=np.broadcast_arrays(x,y)
    return np.divide(x,y,out=np.full(x.shape,np.nan,dtype=float),where=(y>0)&np.isfinite(y))

def collapse(a):
    valid=np.isfinite(a)
    return divide(np.where(valid,a,0.).sum(axis=0),valid.sum(axis=0))

def repeated(a):
    return np.nanstd(a,ddof=1) if np.isfinite(a).sum()>1 else np.nan

def distributions(a):
    good=np.isfinite(a)
    vals=a[good]
    quant=np.quantile(vals,QUANTILES,method="linear") if vals.size else np.full(5,np.nan)
    return dict(n=int(good.sum()),chain_sd=repeated(vals),negative=int(np.sum(vals<0)),zero=int(np.sum(vals==0)),
                positive=int(np.sum(vals>0)),**dict(zip(("p05","p25","median","p75","p95"),quant)))

def interval(draws,n):
    valid=np.isfinite(draws)
    q=np.quantile(draws[valid],(.025,.975),method="linear") if valid.any() and n>=2 else [np.nan]*2
    return dict(low=q[0],high=q[1],effective_draws=int(valid.sum()) if n>=2 else 0,
                zero_denominator_draws=int((~valid).sum()))

class Bootstrap:
    """Columns of a batch share chain multiplicities. Missing denominators are recomputed."""
    def __init__(self,draws):
        m,n=draws.shape
        assert draws.min()>=0 and draws.max()<n
        self.w=np.zeros((m,n),dtype=float)
        for i,indices in enumerate(draws):
            self.w[i]=np.bincount(indices,minlength=n)
        assert np.all(self.w.sum(axis=1)==n)
    def ratios(self,items):
        for off in range(0,len(items),96):
            sub=items[off:off+96]
            num=np.column_stack([r[0] for r in sub])
            den=np.column_stack([r[1] for r in sub])
            good=np.isfinite(num)&np.isfinite(den)&(den>=0)
            num=np.where(good,num,0.)
            den=np.where(good,den,0.)
            assert ((den>0)|(num==0)).all()
            samples=divide(self.w@num,self.w@den)
            for i,(a,b,d) in enumerate(zip(num.T,den.T,samples.T)):
                n=int(np.sum(b>0))
                est=float(a.sum()/b.sum()) if n else np.nan
                yield dict(estimate=est,n=n,denominator=b.sum(),**interval(d,n)),d.copy()
    def means(self,arrays):
        return self.ratios([(a,np.ones_like(a)) for a in arrays])

def unit(tag):
    return dict(origin=tag[0],architecture=tag[1],visit=tag[2])

def signed(x,y):
    a=np.isfinite(x)&np.isfinite(y)
    return {k:np.where(a,v.astype(float),np.nan) for k,v in zip(SIGNS,
        ((x<0)&(y>0),(x>0)&(y<0),(x>0)&(y>0),(x<0)&(y<0),x==0,y==0))}

def source(panel,origin,arch,visit,sids):
    seeds=OLD_SEEDS if origin=="archive" else NEW_SEEDS
    batches=[]
    for seed in seeds:
        key=(origin,arch,seed)
        if key not in panel:raise KeyError(key)
        d=panel[key]
        assert d["sample_id"].tolist()==sids
        field=d["fields"].tolist()
        j=d["visits"].tolist().index(visit)
        values=[]
        for mode in MODES:
            epoch=d["chosen"][mode] if visit=="selected" else int(visit)
            i,=np.flatnonzero((d["mode"]==mode)&(d["epoch"]==epoch))
            values.append((dict(zip(field,d["x"][i].T)),d["bins"][i],epoch))
        common=dict(zip(d["pair_fields"].tolist(),d["pair"][j].T))
        batches.append((*values,common))
    def gather(k):
        return {name:np.stack([r[k][0][name] for r in batches]) for name in batches[0][k][0]}
    f,g=map(gather,[0,1])
    pairs={name:np.stack([r[2][name] for r in batches]) for name in batches[0][2]}
    assert np.array_equal(f["n"],g["n"]) and np.array_equal(f["positives"],g["positives"])
    p={"delta":g["macro"]-f["macro"],"A":g["long"]-f["long"],
       "B":100*(f["precision5"]-g["precision5"]),"net5":f["hit5"]-g["hit5"],
       "delta_short":g["short"]-f["short"],"delta_middle":g["middle"]-f["middle"],
       "delta_binary":g["binary"]-f["binary"],"delta_within":g["within"]-f["within"],
       "B2":100*(f["precision2"]-g["precision2"]),"B1":100*(f["precision1"]-g["precision1"]),
       "net2":f["hit2"]-g["hit2"],"net1":f["hit1"]-g["hit1"],
       "delta_brier":g["brier"]-f["brier"],"AP_gain":f["ap"]-g["ap"],
       "delta_precision50":f["precision50"]-g["precision50"],"delta_recall50":f["recall50"]-g["recall50"]}
    for region in ("contact","other","own","tail"):
        for part in PARTS:
            for suffix in ("","_part"):
                k="_".join((region,part))+suffix
                p["delta_"+k]=g[k]-f[k]
    assert np.allclose(p["A"],p["delta_binary"]+p["delta_within"],rtol=0,atol=1.e-9,equal_nan=True)
    assert np.allclose(p["A"],pairs["union_distance_part"]+pairs["rest_distance_part"],rtol=0,atol=1.e-9,equal_nan=True)
    p.update(pairs)
    for mode,x in zip(MODES,(f,g)):
        for k,v in x.items():
            if k!="error":p[mode+"_"+k]=v
        p[mode+"_has_prediction"]=(x["predicted"]>0).astype(float)
        p[mode+"_has_positive"]=(x["positives"]>0).astype(float)
        p[mode+"_has_candidate"]=(x["n"]>0).astype(float)
        for q in map(str,QUOTAS):
            p[mode+"_boundary_tie"+q]=(x["tie"+q]>0).astype(float)
    info=[dict(seed=seed,epoch_fullAA=t[0][2],epoch_constant=t[1][2]) for t,seed in zip(batches,seeds)]
    bins={m:np.stack([r[i][1] for r in batches]) for i,m in enumerate(MODES)}
    return info,p,bins

def observations(folder,weights,ids):
    from collections import defaultdict
    selected=defaultdict(dict)
    for w in weights:
        key=(w["origin"],w["architecture"],int(w["seed"]))
        if int(w["selected"]):
            assert w["mode"] not in selected[key]
            selected[key][w["mode"]]=int(w["epoch"])
    for origin in ORIGINS:
        for a in ARCHES:
            panel={}
            for seed in OLD_SEEDS if origin=="archive" else NEW_SEEDS:
                k=(origin,a,seed)
                with np.load(folder/("_".join(map(str,k))+".npz"),allow_pickle=False) as z:
                    panel[k]={n:z[n] for n in z.files}
                panel[k]["chosen"]=selected[k]
                assert set(selected[k])==set(MODES)
            for v in (("20","40") if origin=="archive" else WINDOWS)+("selected",):
                yield (origin,a,v),source(panel,origin,a,v,ids)

def compare_family(by_tag):
    """Every contrast is formed within repeat and chain before estimating uncertainty."""
    derived={}
    formal=[]
    for o in ORIGINS:
        for a in ARCHES:
            for clock in ("epochs","updates"):
                start,end=("5","10") if (o=="n4096" and clock=="updates") else ("20","40")
                v0,v1=by_tag[o,a,start],by_tag[o,a,end]
                derived[o,a,clock,"D"]=v1["delta"]-v0["delta"]
                for k in ("delta","A","B","net5","fullAA_macro","constant_macro","fullAA_long","constant_long","fullAA_precision5","constant_precision5"):
                    derived[o,a,clock,k]=v1[k]
                if clock=="epochs":
                    if (o,a)!=PRIMARY[:2]:
                        formal.extend([(o,a,clock,k) for k in ("A","B")])
                    if o!="archive":formal.append((o,a,clock,"D"))
    for a in ARCHES:
        for clock in ("epochs","updates"):
            for k in ("D","delta","A","B","net5","fullAA_macro","constant_macro","fullAA_long","constant_long","fullAA_precision5","constant_precision5"):
                p=("difference",a,clock,k)
                derived[p]=derived["n4096",a,clock,k]-derived["n1024",a,clock,k]
                if k in ("D","A","B"):formal.append(p)
    assert len(formal)==len(set(formal))==40
    return derived,formal

def simultaneous(rows,samples,formal):
    ok=True
    maximum=0.
    for k in formal:
        d=samples[k]
        sigma=float(np.std(d,ddof=1))
        rows[k]["bootstrap_sd"]=sigma
        if not np.isfinite(sigma) or sigma<=0 or not np.isfinite(rows[k]["estimate"]):
            ok=False
            continue
        maximum=np.maximum(maximum,np.abs(d-rows[k]["estimate"])/sigma)
    limit=float(np.quantile(maximum,.95,method="linear")) if ok else np.nan
    for k in formal:
        r=rows[k]
        h=limit*r["bootstrap_sd"]
        r.update(simultaneous_low=r["estimate"]-h,simultaneous_high=r["estimate"]+h,critical=limit)
    return limit