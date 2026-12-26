"""Summarize the registered questions and the supporting diagnostics."""
from inference import *

def rate_items(values,bins):
    # The numerator and denominator first average counts over repeated fits.
    rates={}
    for m in MODES:
        get=lambda k:values[m+"_"+k]
        rates[m+"_pooled_prevalence"]=(get("positives"),get("n"))
        rates[m+"_pooled_precision50"]=(get("tp"),get("predicted"))
        rates[m+"_pooled_recall50"]=(get("tp"),get("positives"))
        rates[m+"_pooled_predicted_fraction"]=(get("predicted"),get("n"))
        rates[m+"_pooled_brier"]=(np.nan_to_num(get("brier"))*get("n"),get("n"))
        for q in map(str,QUOTAS):
            rates[m+"_pooled_precision"+q]=(get("hit"+q),get("k"+q))
        for r in ("union","rest"):
            for part in PARTS:
                key=m+"_"+r+"_"+part
                den=values[r+"_count"]
                rates[key+"_pooled"]=(np.nan_to_num(values[key])*den,den)
        for i,(n,p,t) in enumerate(bins[m].mean(0).transpose(1,2,0)):
            rates[m+"_bin%02d_score"%i]=(p,n)
            rates[m+"_bin%02d_observed"%i]=(t,n)
    for q in map(str,QUOTAS):
        rates["pooled_B"+q]=(100*values["net"+q],values["fullAA_k"+q])
    return rates

def show_checks(tag,values,meta,boot):
    """Subgroups stay on the common resampling stream and are never used for selection."""
    a,b=values["A"],values["B"]
    n=len(a)
    cluster=np.array([r["cluster"] for r in meta])
    good=np.isfinite(a)&np.isfinite(b)
    out=[]
    leave=[]
    subsets={"all":np.ones(n,bool)}
    for label,field,test in (("annotated","supported",bool),("earlier","release_group",lambda s:s=="earlier")):
        mask=np.array([test(r[field]) for r in meta])
        subsets[label]=mask
        subsets[{"annotated":"unannotated","earlier":"post"}[label]]=~mask
    complete=np.array([r["length"]==r["resolved"] for r in meta])
    subsets.update(complete=complete,partial=~complete)
    score=np.array([r["relative_score"] for r in meta])
    omit=np.lexsort((cluster,-score))[:int(math.floor(.10*n))]
    near=np.ones(n,bool)
    near[omit]=False
    subsets["omit_closest_tenth"]=near
    for name,x in zip(("A","B"),(a,b)):
        trimmed=np.zeros(n,bool)
        ok=np.flatnonzero(good)
        rank=ok[np.lexsort((cluster[ok],x[ok]))]
        m=int(math.floor(.05*len(ok)))
        trimmed[rank[m:len(rank)-m]]=True
        subsets["trim_"+name]=trimmed
    tests={}
    for name,which in subsets.items():
        for k in ("A","B","B2","B1","net5","delta","A_neg_B_pos","A_pos_B_neg"):
            tests[name,k]=np.where(which&good,values[k],np.nan)
    for (label,k),(stats,_) in zip(tests,boot.means(list(tests.values()))):
        out.append(dict(**unit(tag),subset=label,measure=k,available=int(subsets[label].sum()),**stats))
    for i,r in enumerate(meta):
        valid=good.copy()
        valid[i]=False
        leave.append(dict(**unit(tag),sample_id=r["sample_id"],n=int(valid.sum()),
                        omitted_closest=int(not near[i]),trim_A=int(not subsets["trim_A"][i]),trim_B=int(not subsets["trim_B"][i]),
                        A=float(a[valid].mean()) if valid.any() else np.nan,B=float(b[valid].mean()) if valid.any() else np.nan))
    return out,leave

def examples(values,meta):
    a,b=values["A"],values["B"]
    good=np.isfinite(a)&np.isfinite(b)
    order=[i for i in range(len(a)) if good[i]]
    def key(i):return meta[i]["cluster"]
    q=np.quantile(np.column_stack((a[good],b[good])),(.25,.5,.75),axis=0)
    scale=q[2]-q[0]
    # For a degenerate coordinate, prefer exact medians, then smallest absolute distance.
    scale=np.where(scale==0,1.,scale)
    distance=(abs(a-q[1,0])/scale[0]+abs(b-q[1,1])/scale[1])
    mid=min(order,key=lambda i:(distance[i],key(i)))
    chosen=[("typical",mid)]
    order.remove(mid)
    direction=np.sign(b[good].mean())
    for label,sign in (("opposite",-1),("same",1)):
        eligible=[i for i in order if direction*np.sign(b[i])==sign]
        if eligible:
            j=min(eligible,key=lambda i:(-abs(b[i]),key(i)))
        else:
            label="near_zero_"+label
            j=min(order,key=lambda i:(abs(b[i]),key(i)))
        order.remove(j)
        chosen.append((label,j))
    return [dict(role=label,**meta[j],A=a[j],B=b[j],L5=int(values["fullAA_k5"][j]),
                 full_hits=values["fullAA_hit5"][j],constant_hits=values["constant_hit5"][j],net=values["net5"][j],
                 median_distance=distance[j],map_seed=min(OLD_SEEDS)) for label,j in chosen]


def count_averages(raw,values):
    """Aggregate expected hits exactly within each chain, including ties at the cutoff."""
    from fractions import Fraction
    for label,contrast in [('5','B'),('2','B2'),('1','B1')]:
        count=raw['fullAA_k'+label]
        assert np.array_equal(count,raw['constant_k'+label])
        assert count.shape[0]==5 and np.all(count==count[0])
        k=count[0].astype(np.int64)
        assert np.all(k==count[0]) and np.all(k>0)
        sums=[]
        for tag in ('fullAA_','constant_'):
            h=raw[tag+'hit'+label]
            t=raw[tag+'tie'+label]
            den=np.maximum(t.astype(np.int64),1)
            assert np.array_equal(t,np.rint(t)) and np.all(t>=0) and np.all(t<=raw[tag+'n'])
            unit=np.rint(h*den).astype(np.int64)
            assert np.max(abs(h-unit/den))<=1.e-12
            totals=unit.sum(axis=0).astype(object)
            for col in np.flatnonzero((den>1).any(0)):
                totals[col]=sum(Fraction(int(m),int(q)) for m,q in zip(unit[:,col],den[:,col]))
            sums.append(totals)
        gap=sums[0]-sums[1]
        hits=np.asarray([float(Fraction(z)/5) for z in gap],dtype=np.float64)
        points=np.asarray([float(Fraction(z)*20/int(width)) for z,width in zip(gap,k)],dtype=np.float64)
        assert np.array_equal(hits==0,points==0)
        assert np.max(abs(values[contrast]-points))<1.e-10
        assert np.max(abs(values['net'+label]-hits))<1.e-10
        values[contrast]=points
        values['net'+label]=hits

def summarize(cases,meta,boot,emit):
    sids=[r["sample_id"] for r in meta]
    signals={};case_stats={};flat=[];repeat=[];ratios=[];details=[];checks=[];omitted=[];sign_tables=[]
    keep=("A","B","delta","net5","B2","B1","fullAA_long","constant_long","fullAA_precision5","constant_precision5",
          "fullAA_hit5","constant_hit5","fullAA_k5","fullAA_n","fullAA_positives","fullAA_macro","constant_macro",
          "delta_binary","delta_within","union_distance_part","rest_distance_part","delta_contact_distance_part","delta_other_distance_part")
    for tag,(seeds,raw,bins) in cases:
        assert len(seeds)==5 and all(z.shape==(5,len(meta)) for z in raw.values())
        desc=unit(tag)
        signals[tag]={k:raw[k] for k in keep}
        values={k:collapse(v) for k,v in raw.items()}
        count_averages(raw,values)
        values.update(signed(values["A"],values["B"]))
        per_fit=signed(raw["A"],raw["B"])
        for name,values_rep in per_fit.items():
            values["mean_repeat_"+name]=collapse(values_rep)
        for metric,(q,draws) in zip(values,boot.means(list(values.values()))):
            x=values[metric]
            row=dict(**desc,measure=metric,**q,**{k:v for k,v in distributions(x).items() if k!="n"})
            if metric in raw:
                remeans=collapse(raw[metric].T)
                row["repeat_sd"]=repeated(remeans)
            else:row["repeat_sd"]=np.nan
            flat.append(row)
            if metric in keep or metric in SIGNS:
                case_stats[tag,metric]=row
        for i,info in enumerate(seeds):
            here={**{k:x[i] for k,x in raw.items()},**{k:x[i] for k,x in per_fit.items()}}
            for metric,x in here.items():
                v=x[np.isfinite(x)]
                repeat.append(dict(**desc,**info,measure=metric,n=len(v),estimate=v.mean() if len(v) else np.nan,chain_sd=repeated(v)))
        rates=rate_items(values,bins)
        for metric,(q,d) in zip(rates,boot.ratios(list(rates.values()))):
            ratios.append(dict(**desc,measure=metric,numerator=float(np.nansum(rates[metric][0])),**q))
        for i,sid in enumerate(sids):
            details.append(dict(**desc,sample_id=sid,**{k:values[k][i] for k in keep}))
        if tag[2] in ("40","selected") or tag[0]=="n4096" and tag[2]=="10":
            tests,leave=show_checks(tag,values,meta,boot)
            checks.extend(tests);omitted.extend(leave)
        if tag==PRIMARY:
            emit("examples",examples(values,meta))
        for sig in SIGNS:
            valid=np.isfinite(values[sig])
            sign_tables.append(dict(**desc,case=sig,n=int(valid.sum()),count=int(values[sig][valid].sum()),
                                    proportion=case_stats[tag,sig]["estimate"],low=case_stats[tag,sig]["low"],high=case_stats[tag,sig]["high"]))
    assert len(signals)==63 and len(case_stats)==len(signals)*(len(keep)+len(SIGNS))
    changes,family=compare_family(signals)
    results={};samples={};different=[]
    for k,(q,d) in zip(changes,boot.means([collapse(v) for v in changes.values()])):
        rep=collapse(changes[k].T)
        r=dict(origin=k[0],architecture=k[1],clock=k[2],measure=k[3],in_family=int(k in family),**q,
               repeat_sd=repeated(rep),bootstrap_sd=np.nan,critical=np.nan,simultaneous_low=np.nan,simultaneous_high=np.nan)
        results[k]=r
        for seed,val in zip(OLD_SEEDS if k[0]=="archive" else NEW_SEEDS,rep):
            different.append(dict(origin=k[0],architecture=k[1],clock=k[2],measure=k[3],seed=seed,estimate=val))
        if k in family:samples[k]=d
    cutoff=simultaneous(results,samples,family)
    a=case_stats[PRIMARY,"A"];b=case_stats[PRIMARY,"B"]
    assert a["n"]==b["n"]
    direction=a["estimate"]<0<b["estimate"]
    target=bool(a["high"]<0<b["low"] and a["n"]>=250)
    disposition=[dict(origin="archive",architecture="pairtrack",n=a["n"],A=a["estimate"],A_low=a["low"],A_high=a["high"],
                       B=b["estimate"],B_low=b["low"],B_high=b["high"],interval="paired_percentile",direction=int(direction),joint_support=int(target))]
    for o in ORIGINS:
        for arch in ARCHES:
            if (o,arch)==PRIMARY[:2]:continue
            a,b=[results[o,arch,"epochs",v] for v in ("A","B")]
            direction=a["estimate"]<0<b["estimate"]
            disposition.append(dict(origin=o,architecture=arch,n=a["n"],A=a["estimate"],A_low=a["simultaneous_low"],A_high=a["simultaneous_high"],
                       B=b["estimate"],B_low=b["simultaneous_low"],B_high=b["simultaneous_high"],interval="family_40",direction=int(direction),
                       joint_support=int(target and a["simultaneous_high"]<0<b["simultaneous_low"])))
    for name,records in (("decision",disposition),("estimates",flat),("pooled",ratios),("repeats",repeat),("chain_means",details),
                       ("changes",list(results.values())),("changes_by_repeat",different),("family",[results[k] for k in family]),
                       ("sensitivity",checks),("leave_one_out",omitted),("directions",sign_tables)):
        emit(name,records)

def reproduce(home,weights,scores,draw_file,emit):
    meta=metadata(home)
    d=np.load(draw_file,allow_pickle=False)
    assert d.shape==(20000,len(meta)) and d.dtype==np.dtype("<i4")
    assert hashlib.sha256(d.tobytes()).hexdigest()=="dcbbec237c7cf188749d6a0215a3a010444cd1ff7e673d80f71920466b0fa82f"
    # The cluster order and all sampling rows are fixed.
    rng=np.random.Generator(np.random.PCG64(252298404081532134914361933638770061183))
    assert np.array_equal(d,rng.integers(0,len(meta),size=d.shape,dtype=np.int32))
    summarize(observations(scores,table(weights),[r["sample_id"] for r in meta]),meta,Bootstrap(d),emit)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    def save(name,rows):
        (a.output/(name+".csv")).write_bytes(formatted(rows))
    home=a.study
    reproduce(home/"validation",home/"weights.csv",home/"scores",home/"cluster_draws.npy",save)