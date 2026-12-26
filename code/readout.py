"""Per-chain readouts for paired comparisons of distance distributions."""
import numpy as np

QUOTAS = (5, 2, 1)
PARTS = ("distance", "binary", "within")
BANDS = ("short", "middle", "long")
MODES = ("fullAA", "constant")
ARCHES = ("pairtrack", "base", "cnn")
ORIGINS = ("archive", "n1024", "n4096")
WINDOWS = tuple(str(x) for x in range(5,41,5))
GRID = np.arange(1,10, dtype=np.float64)/10
MISSING = float("nan")

def mean(x):
    return float(np.mean(x)) if len(x) else MISSING

def describe(c):
    y = c.y < 13
    return dict(sample_id=c.sid, length=c.n, resolved=int(c.mask.sum()),
                pairs=len(y), contacts=int(y.sum()), long_contacts=int(y[c.band==2].sum()),
                **{k+"_pairs":int(n) for k,n in zip(BANDS,c.counts)})

def ranked(p, y, n):
    """Return expected hits, tie sizes, AP and fractional membership of the L/5 list."""
    npos = y.sum()
    order = np.argsort(p, kind="stable")[::-1]
    scores = p[order]
    end = np.r_[1+np.flatnonzero(scores[1:]!=scores[:-1]), len(p)] if len(p) else np.array([],int)
    cumulative = y[order].cumsum(dtype=np.int64)[end-1]
    by_group = np.diff(cumulative, prepend=0)
    s = {"ap": float(np.dot(cumulative/end,by_group)/npos) if npos else MISSING}
    member = np.zeros_like(p, dtype=np.float64)
    for q in QUOTAS:
        cap = max(1,n//q)
        k = min(cap,len(p))
        hits, tie, threshold = 0., 0, MISSING
        if k:
            g = int(end.searchsorted(k))
            first = int(end[g-1]) if g else 0
            hits = float(cumulative[g-1] if g else 0) + (k-first)*int(by_group[g])/int(end[g]-first)
            tie = int(end[g]-first) if k<end[g] else 0
            threshold = float(scores[k-1])
            if q==5:
                member[order[:first]] = 1.
                member[order[first:end[g]]] = (k-first)/(end[g]-first)
                assert abs(member.sum()-k)<1.e-9 and abs(np.sum(member[y])-hits)<1.e-9
        z = str(q)
        s.update({"k"+z:k, "hit"+z:hits, "tie"+z:tie, "cut"+z:threshold,
                  "shortage"+z:int(k<cap), "precision"+z:hits/k if k else MISSING})
    return s, member

def partition(loss, share, label, amount=None):
    """Additive contribution uses the full long-range denominator, even for an empty class."""
    w = np.asarray(share)
    m = float(w.sum()) if amount is None else float(amount)
    total = (loss[w].sum(0) if w.dtype==bool else (loss*w[:,None]).sum(0))
    fields = {label+"_count":m}
    for j, k in enumerate(PARTS):
        fields[label+"_"+k] = float(total[j])/m if m else MISSING
        fields[label+"_"+k+"_part"] = float(total[j])/len(w) if len(w) else MISSING
    return fields

def measures(c, data):
    """Rows contain distance NLL, binary NLL, within-group NLL and contact probability."""
    assert data.shape==(len(c.y),4) and data.dtype==np.float64 and np.isfinite(data).all()
    y, p = c.y<13, data[:,3]
    ix = c.band==2
    assert np.all((p>=0)&(p<=1+1.e-12))
    err = float(np.abs(data[:,0]-data[:,1]-data[:,2]).max(initial=0.))
    assert err<=1.e-9 and np.min(data[:,:3],initial=0.)>=-1.e-9
    s = {k:mean(data[c.band==i,0]) for i,k in enumerate(BANDS)}
    s["macro"] = float(np.nanmean(list(s.values())))
    s.update(error=err, all_predicted=int((p>=.5).sum()), all_tp=int(((p>=.5)&y).sum()),
             all_brier=mean((p-y)**2))
    p, y, loss = p[ix], y[ix], data[ix,:3]
    n, positives = len(p), int(y.sum())
    predicted, tp = int((p>=.5).sum()), int(((p>=.5)&y).sum())
    s.update(n=n, positives=positives, prevalence=positives/n if n else MISSING,
             binary=mean(loss[:,1]), within=mean(loss[:,2]), predicted=predicted, tp=tp,
             brier=mean((p-y)**2), pred_fraction=predicted/n if n else MISSING,
             precision50=tp/predicted if predicted else MISSING, recall50=tp/positives if positives else MISSING)
    ranks, member = ranked(p,y,c.n)
    s.update(ranks)
    for share,label,m in ((y,"contact",positives),(~y,"other",n-positives),
                          (member,"own",s["k5"]),(1-member,"tail",n-s["k5"])):
        s.update(partition(loss,share,label,m))
    if n:
        for component, part in zip(("long","binary","within"), PARTS):
            for left,right in (("contact","other"),("own","tail")):
                assert abs(s[left+"_"+part+"_part"]+s[right+"_"+part+"_part"]-s[component])<1.e-9
    bins = np.searchsorted(GRID, p, side="right")
    cal = np.column_stack([np.bincount(bins, weights=w, minlength=10) for w in (None,p,y)])
    assert cal[:,0].sum()==n and cal[:,2].sum()==positives
    return s,cal,(loss,member,p,y)

def paired(left, right):
    """Compare identical sets. Include the whole boundary tie group in each union."""
    a,m,p,y = left
    b,u,q,o = right
    assert np.array_equal(y,o) and len(p)==len(q)
    union = (m>0)|(u>0)
    out = {"common":int(np.count_nonzero((m>0)&(u>0))),
           "exclusive_fullAA":int(np.count_nonzero((m>0)&(u==0))),
           "exclusive_constant":int(np.count_nonzero((m==0)&(u>0))),
           "contact_fullAA_only":int(np.count_nonzero((m>0)&(u==0)&y)),
           "contact_constant_only":int(np.count_nonzero((m==0)&(u>0)&y))}
    for region,label in ((union,"union"),(~union,"rest")):
        out[label+"_contacts"] = int(y[region].sum())
        out.update(partition(b-a,region,label))
        for mode,values in zip(MODES,(a,b)):
            for k,v in partition(values,region,label).items():
                if not k.endswith("_count"):out[mode+"_"+k] = v
    if len(y):
        for i,name in enumerate(PARTS):
            value = out["union_"+name+"_part"]+out["rest_"+name+"_part"]
            assert abs(value-(b[:,i].mean()-a[:,i].mean()))<1.e-9
    return out

def contact_map(c,left,right):
    """Small table for the union, numbered from one. Membership is fractional at ties."""
    _,m,p,y = left
    _,u,q,_ = right
    keep = (m>0)|(u>0)
    pos = np.flatnonzero(c.band==2)[keep]
    return np.column_stack([c.i[pos]+1,c.j[pos]+1,y[keep],p[keep],q[keep],m[keep],u[keep]])

def flatten(a):
    names = tuple(a[0][0])
    assert all(tuple(row)==names for part in a for row in part)
    return np.array(names),np.array([[list(r.values()) for r in part] for part in a],dtype="<f8")