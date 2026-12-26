"""Compare the repeated scoring pass with the per-chain records used for the paper."""
from pathlib import Path
import numpy as np
import json, csv

def compare_pair(reference,recalculated):
    samples=np.load(reference,allow_pickle=False)
    scored=np.load(recalculated,allow_pickle=False)
    for name in ('sample_id','fields','pair_fields'):
        assert np.array_equal(samples[name],scored[name]),(name,reference)
    ids=scored['sample_id']
    checks=[]
    different=[]
    def check(n,tag,headers,x,y):
        assert x.shape==y.shape
        assert np.array_equal(np.isnan(x),np.isnan(y))
        for key,p,q in zip(headers,x.T,y.T):
            good=np.isfinite(p)
            distinct=(p!=q)&good
            delta=np.abs(p[good]-q[good])
            checks.append(dict(score=reference.name,visit=n,mode=tag,measure=key,n=int(good.sum()),
                               differences=int(distinct.sum()),max_error=float(np.max(delta,initial=0.))))
            if key in ('hit5','union_count','positives','n','k5','precision5'):
                for i in np.flatnonzero(distinct):
                    different.append(dict(score=reference.name,visit=n,mode=tag,measure=key,sample_id=ids[i],
                                          saved=float(p[i]),calculated=float(q[i])))
    indices=list(zip(samples['mode'],samples['epoch']))
    src=samples['x'];now=scored['x']
    for i,(m,e) in enumerate(zip(scored['mode'],scored['epoch'])):
        j=indices.index((m,e))
        check(int(e),str(m),scored['fields'],src[j],now[i])
        check(int(e),str(m),['rel_%d_%d'%(x,y) for x in range(10) for y in range(3)],
              samples['bins'][j].reshape(len(ids),30),scored['bins'][i].reshape(len(ids),30))
    old=samples['pair'];current=scored['pair']
    for i,label in enumerate(scored['visits']):
        j=samples['visits'].tolist().index(label)
        check(str(label),'paired',scored['pair_fields'],old[j],current[i])
    if 'example' in scored:
        assert 'example' in samples
        if np.array_equal(scored['sizes'],samples['sizes']):
            ok=np.array_equal(scored['example'],samples['example'])
        else:ok=False
    else:ok=True
    samples.close();scored.close()
    return checks,different,ok,len(now)*len(ids)

def audit(scores,rerun,dest,exact=False):
    paths=sorted(rerun.glob('*.npz'))
    assert len(paths) in (5,45)
    if len(paths)==5:
        assert set(p.name for p in paths)=={'archive_pairtrack_%d.npz'%i for i in range(20261023,20261028)}
    dest.mkdir(exist_ok=False,parents=True)
    checks=[];changes=[];plots=True;count=0
    for path in paths:
        c,d,ok,n=compare_pair(scores/path.name,path)
        checks+=c;changes+=d;plots &= ok;count+=n
    assert count==(2990 if len(paths)==5 else 167440)
    for table,out in [(checks,'differences.csv'),(changes,'rank_counts.csv')]:
        if not table:continue
        with (dest/out).open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(table[0]));w.writeheader();w.writerows(table)
    summary=dict(files=len(paths),chain_weights=count,rows=len(checks),rank_or_count_fields_changed=len(changes),
                 mapped_pairs_exact=bool(plots),max_abs=max(v['max_error'] for v in checks),different_cells=sum(v['differences'] for v in checks))
    (dest/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary)
    if exact:assert summary['different_cells']==0 and plots
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('scores','rerun','dest'):p.add_argument(name,type=Path)
    p.add_argument('--exact',action='store_true',help='Require equality in the original computing environment.')
    a=p.parse_args()
    audit(a.scores,a.rerun,a.dest,a.exact)