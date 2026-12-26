"""Read the full set of eligible sequence components before scoring. No model parameters are needed."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv, hashlib, json
import parasail
from verify_separation import records, fasta, exact, test_rule

def digest(x):
    return hashlib.sha256(x.encode('ascii')).hexdigest()

def inputs(root):
    pool=records(root/'screen/decisions.csv')
    candidates={e['entity']:e for e in records(root/'screen/candidates.csv')}
    assert len(pool)==1445 and len(candidates)==1608
    eligible=[w for w in pool if w['final_group']]
    reps=[w for w in eligible if w['reason']=='retained']
    assert len(eligible)==525 and len(reps)==300
    groups={w['seqsha']:w['final_group'] for w in eligible}
    assert len(groups)==420 and len(set(groups.values()))==302 and len({r['final_group'] for r in reps})==300
    assert all(groups[w['seqsha']]==w['final_group'] for w in eligible)
    seq={}
    for x in eligible:
        y=candidates[x['entity']]
        z=digest(y['sequence'])
        assert z==x['seqsha']==y['seqsha'] and y['pdb']==x['pdb']
        seq[z]=y['sequence']
    ordered=sorted((r['final_group'],r['pdb']+'_'+r['label'],r['seqsha']) for r in reps)
    panel=[(k,seq[k]) for _,_,k in ordered]
    assert len(set(v[0] for v in panel))==300
    remaining=sorted((k,s) for k,s in seq.items() if k not in dict(panel))
    allseq=panel+remaining
    assert len(remaining)==120
    library=[(k,v.translate(str.maketrans('UO','XX'))) for k,v in sorted(fasta(root/'screen/protected.fa').items())]
    assert len(library)==95335
    train=[(r['sample_id'],r['sequence']) for r in records(root/'training/chains.csv')]
    dev=[(r['sample_id'],r['sequence']) for r in records(root/'development/chains.csv')]
    old=[(r['sample_id'],r['sequence']) for r in records(root/'discovery/training_sequences.csv')[:1024]]
    assert (len(train),len(dev),len(old))==(4264,66,1024)
    assert all(digest(v) in dictlib for dictlib in [dict(library)] for _,v in dev+old)
    return pool,candidates,groups,ordered,allseq,library,train,dev,old

def align(left,right,within=False):
    visited=0
    out=[]
    for uid,s in left:
        profile=parasail.profile_create_16(s,parasail.blosum62)
        for vid,t in right:
            if within and uid==vid:continue
            v=parasail.sw_trace_striped_profile_16(profile,t,11,1)
            if v.saturated:raise OverflowError((uid,vid))
            visited+=1
            if v.score<=0:continue
            trace=v.traceback
            u,w=trace.query,trace.ref
            length=len(u)
            a=length-u.count('-');b=length-w.count('-')
            same=sum(map(str.__eq__,u,w))
            criterion=test_rule(len(s),len(t),a,b,length,same,v.score)
            if criterion:
                out.append(dict(query=uid,target=vid,query_length=len(s),target_length=len(t),score=v.score,
                     query_span=a,target_span=b,columns=length,identical=same,identity=same/length,rule=criterion))
    return dict(n=visited,hits=out)
def layout(root):
    pool,candidates,groups,order,allseq,library,train,dev,old=inputs(root)
    plans=[('members',allseq,allseq,20),('new_members',train,allseq,100),('members_new',allseq,train,10),
           ('dev_members',dev,allseq,66),('members_dev',allseq,dev,100),('old_members',old,allseq,100),
           ('members_old',allseq,old,50),('library_others',library,allseq[300:],100),
           ('others_library',allseq[300:],library,1),('panel_library',allseq[:300],library,1),
           ('library_panel',library,allseq[:300],100)]
    return plans

def run(root,save,requested=None,prior=None):
    summary=[]
    for label,q,t,block in layout(root):
        if requested is not None and label not in requested:continue
        found=[]
        n=0
        for start in range(0,len(q),block):
            if prior is not None and label=='library_panel':
                part=prior(label,start)
            else:
                part=save(label,start,lambda:align(q[start:start+block],t,label=='members'))
            expected=min(block,len(q)-start)*(len(t)-int(label=='members'))
            assert part['n']==expected
            n+=part['n'];found.extend(part['hits'])
        assert n==len(q)*(len(t)-int(label=='members'))
        summary.append(dict(label=label,queries=len(q),targets=len(t),n=n,hits=found))
    return summary

def representatives(root):
    pool,_,groups,order,allseq,lib,train,dev,old=inputs(root)
    return [(s,g,k) for g,s,k in order]
if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('root',type=Path)
    args.add_argument('--part',nargs='+')
    args.add_argument('--save',type=Path)
    a=args.parse_args()
    def calc(label,i,do):
        if i%1000==0:print(label,i,flush=True)
        return do()
    results=run(a.root,calc,a.part)
    for row in results:print(row['label'],row['n'],len(row['hits']))
    if a.save:
        with a.save.open('x',encoding='utf8') as f:json.dump(results,f,indent=2)