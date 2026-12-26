"""Reconstruct selection and overlap counts from the staged screening records."""
from pathlib import Path
import csv, hashlib
from collections import Counter, defaultdict
from statistics import median

def read(f):
    with f.open('r',encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))

def replay_graph(dec,edges):
    """A disjoint-set reconstruction including transitive connections."""
    parent={m['seqsha']:m['seqsha'] for m in dec if m['final_group']}
    def get(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for edge in edges:
        x,y=get(edge['query']),get(edge['target'])
        parent[max(x,y)]=min(x,y)
    groups={}
    for v in dec:
        k=v['final_group']
        if not k:continue
        assert get(v['seqsha'])==k
        if k in groups:assert v['reason']=='merged'
        else:
            assert v['reason']==('retained' if len(groups)<300 else 'target_limit')
            groups[k]=v
    assert len(groups)==len({get(i) for i in parent})
    return groups,parent

def audit(home):
    scr=home/'screen'
    index=read(scr/'candidates.csv')
    inventory=read(scr/'inventory.csv')
    def digest(t):return hashlib.sha256(t.encode('ascii')).hexdigest()
    def order(r):
        assert r['ranksha']==digest(r['entity'])
        assert r['seqsha']==digest(r['sequence'])
        return -int(r['support']),-int(r['release'].replace('-','')),float(r['resolution']),r['ranksha'],r['entity']
    assert index==sorted(index,key=order) and len(index)==1608
    orderids={}
    for v in index:
        j=orderids.setdefault(v['pdb'],len(orderids)+1)
        assert j==int(v['rank']) and (j-1)//100==int(v['batch'])
    assert len(orderids)==1452
    assert Counter((r['pdb'],r['seqsha']) for r in index)==Counter((r['pdb'],r['seqsha']) for r in inventory if r['reason']=='ordered')
    flow=[int(x['n']) for x in read(scr/'flow.csv')]
    assert len(flow)==27 and flow[2]-flow[3]==flow[4]
    if (scr/'initial_groups.csv').exists():
        keys=read(scr/'initial_groups.csv')
        assert len(keys)==flow[2] and sum(int(k['blocked']) for k in keys)==flow[3]
        assert {r['seqsha'] for r in inventory}=={r['seqsha'] for r in keys if r['blocked']=='0'}
    counts=Counter(r['reason'] for r in inventory)
    assert flow[5:12]==[len(inventory),counts['instance_mismatch']+counts['entity_mismatch'],counts['low_complexity'],
                       counts['shared_accession_or_family'],counts['exact_fragment'],len(index),len(orderids)]
    stages=read(scr/'batches.csv')
    assert len(stages)==13 and all(int(r['groups'])<300 for r in stages[:-1])
    assert int(stages[-1]['groups'])>=300
    checked=0
    for i,summary in enumerate(stages,1):
        cat=[r for r in index if int(r['batch'])<i]
        assert int(summary['batches'])==i and int(summary['entries'])==len({x['pdb'] for x in cat})==100*i
        assert int(summary['entities'])==len(cat)
        branch=scr if i==len(stages) else scr/'batches'/('%02d'%i)
        if not (branch/'decisions.csv').exists():
            assert i<len(stages)
            continue
        decisions=read(branch/'decisions.csv')
        relationships=read(branch/'edges.csv')
        assert [(r['entity'],r['seqsha']) for r in cat]==[(r['entity'],r['seqsha']) for r in decisions]
        groups,labels=replay_graph(decisions,relationships)
        for name,n in dict(eligible=sum(int(bool(r['final_group'])) for r in decisions),sequences=len(labels),
                           edges=len(relationships),groups=len(groups),retained=min(300,len(groups))).items():
            assert int(summary[name])==n
        checked+=1
    counts=Counter(r['reason'] for r in decisions)
    meta=read(home/'validation/metadata.csv')
    kept={x['entity'] for x in meta}
    reserved={q['entity'] for q in list(groups.values())[:300]}
    after=read(scr/'review/decisions.csv')
    assert len(after)==len(reserved)==300 and {d['entity'] for d in after}==reserved
    assert len(meta)==len(kept)==299 and kept=={r['entity'] for r in after if r['status']=='kept'}
    assert not {r['seqsha'] for r in decisions if r['reason']=='retained'}&{r['seqsha'] for r in read(scr/'alternate_hits.csv')}
    assert flow[12:]==[len({r['pdb'] for r in decisions}),len(decisions),len(index)-len(decisions),counts['nonstandard'],
                        sum(n for k,n in counts.items() if k.startswith('chain:')),sum(n for k,n in counts.items() if k.startswith('local_protected')),
                        counts['risk_component'],sum(bool(v['final_group']) for v in decisions),len(groups),counts['target_limit'],len(reserved),len(reserved)-len(meta),len(meta),
                        sum(int(r['supported']) for r in meta),sum(r['release']>'2026-12-23' for r in meta)]
    for r in read(scr/'group_size.csv'):
        k=r['group']
        assert r['chosen']==groups[k]['entity'] and int(r['included'])==int(r['chosen'] in reserved)
        assert int(r['entities'])==sum(v['final_group']==k for v in decisions)
        assert int(r['unique_sequences'])==len({v['seqsha'] for v in decisions if v['final_group']==k})
    order=read(home/'sampling/sample.csv')
    tr=read(home/'training/chains.csv')
    trainids={r['sample_id'] for r in tr}
    assert len(tr)==len({q['cluster'] for q in tr})==len(trainids)==4264
    assert {v['sample_id'] for v in order}==trainids
    assert len(order)==5*4096
    sets=defaultdict(set)
    for v in order:
        for n in (1024,4096):
            if int(v['rank'])<=n:sets[v['replicate'],n].add(v['sample_id'])
    assert len(sets)==10
    assert all(len(pool)==n and pool<=sets[s,4096] for (s,n),pool in sets.items())
    intersections={}
    for n in (1024,4096):
        l=[g for (s,k),g in sets.items() if k==n]
        shared=[len(x&y) for j,x in enumerate(l) for y in l[j+1:]]
        intersections[n]=(min(shared),median(shared),max(shared))
    neighbor=read(home/'validation/top_neighbors.csv')
    assert len(neighbor)==4186
    for v in neighbor:
        assert not v['rule']
        assert not v['max_id80'] or 10*int(v['max_id80_same'])<3*int(v['max_id80_den'])
    union=[v for v in neighbor if v['split']=='union']
    assert len(union)==299
    return dict(reviewed_batches=checked,final_entities=len(decisions),eligible_sequences=len(labels),groups=len(groups),
                assigned=len(meta),training_union=len(tr),intersections=intersections,nearest_rows=len(neighbor),
                max_identity_covered=max(float(v['max_id80']) for v in union if v['max_id80']))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    print(audit(p.parse_args().root))