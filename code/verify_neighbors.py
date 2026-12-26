"""Verify each reported nearest-neighbor alignment on the included query and target sequences."""
from pathlib import Path
import hashlib, collections, csv, json
import parasail
from verify_separation import records,fasta,test_rule

def sequence(catalog):
    return {r['sample_id']:r['sequence'] for r in catalog}

def traceback(q,t):
    norm=str.maketrans('OU','XX')
    profile=parasail.profile_create_16(q.translate(norm),parasail.blosum62)
    trace=parasail.sw_trace_striped_profile_16(profile,t.translate(norm),11,1)
    assert not trace.saturated and trace.score>0
    tb=trace.traceback
    left,right=tb.query,tb.ref
    aligned=len(left)
    a,b=len(left.replace('-','')),len(right.replace('-',''))
    equal=sum(map(str.__eq__,left,right))
    hit=test_rule(len(q),len(t),a,b,aligned,equal,trace.score)
    assert hit==''
    return dict(raw_score=trace.score,query_span=a,target_span=b,columns=aligned,identical=equal,query_start0=trace.end_query-a+1,
                target_start0=trace.end_ref-b+1,query_length=len(q),target_length=len(t))

def audit(root):
    data=root/'validation'
    scr=root/'screen'
    v=sequence(records(data/'chains.csv'))
    t=sequence(records(root/'training/chains.csv'))
    d=sequence(records(root/'development/chains.csv'))
    w=records(root/'discovery/training_sequences.csv')
    hist=fasta(scr/'history_neighbors.fa')
    protected=set((scr/'protected_sha256.txt').read_text('ascii').splitlines())
    assert set(hist)<=protected
    aliases=collections.defaultdict(list)
    for q in records(scr/'history_aliases.csv'):
        aliases[q['sequence_sha256']].append(q)
    assert set(hist)==set(aliases)
    for k,a in aliases.items():
        assert all(int(r['catalog_hits'])==sum(bool(x['pdb']) for x in a) for r in a)
    samples={'development':d,'union':t,'history1024':sequence(w[:1024]),'history1536':sequence(w),'protected':hist}
    panels=collections.defaultdict(dict)
    for r in records(root/'sampling/sample.csv'):
        for n in [1024,4096]:
            if int(r['rank'])<=n:
                sid=r['sample_id']
                panels['n%d_r%s'%(n,r['replicate'])][sid]=t[sid]
    samples.update(panels)
    assert len(samples)==15
    allpairs={}
    detailed=collections.defaultdict(list)
    def align(sid,name,tag):
        seq=samples[tag][name]
        ident=(sid,seq)
        if ident not in allpairs:allpairs[ident]=traceback(v[sid],seq)
        return allpairs[ident]
    for file in ('historical_nearest','top_neighbors'):
        for r in records(data/(file+'.csv')):
            prior=file=='historical_nearest'
            tag='protected' if prior else r['split']
            sid=r['sample_id' if prior else 'query']
            endpoint=r['target']
            z=align(sid,endpoint,tag)
            assert all(int(r[k])==value for k,value in z.items()),(sid,tag,endpoint,r,z)
            assert int(r['targets' if prior else 'n'])==(len(protected) if prior else len(samples[tag]))
            name=r['nearest_covered' if prior else 'max_id80_target']
            covered=int(r['coverage80' if prior else 'covered'])
            assert bool(covered)==bool(name)
            if name:
                d0=align(sid,name,tag)
                count=int(r['max_covered_matches' if prior else 'max_id80_same'])
                width=int(r['max_covered_columns' if prior else 'max_id80_den'])
                assert count==d0['identical'] and width==d0['columns']
                assert 10*count<3*width
                for prefix in ('query','target'):
                    assert 5*d0[prefix+'_span']>=4*d0[prefix+'_length']
                detailed[tag].append((count/width,sid,name,count,width,d0['raw_score']))
    assert len(detailed)==15
    return dict(alignments=len(allpairs),references=len(aliases),highest_identity={
       k:dict(queries=len(a),maximum=max(a)) for k,a in sorted(detailed.items())})

if __name__=='__main__':
    import argparse
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))