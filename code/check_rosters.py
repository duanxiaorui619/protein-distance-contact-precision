"""Distinguish the earlier expansion list from the training records in the research archive."""
from pathlib import Path
import csv,hashlib,collections

def records(path):
    with path.open(encoding='utf-8-sig',newline='') as buf:
        for rec in csv.DictReader(buf):
            if 'sequence' in rec:assert hashlib.sha256(rec['sequence'].encode('ascii')).hexdigest()==rec['sequence_sha256']
            yield rec

def compute(root,setup):
    old=list(records(root/'discovery/training_sequences.csv'))
    train=list(records(root/'training/chains.csv'))
    meta={q['sample_id']:q for q in records(root/'training/metadata.csv')}
    registry={q['sample_id']:q for q in train}
    assert len(train)==len(registry)==len(meta)==4264 and set(registry)==set(meta)
    assert len(old)==len(set(r['sequence_sha256'] for r in old))==1536
    assert [q['origin'] for q in old]==['archive1024']*1024+['history_only']*512
    ids={r['pdb']:r['roles'].split('|') for r in records(root/'screen/excluded_entries.csv')}
    seq=set((root/'screen/protected_sha256.txt').read_text(encoding='ascii').split())
    test=list(records(root/'validation/chains.csv'))
    assert len(test)==299 and {r['pdb'] for r in test}.isdisjoint(ids)
    assert {r['sequence_sha256'] for r in test}.isdisjoint(seq)
    assert set(meta).isdisjoint({r['sample_id'] for r in test})
    prep=list(records(setup))
    def hashed(v):return {r['sequence_sha256']:r for r in v}
    def as_key(q):return (q['pdb'],q['chain'],q['sequence_sha256'])
    assert len(prep)==len(hashed(prep))==1536
    before=hashed(prep)
    after=hashed(old)
    assert len(set(before)&set(after))==1535
    assert len(set(map(as_key,prep))&set(map(as_key,old)))==1535
    assert {v['pdb'] for v in prep}=={p for p,labels in ids.items() if 'historical_expanded' in labels}
    for q in prep+old:assert q['pdb'] in ids and q['sequence_sha256'] in seq
    for r in train:
        assert int(meta[r['sample_id']]['prior_expansion'])==int(r['sequence_sha256'] in before)
    draw=collections.defaultdict(list)
    for r in records(root/'sampling/sample.csv'):
        group=draw[r['replicate']]
        assert int(r['rank'])==len(group)+1
        group.append(registry[r['sample_id']])
    old_summary={(r['replicate'],int(r['n'])):int(r['prior1536']) for r in records(root/'sampling/summary.csv')}
    checks=[]
    def compare(sample,seed):
        result=dict(group=seed,n=len(sample))
        for label,section in [('archive1024',old[:1024]),('preparation1536',prep),('reference1536',old)]:
            for col,measure in [('pdb','entries'),('sequence_sha256','sequences')]:
                result[label+'_'+measure]=len({r[col] for r in sample}&{r[col] for r in section})
        if seed!='union':assert old_summary[seed,len(sample)]==result['preparation1536_sequences']
        checks.append(result)
    compare(train,'union')
    for seed,selection in sorted(draw.items()):
        assert len(selection)==4096
        for size in [1024,4096]:compare(selection[:size],seed)
    assert len(checks)==11
    assert [checks[0][label+'_sequences'] for label in ('archive1024','preparation1536','reference1536')]==[186,269,270]
    delta=[]
    for source,primary,secondary in [('preparation1536',before,after),('reference1536',after,before)]:
        for h in sorted(set(primary)-set(secondary)):
            v=primary[h]
            z=hashed(train).get(h,{})
            delta.append(dict(group=source,entry=v['pdb'],chain=v['chain'],sequence_sha256=h,
                     new_train_id=z.get('sample_id',''),in_protected_entries=int(v['pdb'] in ids),
                     in_protected_sequences=int(h in seq)))
    assert [(r['entry'],r['chain'],r['new_train_id']) for r in delta]==[('1WEQ','A',''),('3UT7','A','3UT8_B')]
    return checks,delta

def verify(root):
    a,b=compute(root,root/'screen/preparation_ids.csv')
    for values,title in [(a,'sampling/historical_overlap.csv'),(b,'screen/roster_changes.csv')]:
        expected=list(records(root/title))
        assert [{k:str(v) for k,v in q.items()} for q in values]==expected
    print('Verified both historical lists. Sequence overlap with the new pool',a[0])

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    verify(ap.parse_args().root)