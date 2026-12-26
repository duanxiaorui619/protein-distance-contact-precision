"""Independent readback of local-alignment and fragment exclusions from the supplied sequences."""
import csv, hashlib, math, json
from pathlib import Path
from collections import defaultdict,Counter
import parasail

def fasta(file):
    seqs={}
    with Path(file).open(encoding='utf-8-sig') as f:
        for line in f:
            s=line.strip()
            if s.startswith('>'):
                k=s[1:].split()[0]
                assert k not in seqs
                seqs[k]=''
            elif s:seqs[k]+=s
    assert all(hashlib.sha256(v.encode()).hexdigest()==k for k,v in seqs.items())
    return seqs

def records(file):
    with Path(file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def exact(queries,targets,shared=False):
    # Compare an ordered pair of nonoverlapping fragments in each sequence.
    index=defaultdict(list)
    for q,s in queries.items():
        for j in range(len(s)-11):index[s[j:j+12]].append((q,j))
    for key,t in targets.items():
        matches=defaultdict(list)
        for b in range(len(t)-11):
            for q,a in index.get(t[b:b+12],()):
                if shared and q==key:continue
                matches[q].append((a,b))
        for q,points in matches.items():
            hit=None
            for a,b in points:
                if len(t)>=b+18 and queries[q][a:a+18]==t[b:b+18]:hit='single';break
                if any(x>=a+12 and y>=b+12 for x,y in points):hit='double';break
            if hit:yield q,key,hit

def entropy(s):
    n=len(s)
    return -sum(v/n*math.log2(v/n) for v in Counter(s).values())

def qc(source):
    assert len({x['sequence'] for x in source})==len(set(x['pdb'] for x in source))==len({x['cluster'] for x in source})==len(source)
    for x in source:
        s=x['sequence']
        assert hashlib.sha256(s.encode()).hexdigest()==x['sequence_sha256']
        assert 40<=len(s)<=256 and int(x['resolved'])>=40 and int(x['resolved'])*10>=9*len(s)
        assert entropy(s)>=2.9 and max(Counter(s).values())<.35*len(s)
        assert all(entropy(s[i:i+30])>=1.8 for i in range(len(s)-29))

def test_rule(qsize,tsize,a,b,width,identity,score):
    if not width:return ''
    matched=identity/width
    if a/qsize>=.8 and b/tsize>=.8 and matched>=.3:return 'full30_80'
    if a<30 or b<30:return ''
    span=max(a,b) if qsize==tsize else a if qsize<tsize else b
    if score>=60 and span/min(qsize,tsize)>=.6 and matched>=.35:return 'short60_35'
    if score>=80 and min(a,b)>=50 and matched>=.4:return 'local50_40'
    if score>=70 and matched>=.6:return 'local30_60'
    return ''

def align(q,s,targets):
    cv=str.maketrans('OU','XX')
    profile=parasail.profile_create_16(s.translate(cv),parasail.blosum62)
    largest=-1;wide_n=0;maxid=None;hits=[];seen=0
    for target,t in targets:
        trace=parasail.sw_trace_striped_profile_16(profile,t,11,1)
        if trace.saturated:raise OverflowError(target)
        score=max(0,trace.score)
        seen+=1
        if score:
            tb=trace.traceback
            left=tb.query;right=tb.ref
            n=len(left)
            a=len(left.replace('-',''));b=len(right.replace('-',''))
            same=sum(map(str.__eq__,left,right))
            what=test_rule(len(s),len(t),a,b,n,same,score)
            if what:hits.append((q,target,what))
            if a/len(s)>=.8 and b/len(t)>=.8:
                wide_n+=1
                if maxid is None or same/n>maxid[0]/maxid[1]:
                    maxid=(same,n,target)
        else:a=b=n=same=0
        if score>largest:
            largest=score
            record=dict(query=q,target=target,raw_score=score,query_span=a,target_span=b,columns=n,identical=same)
    if seen==0:return dict(query=q,targets=0,hits=[])
    return dict(**record,targets=seen,coverage80=wide_n,closest_covered=maxid,hits=hits)

def index(rows):
    return {r['sample_id']:r['sequence'] for r in rows}

def check(data,guard,dev,repeats,training,save):
    v=records(data/'chains.csv')
    qc(v)
    validation=index(v)
    protected=fasta(guard)
    pool=index(records(training))
    current_dev=index([x for x in records(dev) if x['split']=='dev'])
    groups=[('validation_history',validation,protected,False),('validation_train',validation,pool,False),
            ('development_train',current_dev,pool,False),('validation_self',validation,validation,True)]
    assert len(v)==299 and len(protected)==95335 and len(current_dev)==66 and len(pool)==4264
    near={x['sample_id']:x for x in records(data/'historical_nearest.csv')}
    loc={x['query']:x for x in records(data/'top_neighbors.csv') if x['split']=='union'}
    union={x['sample_id'] for x in records(repeats)}
    assert union==set(pool)
    results=[]
    for t,queries,targets,shared in groups:
        assert shared or not set(queries.values())&set(targets.values())
        frags=list(exact(queries,targets,shared))
        assert not frags,frags[:3]
        reference=[(k,z.replace('O','X').replace('U','X')) for k,z in targets.items()]
        done=0
        for j,(sid,s) in enumerate(queries.items()):
            if shared and j+1==len(queries):continue
            def work():
                return align(sid,s,reference[j+1:] if shared else reference)
            result=save(t,j,sid,work)
            assert result['query']==sid and not result['hits'],result
            if t in ('validation_history','validation_train'):
                expected=(near if t=='validation_history' else loc)[sid]
                for k in ('raw_score','query_span','target_span','columns','identical','target'):
                    assert str(result[k])==str(expected[k]),(t,j,sid,k,result[k],expected[k])
                assert int(expected['coverage80' if t=='validation_history' else 'covered'])==result['coverage80']
                if result['coverage80']:
                    z=result['closest_covered']
                    keys=('max_covered_matches','max_covered_columns','nearest_covered') if t=='validation_history' else ('max_id80_same','max_id80_den','max_id80_target')
                    assert all(str(x)==expected[k] for x,k in zip(z,keys))
            done+=result['targets']
        assert done==(len(queries)*(len(queries)-1)//2 if shared else len(queries)*len(targets))
        results.append(dict(test=t,queries=len(queries),targets=len(targets),alignments=done,flags=0,fragments=0))
    return results

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    a=ap.parse_args()
    def calculate(t,j,sid,fn):
        if not j%25:print(t,j,flush=True)
        return fn()
    root=a.folder
    print(check(root/'validation',root/'screen'/'protected.fa',root/'development'/'chains.csv',
                root/'sampling'/'sample.csv',root/'training'/'chains.csv',calculate))