"""Check the two returned paths and certify the optimum using an independent scalar recurrence."""
import csv,hashlib,json
from pathlib import Path

def optimum(s,t,score_for):
    # Local alignment with an opening cost of 11 and an extension cost of 1.
    n=len(t)
    above=[0]*(n+1)
    vertical=[-10**7]*(n+1)
    peak=0
    for a in s:
        prev=above
        above=[0]*(n+1)
        horizontal=-10**7
        for j,b in enumerate(t,1):
            vertical[j]=max(prev[j]-11,vertical[j]-1)
            horizontal=max(above[j-1]-11,horizontal-1)
            above[j]=max(0,prev[j-1]+score_for(a,b),vertical[j],horizontal)
            peak=max(peak,above[j])
    return peak

def paths(member,ref):
    import parasail as lib
    import verify_separation as criteria
    table=lib.blosum62
    s,t=[s.translate(str.maketrans('UO','XX')) for s in (member,ref)]
    matrix=table.matrix
    codes=table.mapper
    score_for=lambda a,b:int(matrix[int(codes[ord(a)]),int(codes[ord(b)])])
    opt=optimum(s,t,score_for)
    assert opt>0 and opt==optimum(t,s,score_for)
    for tag,a,b in [('member_query',s,t),('reference_query',t,s)]:
        profile=lib.profile_create_16(a,table)
        result=lib.sw_trace_striped_profile_16(profile,b,11,1)
        assert not result.saturated and result.score==opt
        path=result.traceback
        u,v=path.query,path.ref
        assert len(u)==len(v)
        n=len(u)
        l=n-u.count('-')
        m=n-v.count('-')
        p=result.end_query+1-l;q=result.end_ref+1-m
        assert a[p:p+l]==u.replace('-','') and b[q:q+m]==v.replace('-','')
        total=0
        same=0
        previous=None
        for i,j in zip(u,v):
            assert i!='-' or j!='-'
            gap=1 if i=='-' else (2 if j=='-' else None)
            total+=score_for(i,j) if gap is None else (-1 if gap==previous else -11)
            previous=gap
            same+=int(i==j)
        assert total==opt
        rule=criteria.test_rule(len(a),len(b),l,m,n,same,opt)
        h=hashlib.sha256(((u+'\n'+v) if tag=='member_query' else (v+'\n'+u)).encode('ascii')).hexdigest()
        yield dict(direction=tag,score=opt,query_length=len(a),target_length=len(b),query_first=p+1,target_first=q+1,
            query_span=l,target_span=m,columns=n,identical=same,rule=rule,trace_sha256=h)

def records(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def inventory(root,counts):
    from verify_separation import fasta
    chains={r['seqsha']:r['sequence'] for r in records(root/'screen/candidates.csv')}
    train={r['sample_id']:r['sequence'] for r in records(root/'training/chains.csv')}
    prior={r['sample_id']:r['sequence'] for r in records(root/'discovery/training_sequences.csv')}
    dev={r['sample_id']:r['sequence'] for r in records(root/'development/chains.csv')}
    lib=root/'screen/protected.fa'
    if not lib.exists():lib=root/'screen/review/linked.fa'
    history=fasta(lib)
    seen=set()
    for c in counts:
        tag=c['label']
        if tag=='members':continue
        kind='history' if 'library' in tag else ('development' if 'dev' in tag else ('archive' if 'old' in tag else 'training'))
        ref={'history':history,'development':dev,'archive':prior,'training':train}[kind]
        x,y=(c['query'],c['target']) if tag.startswith(('panel_','others_','members_')) else (c['target'],c['query'])
        k=kind,x,y
        if k in seen:continue
        seen.add(k)
        data=list(paths(chains[x],ref[y]))
        assert any(q['rule'] for q in data)
        for r in data:yield dict(reference=kind,member=x,other=y,**r)

def check(root):
    folder=root/'screen/review'
    x=list(inventory(root,records(folder/'alignment_flags.csv')))
    assert [{k:str(v) for k,v in r.items()} for r in x]==records(folder/'paths.csv')
    assert all(a['score']==b['score'] for a,b in zip(x[::2],x[1::2]))
    return dict(pairs=len(x)//2,different=sum(a['trace_sha256']!=b['trace_sha256'] for a,b in zip(x[::2],x[1::2])))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    print(check(ap.parse_args().root))