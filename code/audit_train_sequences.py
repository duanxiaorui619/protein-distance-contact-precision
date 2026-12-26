"""Recalculate all directed training-screen flags using the expanded FASTA files."""
from pathlib import Path
import argparse, csv, hashlib, json, os, uuid
import parasail

def fasta(path):
    items={}
    with path.open(encoding='ascii') as f:
        for header in f:
            assert header.startswith('>')
            name=header[1:].strip()
            s=next(f).strip()
            assert name==hashlib.sha256(s.encode('ascii')).hexdigest() and name not in items
            items[name]=s
    return items

def data(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def iterate(folder):
    scr=folder/'screen/joint'
    candidate=fasta(scr/'candidate.fa')
    earlier=fasta(scr/'earlier.fa')
    assert len(candidate)==4428 and len(earlier)==7146 and not candidate.keys()&earlier.keys()
    assert set(candidate)=={r['seqsha'] for r in data(scr/'component_members.csv')}
    assert set(earlier)=={r['sequence_sha256'] for r in data(scr/'earlier_groups.csv')}
    assert not any('O' in v or 'U' in v for v in [*candidate.values(),*earlier.values()])
    if (folder/'screen/protected.fa').exists():
        protected=fasta(folder/'screen/protected.fa')
        assert all(protected[k]==v for k,v in earlier.items())
    selected={r['sequence_sha256']:r['sequence'] for r in data(folder/'training/chains.csv')}
    assert len(selected)==4264 and all(candidate[k]==v for k,v in selected.items())
    return candidate,earlier,selected

def flags(qid,s,targets,locked=None):
    # A failed end coordinate makes 80% coverage impossible even for an alignment starting at residue one.
    profile=parasail.profile_create_16(s,parasail.blosum62)
    result=[]
    for tid,t in targets:
        if qid==tid:continue
        match=parasail.sw_trace_striped_profile_16(profile,t,11,1)
        if match.saturated:raise OverflowError((qid,tid))
        if match.score<=0:continue
        if 5*(match.end_ref+1)<4*len(t) or 5*(match.end_query+1)<4*len(s):continue
        path=match.traceback
        a,b=path.query,path.ref
        width=len(a)
        left=width-a.count('-')
        right=width-b.count('-')
        assert len(b)==width and width>0 and left<=match.end_query+1 and right<=match.end_ref+1
        if min(5*left-4*len(s),5*right-4*len(t))<0:continue
        same=sum(x==y for x,y in zip(a,b))
        if same*10>=3*width:
            row=(qid,tid,match.score,len(s),len(t),left,right,width,same)
            if locked is not None:assert row in locked,row
            result.append(row)
    return result

def fingerprint(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode('ascii')).hexdigest()

def read_table(root):
    p=root/'screen/joint/ordered_matches.csv'
    fields='score query_length target_length query_span target_span columns identical'.split()
    rows=data(p)
    expected={(r['query'],r['target'],*(int(r[k]) for k in fields)) for r in rows}
    assert len(expected)==len(rows)==452
    return expected

def run(root,mode,save):
    first,earlier,chosen=iterate(root)
    expected=read_table(root)
    src=first if mode=='all' else chosen
    streams=[('internal',src,src),('forward',src,earlier),('reverse',earlier,src)]
    hits=set()
    counts={}
    observed={}
    n=16
    for title,q,t in streams:
        targets=sorted(t.items())
        queries=sorted(q.items())
        count=0
        signs=0
        wanted={r for r in expected if r[0] in q and r[1] in t}
        if mode=='retained':assert not wanted
        for start in range(0,len(q),n):
            part=queries[start:start+n]
            def calculate():
                return [item for k,s in part for item in flags(k,s,targets,expected)]
            evidence=list(map(tuple,save(title,start,calculate)))
            assert not hits.intersection(evidence)
            assert all(r[0] in dict(part) and r[1] in t and r in wanted for r in evidence)
            signs+=len(evidence)
            hits.update(evidence)
            count+=len(part)*(len(targets)-int(q is t))
        counts[title]=count
        observed[title]=signs
        assert hits.issuperset(wanted) and signs==len(wanted)
    assert hits==(expected if mode=='all' else set())
    assert sum(counts.values())==len(src)*(len(src)-1+2*len(earlier))
    return dict(mode=mode,ordered=counts,flags=observed,total=sum(counts.values()),version=parasail.__version__,evidence=fingerprint(sorted(hits)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['all','retained'],default='all')
    a=p.parse_args()
    root=a.root.resolve();out=a.output.resolve()
    if out.is_relative_to(root):raise ValueError('Use a separate directory outside the input data.')
    files=['candidate.fa','earlier.fa','component_members.csv','earlier_groups.csv','ordered_matches.csv']
    inputs=[root/'screen/joint'/x for x in files]+[root/'training/chains.csv',Path(__file__)]
    signature=fingerprint([a.mode,parasail.__version__]+[hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs])
    base=out/signature
    base.mkdir(parents=True,exist_ok=True)
    def stash(path,value):
        tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
        with tmp.open('x',encoding='ascii') as f:
            json.dump(value,f,sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    def save(title,start,fn):
        path=base/(title+'_%05d.json'%start)
        tag=fingerprint([signature,title,start])
        if not path.exists():
            rows=fn()
            stash(path,dict(task=tag,flags=rows,digest=fingerprint([tag,rows])))
        result=json.loads(path.read_text(encoding='ascii'))
        assert result['task']==tag and result['digest']==fingerprint([tag,result['flags']])
        if not start%320:print(title,start,flush=True)
        return result['flags']
    report=run(root,a.mode,save)
    stash(base/'summary.json',report)
    print(report)

if __name__=='__main__':main()