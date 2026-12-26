"""Rebuild the component decisions from the pre-score screens, including unselected members."""
import csv,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations

def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def identifiers(r):
    for tag in ('uniprot','cath','pfam','pdb'):
        for q in r[tag].split('|'):
            if q:yield tag,q

def supplements(root):
    from member_alignments import inputs,exact
    decisions,index,current,ordered,allseq,library,train,dev,old=inputs(root)
    family=defaultdict(set)
    for r in read(root/'screen/protected_annotation_ids.csv'):
        family[r['family'],r['identifier']].add('history')
    for r in read(root/'screen/excluded_entries.csv'):
        family['pdb',r['pdb']].add('history')
    for r in read(root/'screen/annotation_ids.csv'):
        if r['split'] in ('new_union','development','archive1024','archive1536'):
            for d in identifiers(r):family[d].add(r['split'])
    links=set()
    labels=defaultdict(set)
    for r in decisions:
        if not r['final_group']:continue
        item=index[r['entity']]
        for x in identifiers(item):
            labels[x].add(r['seqsha'])
    for (tag,ident),seqs in labels.items():
        for u,v in combinations(sorted(seqs),2):links.add(('members',u,v,tag,ident))
        for source in family.get((tag,ident),set()):
            for u in seqs:links.add((source,u,ident,tag,ident))
    for label,targets in [('members',allseq),('history',library),('new_union',train),('development',dev),('archive1024',old)]:
        # Requiring two non-overlapping ordered matches is symmetric in the two sequences.
        for u,v,kind in exact(dict(allseq),dict(targets),label=='members'):
            if label!='members' or u<v:links.add((label,u,v,'fragment',kind))
    for r in read(root/'screen/alternate_hits.csv'):
        if r['seqsha'] in current:links.add(('history',r['seqsha'],r['reference'],'alternate',r['search']))
    return [dict(source=l,member=u,other=v,criterion=k,detail=s) for l,u,v,k,s in sorted(links)]

def table(x):
    return [{k:str(v) for k,v in row.items()} for row in x]

def summaries(reports):
    return [dict(label=r['label'],queries=r['queries'],targets=r['targets'],comparisons=r['n'],matches=len(r['hits'])) for r in reports]
def flatten(reports):
    return [dict(label=r['label'],**{k:e[k] for k in ['query','target','query_length','target_length','score','query_span','target_span','columns','identical','rule']}) for r in reports for e in r['hits']]

def reconstruct(root,comparisons,hits,extra):
    decisions=read(root/'screen/decisions.csv')
    groups=[r for r in decisions if r['final_group']]
    codes={q['seqsha']:q['final_group'] for q in groups}
    assert len(codes)==420 and len(set(codes.values()))==302
    frozen=[s for s in groups if s['reason']=='retained']
    assert len(frozen)==300
    links=[]
    for r in read(root/'screen/edges.csv'):
        links.append((r['query'],r['target']))
    assert len(links)==673
    counts=Counter(r['label'] for r in hits)
    split={'members':(420,420),'new_members':(4264,420),'members_new':(420,4264),'dev_members':(66,420),
       'members_dev':(420,66),'old_members':(1024,420),'members_old':(420,1024),
       'library_others':(95335,120),'others_library':(120,95335),'panel_library':(300,95335),'library_panel':(95335,300)}
    assert set(split)=={r['label'] for r in comparisons} and len(comparisons)==11
    for rec in comparisons:
        name=rec['label']
        a,b=map(int,(rec['queries'],rec['targets']))
        assert (a,b)==split[name] and counts[name]==int(rec['matches'])
        assert int(rec['comparisons'])==a*(b-int(name=='members'))
    alarms=[]
    for r in hits:
        t=r['label']
        a,b=r['query'],r['target']
        if t=='members':links.append((a,b))
        else:
            u,v=(a,b) if t.startswith(('members_','others_','panel_')) else (b,a)
            assert u in codes
            alarms.append((u,t,v,r['rule']))
    for e in extra:
        u,v=e['member'],e['other']
        if e['source']=='members':links.append((u,v))
        else:alarms.append((u,e['source'],v,e['criterion']))
    # Each original group is kept intact even if multiple equal-scoring tracebacks exist.
    parent={g:g for g in set(codes.values())}
    def find(z):
        if parent[z]!=z:parent[z]=find(parent[z])
        return parent[z]
    for u,v in links:
        i,j=find(codes[u]),find(codes[v])
        parent[max(i,j)]=min(i,j)
    conflict=defaultdict(set)
    references=[]
    for u,ref,v,reason in sorted(alarms):
        group=find(codes[u])
        conflict[group].add(ref)
        references.append(dict(component=group,group=codes[u],member=u,source=ref,other=v,criterion=reason))
    called={}
    disposition=[]
    for f in frozen:
        group=f['final_group']
        component=find(group)
        reasons='|'.join(sorted(conflict.get(component,set())))
        status='excluded' if reasons else ('merged' if component in called else 'kept')
        if status=='kept':called[component]=f['entity']
        disposition.append(dict(entity=f['entity'],pdb=f['pdb'],auth=f['auth'],label=f['label'],sequence_sha256=f['seqsha'],
                       original_group=group,component=component,status=status,reasons=reasons,representative=called.get(component,'')))
    assert len(set(q['original_group'] for q in disposition))==300
    return disposition,references,dict(eligible=len(groups),sequences=len(codes),initial=len(parent),
             joined=len(set(map(find,parent))),at_risk=len(conflict),retained=len(called),flags=len(references))

def audit(root):
    d=root/'screen/review'
    comparisons=read(d/'counts.csv')
    matches=read(d/'alignment_flags.csv')
    aliases=read(d/'additional_links.csv')
    result,alarm,summary=reconstruct(root,comparisons,matches,aliases)
    assert result==read(d/'decisions.csv') and alarm==read(d/'crossings.csv')
    panel=read(root/'validation/chains.csv')
    current={r['sequence_sha256'] for r in panel}
    assert current=={r['sequence_sha256'] for r in result if r['status']=='kept'}
    assert len(set(r['component'] for r in result if r['status']=='kept'))==len(panel)
    assert [r['cluster'] for r in panel]==sorted(r['original_group'] for r in result if r['status']=='kept')
    assert len(panel)==summary['retained'] and 250<=len(panel)<300
    assert all(t['pdb']!='9BK6' for t in panel)
    return summary

def compare(root,reports):
    d=root/'screen/review'
    assert table(flatten(reports))==read(d/'alignment_flags.csv')
    assert table(summaries(reports))==read(d/'counts.csv')
    assert supplements(root)==read(d/'additional_links.csv')
    return audit(root)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--full',action='store_true',help='Recompute all directed comparisons from the extended files.')
    args=ap.parse_args()
    if args.full:
        from member_alignments import run
        def calc(tag,j,evaluate):
            if j%1000==0:print(tag,j,flush=True)
            return evaluate()
        print(compare(args.root,run(args.root,calc)))
    else:print(audit(args.root))