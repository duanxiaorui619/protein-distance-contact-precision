"""Reconstruct the two rounds of training representative selection from the reported edges."""
from pathlib import Path
import csv, hashlib
from collections import defaultdict,Counter

def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def components(nodes,edges):
    # Traverse an undirected graph, including singleton nodes and non-representative bridges.
    adjacency={h:set() for h in nodes}
    for i,j in edges:
        assert i!=j
        adjacency[i].add(j)
        adjacency[j].add(i)
    used=set()
    for k in sorted(nodes):
        if k in used:continue
        group={k};stack=[k]
        while stack:
            x=stack.pop()
            fresh=adjacency[x]-group
            group.update(fresh)
            stack.extend(fresh)
        assert not used&group and k==min(group)
        used.update(group)
        yield k,group
    assert used==set(nodes)

def priority(record):
    final=hashlib.sha256((record['pdb']+'_'+record['auth']).encode('ascii')).hexdigest()
    missing=1-int(record['resolved'])/int(record['length'])
    return record['source']!='archive',missing,float(record['resolution']),final

def check(root):
    sf=root/'screen';where=sf/'joint'
    pre=load(where/'candidates.csv')
    lookup={v['seqsha']:v for v in pre}
    assert len(pre)==len(lookup)==4432
    assert Counter(v['source'] for v in pre)=={'archive':3625,'additional':807}
    denied=load(sf/'training_exclusions.csv')
    assert len(denied)==30
    assert all(lookup[x['seqsha']]['sample_id']==x['sample_id'] and lookup[x['seqsha']]['disposition']==x['reason'] for x in denied)
    first=load(where/'precheck_matches.csv')
    marks=load(where/'precheck_roots.csv')
    queries={v['sequence'] for v in first}
    assert {t['seqsha'] for t in marks}<=queries
    roots={r['cluster'] for r in marks}
    block={v['seqsha'] for v in pre if v['cluster'] in roots}
    assert len(block)==4 and block=={r['seqsha'] for r in denied if r['reason']=='input_screen'}
    nodes=set(lookup)-block
    saved={r['seqsha']:r for r in load(where/'component_members.csv')}
    assert set(saved)==nodes and len(nodes)==4428
    previous=load(where/'earlier_groups.csv')
    refs={r['sequence_sha256'] for r in previous}
    assert len(refs)==len(previous)==7146 and not nodes&refs
    assert refs<=set((sf/'protected_sha256.txt').read_text(encoding='ascii').split())
    assert {v['seqsha'] for v in load(root/'discovery/representatives.csv')}<={r['sequence_sha256'] for r in previous if 'discovery' in r['roles'].split('|')}
    assert {v['sequence_sha256'] for v in load(root/'development/chains.csv')}=={r['sequence_sha256'] for r in previous if 'dev66' in r['roles'].split('|')}
    lookup_edges=defaultdict(set)
    veto=defaultdict(set)
    mm=load(where/'mm_matches.csv')
    calls=load(where/'mm_runs.csv')
    totals=Counter(r['search'] for r in mm)
    assert len(calls)==len({x['search'] for x in calls})==21
    for r in calls:
        name=r['search']
        assert totals[name]==int(r['nonself'])==int(r['rows'])-int(r['selfs'])
        if name.startswith('j2r0_') or name.startswith('j2_final_') or name in ('union_0775_forward','union_0775_reverse'):
            assert not totals[name]
        if name.endswith('_inside') or name in ('j2_final_union_both','union_0775_selfraw'):
            assert r['queries']==r['targets']==r['selfs']
        if name.startswith('j2r0_') and name.endswith('_inside'):assert r['selfs']=='4264'
        if name=='j2_final_union_both':assert r['selfs']=='4630'
    for v in mm:
        a,b,name=v['query'],v['target'],v['search']
        assert a!=b and float(v['identity'])>=.299 and min(float(v['qcov']),float(v['tcov']))>=.799
        if name in ('union_0775_self','union_0775_selfraw'):
            lookup_edges[tuple(sorted([a,b]))].add('mm_internal')
        else:
            if name.endswith('_history_train'):a,b=b,a
            assert a in nodes and b in refs
            veto[a,b].add(name)
    assert set(lookup_edges)=={(x['a'],x['b']) for x in load(sf/'rescreen_links.csv')}
    first_panel={min(group,key=lambda h:priority(lookup[h])) for _,group in components(nodes,lookup_edges)}
    assert len(first_panel)==4402 and first_panel=={h for h in nodes if lookup[h]['disposition']=='representative'}
    assert nodes-first_panel=={r['seqsha'] for r in denied if r['reason']=='merged_after_rescreen'}
    sw=load(where/'ordered_matches.csv')
    assert len(sw)==len({(v['query'],v['target']) for v in sw})
    interim=set()
    for v in sw:
        a,b=v['query'],v['target']
        z=int(v['columns'])
        assert 0<int(v['identical'])<=min(int(v['query_span']),int(v['target_span']))<=z
        assert 10*int(v['identical'])>=3*z
        for axis in ('query','target'):
            n=int(v[axis+'_length']);u=int(v[axis+'_span'])
            if v[axis] in nodes:assert n==int(lookup[v[axis]]['length'])
            assert u<=n and 5*u>=4*n and u<=z
        if a in refs:a,b=b,a
        assert a in nodes
        if b in refs:
            mode='sw_earlier' if a in first_panel else 'sw_bridge'
            veto[a,b].add(mode)
        else:
            assert b in nodes
            mode='sw_internal' if a in first_panel and b in first_panel else 'sw_bridge'
            pair=tuple(sorted([a,b]))
            if mode=='sw_internal':interim.add(pair)
            lookup_edges[pair].add(mode)
        assert mode==v['method']
    mid=dict(components(first_panel,interim))
    assert len(interim)==59 and len(mid)==4343
    assert lookup_edges=={(r['a'],r['b']):set(r['methods'].split('|')) for r in load(where/'edges.csv')}
    assert veto=={(r['training'],r['reference']):set(r['methods'].split('|')) for r in load(where/'library_links.csv')}
    all_groups=dict(components(nodes,lookup_edges))
    found={h for h,k in veto}
    chosen=[];lost=0
    for name,g in all_groups.items():
        survivor=min(first_panel&g,key=lambda v:priority(lookup[v]))
        prior=bool(found&g)
        if prior:lost+=1
        else:chosen.append((name,survivor))
        for h in g:
            record=saved[h]
            assert record['component']==name
            assert record['candidate_id']==(lookup[h]['sample_id'] if h in first_panel else '')
            assert [int(record[k]) for k in ('preferred','old_representative','historical_veto','self_veto')]==[h==survivor,h in first_panel,prior,0]
            assert record['decision']==('earlier_component' if prior else 'retained' if survivor==h else 'merged')
    pool=load(root/'training/chains.csv')
    meta={x['sample_id']:x for x in load(root/'training/metadata.csv')}
    assert len(pool)==len(meta)==len(chosen)==4264
    assert chosen==[(q['cluster'],q['sequence_sha256']) for q in pool]
    for x in pool:
        p=lookup[x['sequence_sha256']]
        q=meta[x['sample_id']]
        assert all(x[k]==p[k] for k in ['pdb','sample_id','length','resolved'])
        assert p['auth']==q['auth'] and p['source']==q['source'] and float(p['resolution'])==float(q['resolution'])
    assert len(set(x['pdb'] for x in pool))==len(pool)
    assert {x['sample_id'] for x in pool}=={r['sample_id'] for r in load(root/'sampling/sample.csv')}
    assert len(all_groups)==4341 and len(veto)==141 and lost==77
    retained=set(h for k,h in chosen)
    assert not retained&found and not any(a in retained and b in retained for a,b in lookup_edges)
    brief,=load(where/'summary.csv')
    inside=sum(r['query'] in nodes and r['target'] in nodes for r in sw)
    result=dict(premerge=len(nodes),combined_components=len(all_groups),largest=max(map(len,all_groups.values())),earlier_components=lost,
                union_links=len(lookup_edges),earlier_links=len(veto),original_representatives=len(first_panel),kept=len(pool),
                archive=sum(v['source']=='archive' for v in meta.values()),additional=sum(v['source']=='additional' for v in meta.values()),
                ordered_inside=len(nodes)*(len(nodes)-1),ordered_earlier=2*len(nodes)*len(refs),internal_flags=inside,earlier_flags=len(sw)-inside)
    assert all(int(brief[k])==v for k,v in result.items())
    return result

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    print(check(cli.parse_args().root))