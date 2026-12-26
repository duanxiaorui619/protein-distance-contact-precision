"""Reconstruct the two shuffle rules without fitting a model. Python standard library only."""
import csv, hashlib, json, random, argparse
from collections import Counter, defaultdict
from pathlib import Path

def read_table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def digest(seq):
    return hashlib.sha256(json.dumps(seq,ensure_ascii=False,separators=(',',':')).encode('utf8')).hexdigest()

def permutation(n,rng_key):
    order=list(range(n))
    random.Random(rng_key).shuffle(order)
    return order

def check(root):
    if not __debug__:raise RuntimeError('This check requires assertions.')
    old=read_table(root/'discovery/choices.csv')
    seeds=sorted({int(r['seed']) for r in old})
    assert seeds==list(range(20261023,20261028))
    layout={(s,e) for s in seeds for e in range(5,41,5)}
    for arch in ['base','pairtrack','cnn']:
        for m in ['constant','fullAA']:
            assert {(int(r['seed']),int(r['epoch'])) for r in old if r['architecture']==arch and r['mode']==m}==layout
    assert len(old)==240
    grid=defaultdict(list)
    for seed in seeds:
        for epoch in range(1,41):
            h=digest(permutation(1024,seed+epoch))
            grid[h].append((seed,epoch))
    counts=Counter(map(len,grid.values()))
    assert counts==Counter({1:2,2:2,3:2,4:2,5:36})
    assert all(len({s+t for s,t in cells})==1 for cells in grid.values())
    assert all(len({s for s,t in cells})==len(cells) for cells in grid.values())
    sample=read_table(root/'sampling/sample.csv')
    panels=defaultdict(dict)
    for r in sample:panels[int(r['replicate'])][int(r['rank'])]=r['sample_id']
    assert len(panels)==5 and all(len(v)==4096 for v in panels.values())
    orders=read_table(root/'sampling/orders.csv')
    layout2={(s,k,e) for s in panels for k in [1024,4096] for e in range(1,41)}
    assert len(orders)==400
    assert {(int(r['replicate']),int(r['n']),int(r['epoch'])) for r in orders}==layout2
    unique=defaultdict(set)
    member=defaultdict(set)
    for r in orders:
        seed,n,epoch=map(int,(r['replicate'],r['n'],r['epoch']))
        payload=f'distance-contact-round2-v1|shuffle|{seed}|{n}|{epoch}'.encode('ascii')
        rng_key=int.from_bytes(hashlib.sha256(payload).digest()[:16],'big')
        assert rng_key==int(r['shuffle_key'])
        index=permutation(n,rng_key)
        assert r['order_sha256']==digest(index)
        assert r['members_sha256']==digest([panels[seed][i+1] for i in index])
        unique[n].add(r['order_sha256'])
        member[n].add(r['members_sha256'])
    assert len(set(grid)&unique[1024])==0
    assert all(len(unique[k])==len(member[k])==200 for k in [1024,4096])
    return dict(archived=dict(seed_epochs=sum(len(v) for v in grid.values()),unique_permutations=len(grid),
                              multiplicities=dict(sorted(counts.items())),same_time_across_seeds=0),
                new={n:dict(seed_epochs=200,unique_permutations=len(unique[n]),unique_membership_sequences=len(member[n])) for n in sorted(unique)})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(check(parser.parse_args().folder),indent=2,sort_keys=True))