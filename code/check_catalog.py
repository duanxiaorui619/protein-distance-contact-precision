"""Check development selection, chain exposures, nesting, readout identities and original numerical precision."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, csv, re, math, argparse
import numpy as np
from check_orders import check as orders
from nested import initialization,loader,REPEATS

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            assert None not in r and None not in r.values()
            yield r
def array_rows(filename,z):
    for name in z:
        a=z[name]
        yield dict(file=filename,field=name,dtype=a.dtype.str,shape='x'.join(map(str,a.shape)),bytes=a.nbytes,
                   sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())

def training(root):
    order=orders(root)
    all_rows=list(rows(root/'weights.csv'))
    assert len(all_rows)==len({v['file'] for v in all_rows})==len({v['sha256'] for v in all_rows})==560
    lookup={}
    for r in all_rows:
        s,n,e=map(int,[r['seed'],r['train_n'],r['epoch']])
        group,mode,kind=r['origin'],r['mode'],r['architecture']
        assert group in ('archive','n1024','n4096') and mode in ('constant','fullAA') and kind in ('pairtrack','base','cnn')
        assert r['file']==f'weights/{group}/{kind}/{mode}/{s}/epoch_{e:02d}.npz'
        assert re.fullmatch('[0-9a-f]{64}',r['sha256']) and int(r['distinct_chains'])==n
        assert e*n==4*int(r['updates'])==int(r['chains_exposed']) and e in range(5,41,5)
        if group=='archive':
            assert n==1024 and s in range(20261023,20261028)
            continue
        assert n in (1024,4096) and group=='n'+str(n) and s in REPEATS
        assert int(r['init_seed'])==initialization(s,kind) and int(r['loader_seed'])==loader(s,n)
        ident=s,n,kind,mode,e
        assert ident not in lookup
        lookup[ident]=r
    assert len(lookup)==480
    curve=defaultdict(dict)
    for r in rows(root/'trajectories.csv'):
        s,n,e=map(int,[r['seed'],r['train_n'],r['epoch']])
        arch,mode=r['architecture'],r['mode']
        k=s,n,arch,mode
        assert (k+(5,)) in lookup and e not in curve[k] and e in range(1,41)
        assert math.isfinite(float(r['train'])) and float(r['train'])>=0
        assert int(r['updates'])*4==e*n
        assert int(r['init_seed'])==initialization(s,arch) and int(r['loader_seed'])==loader(s,n)
        if e%5==0:
            assert math.isfinite(float(r['dev'])) and float(r['dev'])==float(lookup[k+(e,)]['dev_macro_NLL'])
        else:assert r['dev']==''
        curve[k][e]=r
    assert len(curve)==60 and all(len(q)==40 for q in curve.values())
    selection=Counter()
    updates=0
    for k,v in curve.items():
        best=min(range(5,41,5),key=lambda e:(float(v[e]['dev']),e))
        assert [e for e in range(5,41,5) if int(lookup[k+(e,)]['selected'])]==[best]
        updates+=int(v[40]['updates'])
        selection[best]+=1
        for step in [5120,10240]:
            e=4*step//k[1]
            assert int(lookup[k+(e,)]['updates'])==step
            assert int(lookup[k+(e,)]['chains_exposed'])==4*step
    assert updates==1536000
    return dict(order=order,new_updates=updates,new_states=len(lookup),new_curves=len(curve),epochs_chosen=dict(sorted(selection.items())))

def readouts(root,scores):
    synd=list(rows(root/'score_arrays.csv'))
    ids=[r['sample_id'] for r in rows(root/'validation/chains.csv')]
    inventory=sorted(rows(root/'scores.csv'),key=lambda r:r['file'])
    assert len(inventory)==45
    measured=[]
    sample_totals=0
    max_err=0.
    for rec in inventory:
        name=rec['file']
        assert name=='{origin}_{architecture}_{seed}.npz'.format(**rec)
        assert re.fullmatch(r'(n1024|n4096|archive)_(pairtrack|base|cnn)_\d+[.]npz',name)
        source=scores/name
        with np.load(source,allow_pickle=False) as z:
            assert z['sample_id'].tolist()==ids
            assert len(z['x'])==int(rec['models']) and int(rec['n'])==len(ids)==299
            assert len(z['pair'])==int(rec['comparisons'])
            measured.extend(array_rows(name,z))
            x=dict(zip(z['fields'].tolist(),z['x'].transpose(2,0,1)))
            sample_totals+=len(z['x'])*len(ids)
            assert not np.isinf(z['x']).any()
            assert np.isfinite(x['long']).all() and np.isfinite(x['precision5']).all()
            assert np.all((x['k5']>0)&(x['k5']<=x['n']))
            assert np.all((x['hit5']>=0)&(x['hit5']<=np.minimum(x['k5'],x['positives'])+1.e-12))
            np.testing.assert_allclose(x['hit5'],x['k5']*x['precision5'],atol=1.e-11,rtol=0)
            assert np.all(x['precision5'][x['positives']==0]==0)
            assert np.array_equal(np.isnan(x['ap']),x['positives']==0)
            assert np.all(x['error']<=1.e-9)
            max_err=max(max_err,float(x['error'].max()))
    assert len(measured)==len(synd)==407 and sample_totals==167440
    assert [{k:str(v) for k,v in r.items()} for r in measured]==synd
    return dict(cases=sample_totals,arrays=len(synd),max_decomposition_error=max_err)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Please enable assertions.')
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('scores',type=Path)
    a=ap.parse_args()
    print(json.dumps(dict(training=training(a.root),readouts=readouts(a.root,a.scores)),indent=2,allow_nan=False))