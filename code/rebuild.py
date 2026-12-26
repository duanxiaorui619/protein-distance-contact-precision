"""Verify the files and recompute the contrasts and plotting inputs. Python and NumPy only."""
import sys, os
from pathlib import Path, PurePosixPath
import hashlib, json, argparse
if not __debug__:raise RuntimeError('Enable Python assertions.')
for name in ('OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from input_checks import audit as inputs
from trace_screen import audit as groups
from refit import replay
from inference import table,formatted
from tabulate_results import reproduce
from discovery_tables import discovery
from dense_store import make_draws,materialize
from display_values import build
from pooled_regions import detailed
import check_catalog, check_components, check_rosters, check_orders

def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as src:
        while chunk:=src.read(2**20):h.update(chunk)
    return h.hexdigest()

def verify(root):
    paths=set()
    for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        check,rel=line.split('  ',1)
        name=PurePosixPath(rel)
        target=root/name
        if (rel!=name.as_posix() or name.is_absolute() or '..' in name.parts or '\\' in rel or ':' in rel or
            not target.resolve().is_relative_to(root.resolve()) or rel in paths):raise ValueError(rel)
        paths.add(rel)
        if check!=filehash(target):raise ValueError('File digest differs: '+rel)
    return len(paths)

def validate_scores(root,work):
    inventory=table(root/'scores.csv')
    files={v['file'] for v in inventory}
    assert len(files)==len(inventory)==45
    assert files==set(p.name for p in work.glob('*.npz'))
    assert sum(int(x['n'])*int(x['models']) for x in inventory)==167440
    return files

def compare(actual,expected):
    if filehash(actual)==filehash(expected):return 'byte_equal'
    a=table(actual);b=table(expected)
    assert len(a)==len(b)>0
    for i,(l,r) in enumerate(zip(a,b)):
        assert l.keys()==r.keys()
        for k in l:
            if l[k]==r[k]:continue
            try:ok=np.isclose(float(l[k]),float(r[k]),atol=2e-10,rtol=1e-12,equal_nan=True)
            except ValueError:ok=False
            if not ok:raise AssertionError((actual.name,i+2,k,l[k],r[k]))
    return 'numerically_equal'

def run(root,output,audit=True):
    root=root.resolve()
    output=output.resolve()
    if output==root or output.is_relative_to(root):raise ValueError('Choose a new output directory outside the input folder.')
    count=verify(root)
    output.mkdir(exist_ok=False,parents=True)
    qc=inputs(root)
    screening=groups(root)
    import member_groups
    screening["review"]=member_groups.audit(root)
    merged=check_components.check(root)
    check_rosters.verify(root)
    repeats=check_orders.check(root)
    sample=replay(root)
    fit_check=check_catalog.training(root)
    print('Verified files',count,'training subsets',len(sample),'evaluation groups',qc['validation_chains'],flush=True)
    scores=output/'scores'
    names=materialize(root/'readouts.xz',scores)
    assert set(names)==validate_scores(root,scores)
    score_check=check_catalog.readouts(root,scores)
    draw=output/'cluster_draws.npy'
    make_draws(draw)
    if (root/'cluster_draws.npy').is_file():
        assert np.array_equal(np.load(root/'cluster_draws.npy',allow_pickle=False),np.load(draw,allow_pickle=False))
    dest=output/'results'
    dest.mkdir()
    def emit(n,records):
        with (dest/(n+'.csv')).open('xb') as f:f.write(formatted(records))
    print('Recalculating historical summaries',flush=True)
    discovery(root/'discovery',emit)
    print('Recalculating paired estimates and uncertainty',flush=True)
    reproduce(root/'validation',root/'weights.csv',scores,draw,emit)
    detailed(root,scores,draw,emit)
    print('Reconstructing source tables',flush=True)
    build(root,dest,scores,output/'source')
    compared={}
    for category,expected in [('results',16),('source',16)]:
        paths={p.name for p in (output/category).glob('*.csv')}
        assert paths==set(p.name for p in (root/category).glob('*.csv')) and len(paths)==expected
        for p in sorted(paths):
            compared[category+'/'+p]=compare(output/category/p,root/category/p)
    summary=dict(files=count,inputs=qc,screen=screening,components=merged,orders=repeats,scores=len(names),training=fit_check,arrays=score_check,table_checks=compared)
    if audit:
        from audit_estimates import audit as second
        print('Independent checks by direct index expansion',flush=True)
        summary['independent']=second(root,scores,dest,draw)
    (output/'checks.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print('All tables checked',len(compared),flush=True)
    print(table(dest/'decision.csv')[0])
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--skip-independent',action='store_true',help='Skip only the additional numerical audit.')
    a=p.parse_args()
    run(a.root,a.output,not a.skip_independent)