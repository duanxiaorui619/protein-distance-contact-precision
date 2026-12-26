"""Load every included state and optionally reproduce development losses."""
import csv, math, json
import numpy as np
from pathlib import Path
import engine
from panel import network,load_table
from matrix_conv import install

def check(root,output,device='cpu',development=False,boundary=lambda:None):
    engine.deterministic(381)
    items=load_table(root/'weights.csv')
    assert len(items)==560
    expanded=(root/'discovery/extra_states.csv').exists()
    if expanded:items.extend(load_table(root/'discovery/extra_states.csv'))
    else:items=[r for r in items if r['architecture']=='pairtrack' and r['origin']=='archive' and r['epoch']=='40']
    assert len(items)==(720 if expanded else 10)
    assert len({x['sha256'] for x in items})==len(items)
    results=[]
    dev=engine.load_data(root/'development',subsets=('dev',))['dev'] if development else None
    if development:assert len(dev)==66
    error=[]
    output.mkdir(parents=True,exist_ok=False)
    for j,row in enumerate(items,1):
        boundary()
        path=root/row['file']
        assert path.resolve().is_relative_to(root.resolve()) and path.is_file()
        net=network(path,row,device)
        n=engine.count(net)
        assert n=={'cnn':96298,'pairtrack':203597,'base':88362}[row['architecture']]
        entry={k:row[k] for k in ('origin','architecture','seed','mode','epoch','file','sha256')}
        entry.update(parameters=n)
        if development:
            if row['origin']!='archive':net=install(net)
            prediction=engine.evaluate(net,dev,row['mode'],device)
            score=float(np.mean(prediction))
            delta=abs(score-float(row['dev_macro_NLL']))
            assert math.isfinite(delta)
            error.append(delta)
            entry.update(original=float(row['dev_macro_NLL']),computed=score,error=delta)
        results.append(entry)
        if j%30==0 or j==len(items):print(j,'of',len(items),flush=True)
    with (output/'load.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(results[0]));w.writeheader();w.writerows(results)
    summary=dict(states=len(items),device=device,development_losses=len(error),max_deviation=max(error) if error else None)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(summary,flush=True)
    return summary
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--development',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    check(a.root,a.output,a.device,a.development)