"""Single-chain CPU check of the primary predictions using the dense model and NumPy."""
from pathlib import Path
import csv, hashlib, json, math
import numpy as np
import torch
from model import FlexModel

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(x):return hashlib.sha256(x).hexdigest()

def prepare():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

def load(weight,ref):
    assert sha(weight.read_bytes())==ref
    net=FlexModel(pairtrack=True,aux_contact=True)
    with np.load(weight,allow_pickle=False) as state:
        net.load_state_dict({k:torch.as_tensor(state[k]) for k in state},strict=True)
    assert sum(p.numel() for p in net.parameters())==203597
    return net.eval().requires_grad_(False)

def truth(home,subset=None):
    u=read(home/'chains.csv')
    coords=np.load(home/'ca.npy',allow_pickle=False)
    edges=np.r_[np.arange(2.,20.5,.5),np.arange(21,41),np.arange(42,81,2),np.arange(84,129,4)]
    assert edges[12]==8 and len(edges)==89
    for r in u[:subset]:
        sid=r['sample_id']
        n=len(r['sequence'])
        seq=r['sequence']
        offset=int(r['offset'])
        xyz=coords[offset:offset+n].astype('<f8')
        ok=np.isfinite(xyz[:,0])
        assert sha(xyz[ok].tobytes())==r['ca_sha256'] and sha(seq.encode())==r['sequence_sha256']
        # Enumerate only resolved positions, retaining the polymer indices.
        obs=np.flatnonzero(ok)
        ix,jx=np.nonzero((obs[None,:]-obs[:,None])>=24)
        a,b=obs[ix],obs[jx]
        d=xyz[a]-xyz[b]
        length=np.sqrt(d[:,0]**2+d[:,1]**2+d[:,2]**2)
        bins=np.digitize(length,edges,right=False)
        iscontact=length<8
        assert np.array_equal(iscontact,bins<=12)
        assert len(bins)>=n//5
        yield sid,seq,a,b,bins,iscontact

def shortlist(p,y,k):
    edge=np.partition(p,len(p)-k)[-k]
    better=(p>edge)
    same=(p==edge)
    frac=(k-np.count_nonzero(better))/np.count_nonzero(same)
    hit=np.count_nonzero(better&y)+frac*np.count_nonzero(same&y)
    return float(hit),better|same,float(edge)

@torch.inference_mode()
def score(net,mode,item):
    sid,seq,i,j,classes,positive=item
    n=len(seq)
    tokens=[1+'ARNDCQEGHILKMFPSTWYV'.index(s) for s in seq] if mode=='fullAA' else [1]*n
    result=net(tokens=torch.tensor([tokens]),sequence_lengths=torch.tensor([n]),
               chain_boundaries=torch.tensor([[0,0,n]]),attention_mask=torch.ones((1,n),dtype=torch.bool))
    assert result['eligible_pair_mask'][0,i,j].all()
    logits=result['logits'][0,i,j].numpy().astype('f8')
    idx=np.arange(len(i))
    assert logits.shape==(len(i),90)
    def lse(z):
        m=z.max(1)
        return m+np.log(np.exp(z-m[:,None]).sum(1))
    c=lse(logits[:,:13])
    o=lse(logits[:,13:])
    total=np.logaddexp(c,o)
    g=np.where(positive,c,o)
    z=logits[idx,classes]
    distance=total-z
    binary=total-g
    cond=g-z
    assert np.max(abs(distance-binary-cond))<1.e-10
    p=np.exp(c-total)
    hits,chosen,cut=shortlist(p,positive,n//5)
    s=dict(n=len(i),positives=int(positive.sum()),k5=n//5,hit5=hits,precision5=hits/(n//5),cut5=cut,
           long=distance.mean(),binary=binary.mean(),within=cond.mean(),brier=np.square(p-positive).mean(),
           contact_distance_part=distance[positive].sum()/len(i),other_distance_part=distance[~positive].sum()/len(i))
    return s,chosen,distance

def run(home,files,subset=None):
    prepare()
    used=sorted(files)
    assert used and all(m in ('constant','fullAA') for s,m in used)
    nets={k:load(*files[k]) for k in used}
    out=[]
    for v,item in enumerate(truth(home,subset)):
        if v%25==0:print('chain',v+1,flush=True)
        for seed in sorted(set(k[0] for k in used)):
            (s,u,x),(r,w,y)=[score(nets[seed,m],m,item) for m in ('fullAA','constant')]
            assert s['n']==r['n'] and s['k5']==r['k5']
            union=u|w
            a=r['long']-s['long']
            b=(s['hit5']-r['hit5'])*100/s['k5']
            out.append(dict(sample_id=item[0],seed=seed,A=a,B=b,union_count=int(union.sum()),
                            union_distance_part=(y-x)[union].sum()/len(x),rest_distance_part=(y-x)[~union].sum()/len(x),
                            **{'fullAA_'+k:z for k,z in s.items()},**{'constant_'+k:z for k,z in r.items()}))
    return out

def match(records,folder):
    ref={}
    for seed in {r['seed'] for r in records}:
        with np.load(folder/('archive_pairtrack_%d.npz'%seed),allow_pickle=False) as data:
            for pos,sid in enumerate(data['sample_id']):
                row={}
                for mode in ('constant','fullAA'):
                    idx,=np.flatnonzero((data['mode']==mode)&(data['epoch']==40))
                    row.update({mode+'_'+k:x for k,x in zip(data['fields'],data['x'][idx,pos])})
                j=data['visits'].tolist().index('40')
                row.update(dict(zip(data['pair_fields'],data['pair'][j,pos])))
                row['A']=row['constant_long']-row['fullAA_long']
                row['B']=100*(row['fullAA_precision5']-row['constant_precision5'])
                ref[seed,sid]=row
    assert len(ref)==len(records)==len({(r['seed'],r['sample_id']) for r in records})
    metric=list(records[0])[2:]
    diff=np.array([[r[k]-ref[r['seed'],r['sample_id']][k] for k in metric] for r in records])
    assert np.isfinite(diff).all()
    summary={k:dict(max_absolute=abs(x).max(),mean_difference=x.mean(),larger_than_1e_6=int((abs(x)>1e-6).sum()))
             for k,x in zip(metric,diff.T)}
    for mode in ('constant','fullAA'):
        assert all(summary[mode+'_'+k]['max_absolute']==0 for k in ('n','k5','positives'))
        assert max(summary[mode+'_'+k]['max_absolute'] for k in ('long','within','binary'))<1.e-4
    mismatches=[(r['sample_id'],r['seed']) for r,d in zip(records,diff) if any(abs(d[metric.index(k)])>1.e-9 for k in ('constant_hit5','fullAA_hit5','union_count'))]
    return dict(n=len(records),metrics=summary,changed_shortlist_counts=mismatches,
                A=np.mean([r['A'] for r in records]),B=np.mean([r['B'] for r in records]))

def check(root,scores,dest):
    rows=read(root/'weights.csv')
    files={(int(r['seed']),r['mode']):(root/r['file'],r['sha256']) for r in rows if
           r['origin']=='archive' and r['architecture']=='pairtrack' and int(r['epoch'])==40}
    assert len(files)==10
    dest.mkdir(parents=True,exist_ok=False)
    out=run(root/'validation',files)
    assert len(out)==1495
    with (dest/'dense.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(out[0]))
        w.writeheader();w.writerows(out)
    summary=match(out,scores)
    (dest/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(summary['A'],summary['B'],len(summary['changed_shortlist_counts']),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Independent dense CPU evaluation. Small hardware-dependent differences are possible.')
    for name in ('root','scores','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    check(a.root,a.scores,a.output)