"""Re-score fixed weight files. No checkpoint is chosen on evaluation chains."""
import csv, hashlib, io
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import engine as e
from readout import MODES, ARCHES, ORIGINS, WINDOWS, measures, paired, contact_map, flatten

def load_table(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def network(path, row, device):
    assert digest(path)==row["sha256"]
    net = e.make_net(row["architecture"],device)
    with np.load(path,allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files},strict=True)
    assert all(v.isfinite().all().item() for v in net.parameters())
    return net.requires_grad_(False).eval()

def trial_set(metadata):
    groups = {}
    for r in metadata:
        key = (r["origin"],r["architecture"],int(r["seed"]))
        ident = (r["mode"],int(r["epoch"]))
        g = groups.setdefault(key,{})
        assert ident not in g
        g[ident] = r
    return groups

def comparison_jobs(trial, group, primary=False):
    fixed = ("40",) if primary else (("20","40") if trial[0]=="archive" else WINDOWS)
    visits = list(fixed)
    by_visit = [(v,tuple((m,int(v)) for m in MODES)) for v in visits]
    if not primary:
        chosen = []
        for m in MODES:
            winner, = [k for k,r in group.items() if k[0]==m and int(r["selected"])==1]
            chosen.append(winner)
        by_visit.append(("selected",tuple(chosen)))
    assert {k for _,pair in by_visit for k in pair}==set(group)
    return by_visit

@torch.inference_mode()
def forward(net, batch, chains):
    z, _ = e.predict(net,batch)
    t = z.double()
    y = batch[2].unsqueeze(1)
    lp = F.log_softmax(t,dim=1)
    truth_ce = -lp.gather(1,y).flatten()
    contact = lp[:,:13].exp().sum(1)
    group = torch.where(y[:,0]<13,torch.logsumexp(t[:,:13],dim=1),torch.logsumexp(t[:,13:],dim=1))
    binary = torch.logsumexp(t,dim=1)-group
    within = group-t.gather(1,y).flatten()
    res = torch.stack((truth_ce,binary,within,contact),dim=1).cpu().numpy()
    return [measures(c,part) for c,part in zip(chains,np.split(res,np.cumsum([len(c.i) for c in chains])[:-1]))]

def evaluate(trial, networks, jobs, chains, device, tick=lambda:None):
    ident = sorted(networks)
    summarize = {k:[] for k in ident}
    reliability = {k:[] for k in ident}
    matched = {v:[] for v,_ in jobs}
    examples = []
    for j in range(0,len(chains),4):
        block = chains[j:j+4]
        values = {}
        for m in MODES:
            batch = e.pack(block,m,device)
            for k in ident:
                if k[0]!=m:continue
                tick()
                all_scores = forward(networks[k],batch,block)
                assert len(all_scores)==len(block)
                for summary,bins,_ in all_scores:
                    summarize[k].append(summary)
                    reliability[k].append(bins)
                values[k] = all_scores
        for v,(f,g) in jobs:
            for c,(_,_,left),(_,_,right) in zip(block,values[f],values[g]):
                matched[v].append(paired(left,right))
                if trial==("archive","pairtrack",20261023) and v=="40":
                    examples.append(contact_map(c,left,right))
    features, scores = flatten(list(summarize.values()))
    columns, matched_scores = flatten(list(matched.values()))
    out = dict(sample_id=np.array([c.sid for c in chains]), fields=features, x=scores,
               mode=np.array([k[0] for k in ident]),epoch=np.array([k[1] for k in ident]),
               bins=np.array(list(reliability.values()),dtype="<f8"),
               visits=np.array(list(matched)), pair_fields=columns, pair=matched_scores)
    if examples:
        assert len(examples)==len(chains)
        out.update(example=np.vstack(examples),sizes=np.array([len(q) for q in examples]))
    return out

def validate(data, trial, group, jobs, chains):
    keys=sorted(group)
    n=len(chains)
    assert data["sample_id"].tolist()==[c.sid for c in chains]
    assert list(zip(data["mode"].tolist(),data["epoch"].tolist()))==keys
    assert data["visits"].tolist()==[v for v,_ in jobs]
    x=data["x"]
    assert x.shape==(len(keys),n,len(data["fields"]))
    assert data["bins"].shape==(len(keys),n,10,3)
    assert data["pair"].shape==(len(jobs),n,len(data["pair_fields"]))
    assert not np.isinf(x).any() and not np.isinf(data["pair"]).any()
    fields=dict(zip(data["fields"],x.transpose(2,0,1)))
    pairs=dict(zip(data["pair_fields"],data["pair"].transpose(2,0,1)))
    assert np.all(fields["error"]<=1.e-9)
    assert np.isfinite(fields["macro"]).all()
    assert np.all(fields["n"]==[c.counts[2] for c in chains])
    assert np.all(fields["positives"]==[np.sum((c.band==2)&(c.y<13)) for c in chains])
    assert np.all(fields["n"]==data["bins"][:,:,:,0].sum(2))
    assert np.all(fields["positives"]==data["bins"][:,:,:,2].sum(2))
    for col in ("long","precision5","binary","within"):
        assert np.array_equal(np.isfinite(fields[col]),fields["n"]>0)
    for j,(_,pair) in enumerate(jobs):
        f,g=[keys.index(k) for k in pair]
        assert np.array_equal(fields["n"][f],pairs["union_count"][j]+pairs["rest_count"][j])
        assert np.allclose(fields["long"][g]-fields["long"][f],pairs["union_distance_part"][j]+pairs["rest_distance_part"][j],rtol=0,atol=1.e-9,equal_nan=True)
    if trial==("archive","pairtrack",20261023):
        assert data["example"].shape==(sum(data["sizes"]),7) and len(data["sizes"])==n
        for part,sz in zip(np.split(data["example"],data["sizes"].cumsum()[:-1]),data["sizes"]):
            assert len(part)==sz and (part[:,1]-part[:,0]>=24).all()
    else:assert "example" not in data

def to_bytes(data):
    buf=io.BytesIO()
    np.savez_compressed(buf,**data)
    return buf.getvalue()

def from_file(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def combined(parts):
    assert parts
    table={}
    for name in parts[0]:
        arr=[w[name] for w in parts]
        if name in ("x","pair","bins"):table[name]=np.concatenate(arr,axis=1)
        elif name in ("sample_id","example","sizes"):table[name]=np.concatenate(arr,axis=0)
        else:
            assert all(np.array_equal(v,arr[0]) for v in arr)
            table[name]=arr[0]
    return table

def slug(trial):
    return "_".join(map(str,trial))

def all_scores(folder,root,output,primary=False,device="cpu"):
    e.deterministic(3)
    chains=e.load_data(Path(folder),subsets=("Validation",))["Validation"]
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    meta=load_table(Path(root)/"weights.csv")
    if primary:
        meta=[r for r in meta if r["architecture"]=="pairtrack" and r["origin"]=="archive" and int(r["epoch"])==40]
    assert len(meta)==(10 if primary else 560)
    for trial,group in trial_set(meta).items():
        models={k:network(Path(root)/r["file"],r,device) for k,r in group.items()}
        jobs=comparison_jobs(trial,group,primary)
        result=evaluate(trial,models,jobs,chains,device)
        validate(result,trial,group,jobs,chains)
        (output/(slug(trial)+".npz")).write_bytes(to_bytes(result))
        print(slug(trial),len(group),len(chains),flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Read a frozen evaluation table and weight catalog.")
    p.add_argument("data",type=Path)
    p.add_argument("catalog",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--primary",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    all_scores(a.data,a.catalog,a.output,a.primary,a.device)