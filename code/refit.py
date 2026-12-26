"""Replay the nested samples and one of the 60 training trajectories in an empty folder."""
import csv,hashlib,json,random,sys,math
import numpy as np
from pathlib import Path
import nested

def read(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def replay(root):
    pool=read(root/"training"/"chains.csv")
    meta={r["sample_id"]:r for r in read(root/"training"/"metadata.csv")}
    sample=read(root/"sampling"/"sample.csv")
    assert len(pool)==len(meta)==4264 and len(sample)==5*4096
    orders={(int(v["replicate"]),int(v["n"]),int(v["epoch"])):v for v in read(root/"sampling"/"orders.csv")}
    result={}
    for seed in nested.REPEATS:
        design=nested.nested(pool,meta,seed)
        arranged=[r for r in sample if int(r["replicate"])==seed]
        assert len(arranged)==4096
        for rank,(r,(u,name,i,k)) in enumerate(zip(arranged,design),1):
            assert int(r["rank"])==rank and r["sample_id"]==name and int(r["frame_index"])==i
            assert r["stratum"]==k and float(r["key_value"])==u
        for n in nested.SIZES:
            ids=[q[1] for q in design[:n]]
            for epoch in range(1,41):
                perm=nested.batch_order(n,seed,epoch)
                x=orders[seed,n,epoch]
                assert digest(perm)==x["order_sha256"] and digest([ids[j] for j in perm])==x["members_sha256"]
            result[seed,n]=[q[2] for q in design[:n]]
    for r in read(root/"sampling"/"overlap.csv"):
        a=set(result[int(r["repeat1"]),int(r["n1"])])
        b=set(result[int(r["repeat2"]),int(r["n2"])])
        assert int(r["shared"])==len(a&b)
    assert len(set().union(*map(set,result.values())))==4264
    assert len(orders)==len(set(v["order_sha256"] for v in orders.values()))==400
    return result

def run(root,seed,n,architecture,mode,device,where,smoke=False):
    import engine as e,fit_compact as train
    assert mode in e.MODES and architecture in e.ARCHES
    selection=replay(root)[seed,n]
    dev=e.load_data(root/"development",subsets=("dev",))["dev"]
    pool=e.load_data(root/"training",subsets=("train",),ntrain=99999)["train"]
    chosen=[pool[j] for j in selection]
    init=nested.initialization(seed,architecture)
    loadseed=nested.loader(seed,n)
    assert len(chosen)==n and len(dev)==66
    rows=[v for v in read(root/"weights.csv") if v["origin"]=="n"+str(n) and int(v["seed"])==seed and
          v["architecture"]==architecture and v["mode"]==mode]
    assert len(rows)==8 and all(int(t["init_seed"])==init and int(t["loader_seed"])==loadseed for t in rows)
    config=dict(seed=seed,mode=mode,architecture=architecture,epochs=1 if smoke else 40,init_seed=init,loader_seed=loadseed,
                extra_steps=[] if smoke else [5120,10240],device=device,train_n=n,dev_n=66,member_hash=digest([s.sid for s in chosen]))
    where.mkdir(parents=True,exist_ok=False)
    if smoke:
        index=e.plan(n,seed,1)
        tr=[chosen[j] for j in index[:4]]
        e.deterministic(init)
        net=train.install(e.make_net(architecture,device))
        opt=e.torch.optim.AdamW(net.parameters(),**e.optim)
        batch=train.compact(tr,mode,device)
        loss=e.objective(net,batch)
        loss.backward()
        e.torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        info=dict(purpose="one training update",used=[r.sid for r in tr],loss=loss.item(),finite=math.isfinite(loss.item()),**config)
    else:
        def keep(s,receipt,kind):
            if receipt["official"]:print("checkpoint",s["step"],flush=True)
        info=train.trajectory(dict(train=chosen,dev=dev),config,where,device,keep,lambda s:"")
        candidates=info["evaluated"]
        assert len(candidates)==8
        info["selected"]=min((v["dev_macro_NLL"],v["epoch"]) for v in info["curve"] if "dev_macro_NLL" in v)[1]
        expected={int(v["epoch"]):v for v in rows}
        for s in candidates:
            e0=s["epoch"]
            s["archive_hash_match"]=expected[e0]["sha256"]==s["sha256"]
            s["dev_absolute_difference"]=abs(float(expected[e0]["dev_macro_NLL"])-info["curve"][e0-1]["dev_macro_NLL"])
    (where/"result.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")
    print(where/"result.json")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,choices=nested.REPEATS,default=nested.REPEATS[0])
    p.add_argument("--n",type=int,choices=nested.SIZES,default=1024)
    p.add_argument("--architecture",choices=["pairtrack","base","cnn"],default="pairtrack")
    p.add_argument("--mode",choices=["fullAA","constant"],default="fullAA")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.data,args.seed,args.n,args.architecture,args.mode,args.device,args.output,args.smoke)