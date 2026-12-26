"""Checks on the supplied structure, selection and annotation records. Requires NumPy."""
import argparse, hashlib, csv, itertools
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
if not __debug__:raise RuntimeError('Run without -O.')

def ht(x):
    return hashlib.sha256(x).hexdigest()
def data(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def audit(root):
    sf=root/"screen"
    val=root/"validation"
    sizes={"validation":299,"training":4264,"development":66}
    observables={}
    vr={v["sample_id"]:v for v in data(val/"metadata.csv")}
    tm={v["sample_id"]:v for v in data(root/"training/metadata.csv")}
    positions=defaultdict(list)
    for r in data(val/"positions.csv"):positions[r["sample_id"]].append(r)
    assert len(positions)==len(vr)==299 and len(tm)==4264
    qc={}
    answer=Counter()
    for branch,count in sizes.items():
        tab=list(data(root/branch/"chains.csv"))
        observables[branch]=tab
        assert count==len(tab)==len({x["pdb"] for x in tab})==len({x["sequence"] for x in tab})
        if branch!="development":
            maps={q["sample_id"]:q for q in data(sf/(branch+"_mapping.csv"))}
            assert count==len(maps)
        xyz=np.load(root/branch/"ca.npy",allow_pickle=False,mmap_mode="r")
        offset=0
        for r in tab:
            sid=r["sample_id"]
            s=r["sequence"]
            n=len(s)
            assert n==int(r["length"]) and set(s)<=set("ARNDCQEGHILKMFPSTWYV")
            assert ht(s.encode())==r["sequence_sha256"]
            assert int(r["offset"])==offset
            x=xyz[offset:offset+n].astype("<f8")
            offset+=n
            good=np.isfinite(x).all(1)
            assert np.isnan(x[~good]).all()
            assert int(r["resolved"])==good.sum() and ht(x[good].tobytes())==r["ca_sha256"]
            answer[branch+"_chains"]+=1
            if branch=="development":continue
            m=maps[sid]
            assert m["seq_hash"]==r["sequence_sha256"] and m["coordinates"]==r["ca_sha256"]
            assert 40<=n<=256 and good.sum()>=40 and 10*good.sum()>=9*n
            if branch=="training":
                assert m["file_sha256"]==tm[sid]["source_sha"]
                continue
            info=vr[sid]
            assert m["file_sha256"]==info["file_hash"]
            pos=positions[sid]
            assert [int(k["i"]) for k in pos]==list(range(1,n+1))
            assert s=="".join(k["aa"] for k in pos)
            assert np.array_equal(good,[bool(k["atom"]) for k in pos])
            i,j=np.triu_indices(n,k=4)
            keep=good[i]&good[j]
            i,j=i[keep],j[keep]
            assert ht(np.stack((i+1,j+1),axis=-1).astype("<i4").tobytes())==m["pair_hash"]==info["pair_hash"]
            dist=np.linalg.norm(x[i]-x[j],axis=1)
            gap=j-i
            lng=gap>=24
            for name,mask in (("short",gap<12),("middle",(gap>=12)&(gap<24)),("long",lng)):
                assert int(info[name])==int(m[name])==mask.sum()
                answer[name+"_pairs"]+=int(mask.sum())
            count_lt8=int(np.sum(dist[lng]<8))
            assert int(m["positive"])==count_lt8
            assert int(m["exact_eight"])==int(np.sum(dist[lng]==8))
            qc[sid]=dict(length=n,resolved=int(good.sum()),pairs=len(gap),long_pairs=int(lng.sum()),long_contacts=count_lt8,contacts=int(np.sum(dist<8)))
            answer["long_contacts"]+=count_lt8
            answer["no_positive"]+=int(count_lt8==0)
            answer["nominal_slots"]+=n//5
            answer["available_slots"]+=min(int(lng.sum()),n//5)
            answer["no_candidate"]+=int(not lng.any())
        assert xyz.shape==(offset,3)
    if (val/"chain_features.csv").is_file():
        feat=list(data(val/"chain_features.csv"))
        assert len(feat)==299
        for t in feat:
            assert all(int(t[k])==v for k,v in qc[t["sample_id"]].items())
    prior=list(data(root/"discovery/training_sequences.csv"))
    assert len(prior)==1536 and sum(r["origin"]=="archive1024" for r in prior)==1024
    for r in prior:
        assert ht(r["sequence"].encode())==r["sequence_sha256"]
    oldtest=list(data(root/"discovery/representatives.csv"))
    assert len(oldtest)==300 and len({d["cluster"] for d in oldtest})==300
    for d in oldtest:assert ht(d["sequence"].encode())==d["seqsha"]
    blocked={r["pdb"] for r in data(sf/"excluded_entries.csv")}
    guard=set((sf/"protected_sha256.txt").read_text(encoding="ascii").splitlines())
    assert len(blocked)==148990 and len(guard)==95335
    if (sf/"protected.fa").exists():
        pairs=iter((sf/"protected.fa").read_text(encoding="ascii").splitlines())
        actual=set()
        for h in pairs:
            assert h.startswith(">")
            assert ht(next(pairs).encode())==h[1:]
            actual.add(h[1:])
        assert actual==guard
    assert all(r["pdb"] in blocked and r["sequence_sha256"] in guard for r in prior+observables["development"])
    assert all(r["pdb"] in blocked and r["seqsha"] in guard for r in oldtest)
    v=observables["validation"]
    tr=observables["training"]
    dv=observables["development"]
    for col,block in (("pdb",blocked),("sequence_sha256",guard)):
        assert {r[col] for r in v}.isdisjoint(block|{r[col] for r in tr})
        assert {r[col] for r in dv}.isdisjoint({r[col] for r in tr})
    assert [r["cluster"] for r in v]==sorted({r["cluster"] for r in v})
    choices={}
    for r in data(sf/"decisions.csv"):
        if r["final_group"] and r["auth"]:
            choices.setdefault(r["final_group"],[]).append(r)
    for r in v:
        t=vr[r["sample_id"]]
        assert any(k["pdb"]==r["pdb"] and k["seqsha"]==r["sequence_sha256"] and k["label"]==t["label"] and k["auth"]==t["auth"] for k in choices[r["cluster"]])
    cats=("uniprot","cath","pfam")
    panels=defaultdict(lambda:defaultdict(set))
    links=defaultdict(dict)
    for r in data(sf/"annotation_ids.csv"):
        group=r["split"]
        ix=(r["pdb"],r["auth"])
        assert ix not in links[group]
        links[group][ix]=r
        panels[group]["pdb"].add(r["pdb"])
        assert bool(int(r["family"]))==bool(r["pfam"] or r["cath"])
        for k in cats:
            labels=set(filter(None,r[k].split("|")))
            if group=="validation":
                assert panels[group][k].isdisjoint(labels)
            panels[group][k].update(labels)
    for name,collection,meta in (("validation",v,vr),("new_union",tr,tm),("development",dv,{}),("archive1536",prior,{}),("archive1024",prior[:1024],{})):
        assert set(links[name])=={(r["pdb"],meta[r["sample_id"]]["auth"] if meta else r["chain"]) for r in collection}
    for r in vr.values():assert r["supported"]==links["validation"][r["pdb"],r["auth"]]["family"]
    panels["history"]["pdb"]=blocked
    for r in data(sf/"protected_annotation_ids.csv"):panels["history"][r["family"]].add(r["identifier"])
    coverage=list(data(sf/"annotation_coverage.csv"))
    assert len(coverage)==len(panels)==16
    for r in coverage:
        p=r["group"]
        assert int(r["entries"])==len(panels[p]["pdb"])
        if p!="history":
            assert int(r["total"])==len(links[p])
            for k in cats+("family",):
                assert int(r[k])==sum(bool(x[k]) if k!="family" else int(x[k]) for x in links[p].values())
        for k in cats:assert int(r[k+"_types"])==len(panels[p][k])
    hits=[]
    for r in data(sf/"shared_labels.csv"):
        a,b=r["query"],r["target"]
        for k in cats+("pdb",):
            overlap=panels[a][k]&panels[b][k]
            assert int(r[k])==len(overlap)
            if a=="validation" or b.startswith("n"):assert not overlap
        hits.append((a,b))
    assert len(set(hits))==28
    for q in data(sf/"paired_screens.csv"):
        if q["focus"] in ("new_union","panel_vs_union","panel_vs_dev"):
            assert not sum(int(q[k]) for k in ("exact","fragments","local_hits"))
    assert all(not int(x["crossing"]) for x in data(root/"sampling/final_searches.csv"))
    for k in ("top_neighbors.csv","historical_nearest.csv"):
        near=list(data(val/k))
        assert all(not r["rule"] for r in near)
        assert len({r["query" if k=="top_neighbors.csv" else "sample_id"] for r in near})==299
    answer["annotation_comparisons"]=len(hits)
    answer["history_sequences"]=len(guard)
    answer["history_entries"]=len(blocked)
    answer["annotated_validation"]=sum(int(r["supported"]) for r in vr.values())
    return dict(answer)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    print(audit(parser.parse_args().root))