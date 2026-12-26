"""Lossless, byte-shuffled storage for the per-chain readouts."""
from pathlib import Path
import numpy as np
import io, re, json, hashlib, lzma

TYPES = ("sample_id","fields","x","mode","epoch","bins","visits","pair_fields","pair","example","sizes")
ORDER = {"x":(2,0,1),"pair":(2,0,1),"bins":(3,2,0,1),"example":(1,0)}
MAGIC = b"per-chain tables 1\n"
PATTERN = r"(archive|n1024|n4096)_(base|cnn|pairtrack)_[0-9]+[.]npz"
def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def pack_array(a,name):
    if a.dtype.kind not in "Ufi":raise ValueError("unexpected dtype")
    original = np.ascontiguousarray(a)
    ordered = np.ascontiguousarray(a.transpose(ORDER[name])) if name in ORDER else original
    raw = ordered.view(np.uint8).reshape(-1,a.itemsize).T.copy().tobytes()
    return dict(field=name,shape=list(a.shape),dtype=a.dtype.str,bytes=len(raw),sha256=sha(original.tobytes())),raw

def write(paths,output,preset=6):
    manifest=[]
    assert not output.exists()
    with lzma.open(output,"xb",preset=preset) as f:
        f.write(MAGIC)
        for p in sorted(paths):
            assert re.fullmatch(PATTERN,p.name)
            with np.load(p,allow_pickle=False) as d:
                assert set(d.files)==set(TYPES) or set(d.files)==set(TYPES[:9])
                arrays=dict.fromkeys(d.files)
                for name in d.files:
                    meta,raw=pack_array(d[name],name)
                    arrays[name]=raw
                    manifest.append(dict(file=p.name,**meta))
                frame=dict(file=p.name,arrays=manifest[-len(d.files):])
                f.write(json.dumps(frame,sort_keys=True,separators=(",",":")).encode()+b"\n")
                for v in arrays.values():f.write(v)
        f.write(b"end\n")
    return manifest

def read(path):
    seen=set()
    with lzma.open(path,"rb") as f:
        if f.readline(100)!=MAGIC:raise ValueError("wrong format")
        while True:
            line=f.readline(30000)
            if line==b"end\n":
                if f.read(1):raise ValueError("trailing data")
                break
            info=json.loads(line)
            file=info["file"]
            if not re.fullmatch(PATTERN,file) or file in seen or len(seen)>=45:raise ValueError("unsafe score table name")
            seen.add(file)
            values={}
            for m in info["arrays"]:
                k=m["field"]
                if k not in TYPES or k in values or m["file"]!=file:raise ValueError("unknown array")
                dtype=np.dtype(m["dtype"])
                if dtype.kind not in "Ufi" or not 1<=dtype.itemsize<=1024:raise ValueError("invalid dtype")
                dims=list(m["shape"])
                if not 1<=len(dims)<=4 or any(not isinstance(x,int) or not 0<=x<=100000 for x in dims):raise ValueError("invalid shape")
                n=m["bytes"]
                if not 0<=n<=50000000 or n!=int(np.prod(dims,dtype=object))*dtype.itemsize:raise ValueError("invalid size")
                data=f.read(n)
                assert len(data)==n
                v=np.frombuffer(data,dtype=np.uint8).reshape(dtype.itemsize,-1).T.copy().view(dtype)
                if k in ORDER:
                    v=v.reshape([dims[j] for j in ORDER[k]]).transpose(np.argsort(ORDER[k]))
                else:v=v.reshape(dims)
                array=np.ascontiguousarray(v)
                if sha(array.tobytes())!=m["sha256"]:raise ValueError("checksum mismatch")
                values[k]=array
            if tuple(values) not in (TYPES,TYPES[:9]):raise ValueError("field order")
            yield file,values

def materialize(source,destination):
    destination.mkdir(parents=True,exist_ok=False)
    inventory=[]
    for file,values in read(source):
        buf=io.BytesIO()
        np.savez_compressed(buf,**values)
        (destination/file).write_bytes(buf.getvalue())
        inventory.append(file)
    return inventory

def make_draws(file):
    rng=np.random.Generator(np.random.PCG64(252298404081532134914361933638770061183))
    sample=rng.integers(0,299,size=(20000,299),dtype=np.int32).astype("<i4",copy=False)
    if sha(sample.tobytes())!="dcbbec237c7cf188749d6a0215a3a010444cd1ff7e673d80f71920466b0fa82f":
        raise RuntimeError("Use the specified NumPy release or the supplied index file.")
    with file.open("xb") as f:np.save(f,sample,allow_pickle=False)
    return sample