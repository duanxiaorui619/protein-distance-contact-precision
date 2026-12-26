"""Deterministic nested sample and batch ordering for the extension."""
import hashlib, random
from collections import defaultdict
SIZES=(1024,4096)
REPEATS=(192481032,317284731,790424019,145621157,671395803)
def domain(label,*parts):
    text='|'.join(map(str,('distance-contact-round2-v1',label,*parts)))
    return int.from_bytes(hashlib.sha256(text.encode('ascii')).digest()[:16],'big')
def initialization(seed,architecture):return domain('weights',seed,architecture)%(2**32)
def loader(seed,n):return domain('loader',seed,n)%(2**32)
def stratum(row,meta):
    length=sum(int(row['length'])>=v for v in (96,144,192))
    return '/'.join(map(str,(meta['source'],length,int(float(meta['resolution'])>2),int(bool(meta['cath'] or meta['pfam'])))))
def nested(records,meta,seed):
    assert seed in REPEATS
    sets=defaultdict(list)
    for ix,row in enumerate(records):
        name=row['sample_id']
        label=stratum(row,meta[name])
        sets[label].append((name,ix))
    entries=[]
    for label,vals in sorted(sets.items()):
        vals.sort()
        random.Random(domain('sample',seed,label)).shuffle(vals)
        bias=random.Random(domain('sample_phase',seed,label)).random()
        for j,(name,ix) in enumerate(vals):
            rank=(j+bias)/len(vals)
            entries.append((rank,name,ix,label))
    return sorted(entries)
def batch_order(length,seed,epoch):
    p=list(range(length))
    random.Random(domain('shuffle',seed,length,epoch)).shuffle(p)
    return p