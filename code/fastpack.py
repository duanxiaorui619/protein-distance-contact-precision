"""Compact representation for upper triangles, checked against the reference packer."""
import torch
import numpy as np
def cache(c):
    if not hasattr(c,'_cached_pairs'):
        assert c.n<=256
        c._cached_pairs=np.stack((c.i,c.j,np.minimum(c.j-c.i,32),c.y,c.band),axis=0).astype(np.uint8)
        c._cached_weights=np.divide(1.,np.count_nonzero(c.counts)*c.counts,dtype=np.float64,where=c.counts>0,out=np.zeros(3))
        c._cached_aux=np.float32(1./len(c.i))
def compact(c,mode,device):
    assert mode in ('fullAA','constant')
    assert len(c)<=4
    k=len(c);n=max(s.n for s in c)
    tok=np.zeros((k,n),np.int64)
    packed=np.empty((6,sum(len(a.y) for a in c)),np.uint8)
    w=np.empty((k,3),np.float64)
    a=np.empty(k,np.float32)
    j=0
    for b,t in enumerate(c):
        cache(t)
        last=j+len(t.y)
        tok[b,:t.n]=t.tokens if mode=='fullAA' else 1
        packed[:5,j:last]=t._cached_pairs
        packed[5,j:last]=b
        w[b]=t._cached_weights
        a[b]=t._cached_aux
        j=last
    def send(x):return torch.from_numpy(x).to(device,non_blocking=True)
    raw=send(packed).long()
    idx=raw[5]
    ij=raw[:3]
    ij[:2].add_((idx*n).unsqueeze(0))
    return send(tok),ij,raw[3],send(w.ravel()).index_select(0,idx*3+raw[4]),send(a).index_select(0,idx)
def compact256(c,mode,device):
    tok,ij,y,w,a=compact(c,mode,device)
    L=tok.size(1)
    ij[:2].add_((ij[:2]//L)*(256-L))
    return torch.nn.functional.pad(tok,(0,256-L)),ij,y,w,a