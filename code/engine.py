"""Distance models and training data. All positions refer to full sequences."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
import math, csv, random, hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import FlexModel, kw, optim, BASE_THRESHOLDS, AA

DILATIONS = (1, 2, 4, 8, 16, 32)
ARCHES = ("pairtrack", "base", "cnn")
SEEDS = (192481032, 317284731, 790424019, 145621157, 671395803)
MODES = ("fullAA", "constant")
EPOCHS = tuple(range(5, 41, 5))

def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)

class Convolution(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.conv = nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation)

    def forward(self, x, valid):
        z = (self.norm(x) * valid).transpose(1, 2)
        return (x + F.gelu(self.conv(z).transpose(1, 2))) * valid

class SequenceCNN(nn.Module):
    """Independent convolutional encoder with the Base pair head."""
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(21, 64, padding_idx=0)
        self.chain_start = nn.Embedding(2, 64)
        self.layers = nn.ModuleList(Convolution(d) for d in DILATIONS)
        self.norm = nn.LayerNorm(64)
        angle = torch.arange(256, dtype=torch.float32)[:, None] * torch.exp(
            torch.arange(0, 64, 2, dtype=torch.float32) * (-math.log(10000.) / 64))
        self.register_buffer("position_encoding",
            torch.stack([angle.sin(), angle.cos()], -1).flatten(1), persistent=False)
        self.sep_embedding = nn.Embedding(33, 16)
        self.pair_head = nn.Sequential(nn.Linear(209, 64), nn.GELU(), nn.Linear(64, 90))
        self.pairtrack = False

def make_net(arch, device):
    if arch == "cnn":
        net = SequenceCNN()
    elif arch == "base":
        net = FlexModel()
    elif arch == "pairtrack":
        net = FlexModel(**kw)
    else:
        raise ValueError(arch)
    return net.to(device)

def count(net):
    return sum(p.numel() for p in net.parameters())

class Chain:
    def __init__(self, sid, seq, xyz):
        self.sid, self.seq = sid, seq
        self.n = len(seq)
        if not (4 < self.n <= 256 and xyz.shape == (self.n, 3)):
            raise ValueError(sid)
        self.tokens = np.array([AA.index(aa) + 1 for aa in seq], dtype=np.int64)
        self.mask = np.isfinite(xyz).all(1)
        if not np.isnan(xyz[~self.mask]).all():
            raise ValueError("Incomplete missing triple")
        i, j = np.triu_indices(self.n, 4)
        keep = self.mask[i] & self.mask[j]
        i, j = i[keep], j[keep]
        self.i = i.astype(np.int32)
        self.j = j.astype(np.int32)
        d = np.linalg.norm(xyz[i].astype(np.float64) - xyz[j], axis=1)
        self.y = np.searchsorted(BASE_THRESHOLDS, d, side="right").astype(np.uint8)
        self.band = np.searchsorted([12, 24], j-i, side="right").astype(np.uint8)
        self.counts = np.bincount(self.band, minlength=3)
        assert len(i) and np.isfinite(d).all() and np.array_equal(d < 8, self.y < 13)

def load_data(data, subsets=("train", "dev"), ntrain=1024, ndev=66):
    data = Path(data)
    groups = {s: [] for s in subsets}
    coords = np.load(data / "ca.npy", allow_pickle=False, mmap_mode="r")
    with (data / "chains.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            if sp not in groups or len(groups[sp]) >= {"train":ntrain, "dev":ndev}.get(sp, 10**6):
                continue
            off, n = int(r["offset"]), int(r["length"])
            seq, sid = r["sequence"], r["sample_id"]
            xyz = coords[off:off+n]
            a = Chain(sid, seq, xyz)
            assert a.n == n and a.mask.sum() == int(r["resolved"])
            assert hashlib.sha256(seq.encode()).hexdigest() == r['sequence_sha256']
            assert hashlib.sha256(xyz[a.mask].astype('<f8').tobytes()).hexdigest() == r['ca_sha256']
            groups[sp].append(a)
    return groups

def pack(chains, mode, device):
    """Pack only observed upper triangles. Padded residues never enter a loss."""
    k, n = len(chains), max(c.n for c in chains)
    tok = np.zeros((k, n), np.int64)
    ij, target, weights, contact_weights = [], [], [], []
    for b, c in enumerate(chains):
        tok[b, :c.n] = c.tokens if mode == 'fullAA' else 1
        ij.append(np.stack([c.i+b*n, c.j+b*n, np.minimum(c.j-c.i,32)]))
        target.append(c.y)
        weights.append(1.0 / (np.count_nonzero(c.counts)*c.counts[c.band]))
        contact_weights.append(np.full(len(c.i), 1.0/len(c.i), np.float32))
    assert mode in MODES
    def send(arr):
        return torch.from_numpy(arr).to(device, non_blocking=True)
    return (send(tok), send(np.concatenate(ij, 1).astype(np.int64)),
            send(np.concatenate(target).astype(np.int64)),
            send(np.concatenate(weights)), send(np.concatenate(contact_weights)))

def predict(net, batch):
    """The two orientations have identical symmetric features and zero dropout."""
    tok, (i, j, sep), _, _, _ = batch
    valid = tok.ne(0)
    m = valid.unsqueeze(-1)
    start = torch.zeros_like(tok)
    start[:, 0] = 1
    x = (net.tokens(tok) + net.chain_start(start) + net.position_encoding[:tok.shape[1]]) * m
    if isinstance(net, SequenceCNN):
        for layer in net.layers:
            x = layer(x, m)
    else:
        for layer in net.layers:
            x = layer(x, src_key_padding_mask=~valid)
    h = (net.norm(x) * m).flatten(0, 1)
    u, v = h.index_select(0, i), h.index_select(0, j)
    feats = torch.cat((u+v, (u-v).abs(), u*v, net.sep_embedding(sep), torch.ones_like(u[:, :1])), -1)
    if net.pairtrack:
        feats = feats + net.relpos(sep)
        for block in net.blocks:
            feats = feats + block(feats)
        return net.head(feats), net.contact_head(feats).squeeze(-1)
    return net.pair_head(feats), None

def objective(net, batch):
    z, contact = predict(net, batch)
    tokens, _, y, weights, aux_weights = batch
    ce = F.cross_entropy(z.double(), y, reduction="none")
    loss = (ce*weights).sum()
    if contact is not None:
        bce = F.binary_cross_entropy_with_logits(contact, (y<13).float(), reduction="none")
        loss = loss + 0.1*(bce*aux_weights).sum()
    return loss/len(tokens)

@torch.no_grad()
def evaluate(net, chains, mode, device):
    net.eval()
    values = []
    for offset in range(0, len(chains), 4):
        part = chains[offset:offset+4]
        b = pack(part, mode, device)
        z, _ = predict(net, b)
        cl = F.cross_entropy(z.double(), b[2], reduction="none") * b[3]
        values.extend(t.sum() for t in cl.split([len(c.y) for c in part]))
    net.train()
    vals = torch.stack(values).cpu().numpy()
    assert np.isfinite(vals).all()
    return vals.tolist()

def stream_key(domain, *parts):
    raw = '|'.join(map(str, ('distance-contact-round2-v1', domain, *parts)))
    return int.from_bytes(hashlib.sha256(raw.encode('ascii')).digest()[:16], 'big')

def plan(n, seed, epoch):
    p = list(range(n))
    random.Random(stream_key('shuffle', seed, n, epoch)).shuffle(p)
    return p