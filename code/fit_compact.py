"""Deterministic training with four chains per update and verified save points."""
import os, json, io, uuid, time, random, hashlib
from pathlib import Path
import numpy as np
import torch
from fastpack import compact
from matrix_conv import install
from engine import (deterministic, make_net, count, optim, pack, objective,
                    predict, evaluate, plan, EPOCHS)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()

def write_file(file, data):
    file = Path(file)
    tmp = file.with_name(file.name + '.' + uuid.uuid4().hex[:12] + '.partial')
    with tmp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    assert tmp.stat().st_size == len(data) and digest(tmp.read_bytes()) == digest(data)
    if file.exists():
        raise FileExistsError(file)
    tmp.rename(file)

def commit(folder, stem, data, key, **fields):
    """The receipt is published last. Orphans are ignored."""
    folder.mkdir(parents=True, exist_ok=True)
    version = uuid.uuid4().hex[:12]
    file = folder / (stem + '_' + version + '.bin')
    write_file(file, data)
    receipt = dict(file=file.name, size=len(data), sha256=digest(data), key=key, **fields)
    write_file(file.with_suffix('.json'), canonical(receipt))
    return receipt

def validated(folder, rec, key):
    p = folder / rec["file"]
    if p.resolve().parent != folder.resolve() or rec["key"] != key:
        raise ValueError("Artifact identity")
    if rec["size"] != p.stat().st_size:
        raise ValueError("Artifact size")
    data = p.read_bytes()
    if digest(data) != rec["sha256"]:
        raise ValueError("Artifact digest")
    return data

def archive(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    data = buf.getvalue()
    checked = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    assert checked["step"] == state["step"] and checked["key"] == state["key"]
    return data

def search(folder, key, invalid=None):
    """Return the most recent readable optimizer boundary for this run."""
    for p in sorted(folder.glob('state_*.json'), reverse=True):
        try:
            rec = json.loads(p.read_bytes())
            b = validated(folder, rec, key)
            s = torch.load(io.BytesIO(b), map_location='cpu', weights_only=True)
            if s['key'] != key or rec['step'] != s['step'] or s['next_index'] % 4:
                raise ValueError("Inconsistent boundary")
            return s, rec
        except Exception as err:
            if invalid is not None:
                invalid.append((p.name, repr(err)))
    return None, None

def save_rng(loader):
    np_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader=loader.get_state())

def set_rng(state, loader):
    random.setstate(state['python'])
    s = state['numpy']
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), *s[2:]))
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    loader.set_state(state['loader'])

def weights(net):
    output = io.BytesIO()
    np.savez_compressed(output, **{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    return output.getvalue()

def trajectory(groups, config, folder, device, on_save, before_step, test=False):
    """A receipt is committed only after step, clear, and any endpoint evaluation."""
    folder.mkdir(parents=True, exist_ok=True)
    seed, mode, arch = config['seed'], config['mode'], config['architecture']
    n, epochs = config['train_n'], config['epochs']
    assert len(groups["train"]) == n and n % 4 == 0
    key = digest(canonical(config))
    deterministic(config.get("init_seed",seed))
    loader = torch.Generator().manual_seed(config.get("loader_seed",seed))
    net = install(make_net(arch, device))
    opt = torch.optim.AdamW(net.parameters(), **optim)
    errors = []
    state, prev = search(folder, key, errors)
    if state:
        net.load_state_dict(state['model'], strict=True)
        opt.load_state_dict(state['optimizer'])
        set_rng(state['rng'], loader)
        assert state['order'] == plan(n, seed, state['epoch'])
        assert state['step']*4 == (state['epoch']-1)*n + state['next_index']
    else:
        state = dict(key=key, config=config, epoch=1, order=plan(n, seed, 1), next_index=0,
                     step=0, loss_sum=0., loss_count=0, curve=[], schedule=None, scaler=None,
                     params=count(net), trace=[], evaluated=[], sampler="epoch_shuffle", prefetch=0)
    if errors:
        print("SKIPPED_INVALID", errors, flush=True)
    if prev:
        print("LOADED", prev['file'], prev['step'], flush=True)
    last = time.monotonic()
    saved_step = state['step']
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    while state['epoch'] <= epochs:
        epoch = state['epoch']
        order = state['order']
        start = state['next_index']
        pause = before_step(state)
        if pause:
            if state['step'] > saved_step:
                state.update(rng=save_rng(loader), model=net.state_dict(), optimizer=opt.state_dict())
                rec = commit(folder, 'state_%07d'%state['step'], archive(state), key, step=state['step'], official=False)
                on_save(state, rec, 'pause')
            return {'paused':pause,'step':state['step']}
        idx = order[start:start+4]
        sample = [groups['train'][i] for i in idx]
        assert len(sample) == 4
        net.train()
        opt.zero_grad(set_to_none=True)
        b = compact(sample, mode, device)
        loss = objective(net, b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        val = loss.item()
        if not np.isfinite(val):
            raise ValueError("Non-finite training loss")
        state['step'] += 1
        state['next_index'] += 4
        state['loss_sum'] += val*4
        state['loss_count'] += 4
        if test:
            state['trace'].append([state['step'], [a.sid for a in sample], opt.param_groups[0]['lr'], val])
        end = state['next_index'] == n
        fixed = state["step"] in config.get("extra_steps", [])
        official = (end and epoch in EPOCHS) or fixed
        if end:
            assert state['loss_count'] == n
            row = dict(epoch=epoch, updates=state['step'], training_loss=state['loss_sum']/n)
            if official or test:
                dev = evaluate(net, groups['dev'], mode, device)
                row.update(dev_macro_NLL=float(np.mean(dev)), dev_losses=dev)
            state['curve'].append(row)
            state.update(epoch=epoch+1, next_index=0, loss_sum=0., loss_count=0,
                         order=plan(n, seed, epoch+1))
        if official or end or state['step']-saved_step >= (1 if test else 100) or time.monotonic()-last >= 590:
            state.update(model=net.state_dict(), optimizer=opt.state_dict(), rng=save_rng(loader))
            if official:
                file = folder / (('epoch_%02d.npz'%epoch) if end else ('step_%07d.npz'%state['step']))
                result = weights(net)
                if file.exists():
                    if digest(file.read_bytes()) != digest(result):
                        raise RuntimeError("Official weights conflict")
                else:
                    write_file(file, result)
                    file.chmod(0o444)
                state['evaluated'].append(dict(epoch=epoch if end else None, step=state['step'], exposure=state['step']*4, file=file.name, sha256=digest(result)))
            rec = commit(folder, 'state_%07d'%state['step'], archive(state), key, step=state['step'],
                         official=official, completed_epoch=epoch if end else None,
                         memory_peak=int(torch.cuda.max_memory_allocated()) if device.startswith('cuda') else 0)
            if official:
                for suffix in ['.bin','.json']:
                    (folder / rec['file']).with_suffix(suffix).chmod(0o444)
            on_save(state, rec, 'checkpoint')
            saved_step = state['step']
            last = time.monotonic()
    if test:
        net.eval()
        with torch.no_grad():
            pred = predict(net, pack(groups['dev'][:1], mode, device))[0].detach().cpu().numpy()
        buf = io.BytesIO()
        np.savez_compressed(buf, predictions=pred)
        write_file(folder / 'predictions.npz', buf.getvalue())
    return dict(step=state['step'], curve=state['curve'], evaluated=state['evaluated'], params=state['params'],
                trace=state['trace'], key=key)