"""Four synthetic requests with an identical feature interface, different consumers."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.profiler import record_function

SIDE, C, TARGET = 64, 64, 185
N = SIDE**2

@dataclass
class Record:
    name: str
    x: torch.Tensor
    relation: torch.Tensor

def surface():
    # A test mesh cut along the same diagonal in every cell, with both directions.
    i = torch.arange(N).reshape(SIDE, SIDE)
    src = torch.cat([i[:, :-1].flatten(), i[:-1, :].flatten(), i[:-1, :-1].flatten()])
    dst = torch.cat([i[:, 1:].flatten(), i[1:, :].flatten(), i[1:, 1:].flatten()])
    return torch.stack((torch.cat((src, dst)), torch.cat((dst, src))))

def make():
    row = torch.arange(N).view(1, -1, 1)
    col = torch.arange(C).view(1, 1, -1)
    def features(i):
        # Exact binary fractions; every request has different synthetic values.
        return ((row * 7 + col * 13 + 17*i) % 101 - 50).float() / 16
    r = row.flatten()
    xy = torch.stack((r % SIDE, r // SIDE), dim=-1).double()
    xy[TARGET, 0] += .25
    return [
        Record("window", features(0), r.reshape(SIDE, SIDE)),
        Record("mesh", features(1), surface()),
        Record("moving", features(2), xy),
        Record("pair", features(3), r[TARGET:TARGET+8]),
    ]

def windows(x, side=SIDE, w=8):
    assert x.shape == (1, side*side, C) and side % w == 0
    with record_function('window/pack'):
        p = x.view(side//w, w, side//w, w, C)
        blocks = p.permute(0, 2, 1, 3, 4).reshape(-1, w*w, C)
    with record_function('window/reduce'):
        return blocks.mean(dim=1)

def messages(x, edges, tag):
    h = x[0]
    src, dst = edges.unbind(0)
    with record_function(tag + '/gather'):
        left = h.index_select(0, src)
        right = h.index_select(0, dst)
    with record_function(tag + '/message'):
        msg = left - right
    with record_function(tag + '/reduce'):
        return torch.zeros_like(h).index_add_(0, dst, msg)

def radius(xy):
    # Host construction, not an ATen kernel. query_pairs is inclusive at the cutoff.
    from scipy.spatial import cKDTree
    with record_function('moving/neighbours'):
        a = cKDTree(xy.numpy()).query_pairs(1.1, output_type='ndarray')
        ordered = np.concatenate((a, a[:, ::-1]))
        ordered = ordered[np.lexsort((ordered[:, 0], ordered[:, 1]))]
        return torch.from_numpy(ordered.T.copy()).long()

def sensors(x, rows):
    # Only selected queries, never allocate N*N*C.
    with record_function('pair/views'):
        q = x[0].index_select(0, rows)[:, None, :]
        ref = x[0][None, :, :].expand(len(rows), -1, -1)
    with record_function('pair/difference'):
        d = q - ref
    with record_function('pair/reduce'):
        return d.square().mean(dim=-1)

def run(r):
    if r.name == 'window':
        return windows(r.x)
    if r.name == 'mesh':
        return messages(r.x, r.relation, 'mesh')
    if r.name == 'moving':
        return messages(r.x, radius(r.relation), 'moving')
    if r.name == 'pair':
        return sensors(r.x, r.relation)
    raise ValueError(r.name)

def export(records, out):
    for r in records:
        np.savez_compressed(out/(r.name+'.npz'), x=r.x.numpy(), relation=r.relation.numpy())

def load(folder):
    for name in ('window','mesh','moving','pair'):
        with np.load(folder/(name+'.npz'), allow_pickle=False) as z:
            yield Record(name, torch.from_numpy(z['x']), torch.from_numpy(z['relation']))
