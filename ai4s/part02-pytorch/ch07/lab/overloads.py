"""Inspect the real eager request, then trace and replay a value-returning version. CPU only."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode
from workload import inputs, trace_request, stage, Ledger

ops = (torch.ops.aten.tanh_backward.default, torch.ops.aten.tanh_backward.grad_input)

class Observe(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in ops:
            self.calls.append(dict(op=str(func), shape=[list(a.shape) for a in args[:2]],
                                   dtype=str(args[0].dtype), strides=[list(a.stride()) for a in args[:2]]))
        return func(*args, **(kwargs or {}))

def count(calls):
    data = Counter(c['op'] for c in calls)
    return {str(op): data[str(op)] for op in ops}

def main():
    torch.set_num_threads(1)
    model, points = inputs()
    with Observe() as watch:
        _, eager, _ = trace_request(model, points)
    model.zero_grad(set_to_none=True)

    # Trace a function whose gradients are explicit results. No .grad mutation in the FX contract.
    def gradients(z):
        r = stage(model, z, 'residual', 'full', Ledger(model, False), False)
        return torch.autograd.grad(r.square().mean(), tuple(model.parameters()))

    gm = make_fx(gradients)(points)
    nodes = [dict(name=n.name, op=str(n.target), args=[v.name for v in n.args[:2]])
             for n in gm.graph.nodes if n.op == 'call_function' and n.target in ops]
    errors = []
    for p in (points, points.flip(0)):
        _, ref, _ = trace_request(model, p)
        out = torch.cat([g.flatten() for g in gm(p)])
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
        errors.append((out-ref).abs().max().item())
    torch.testing.assert_close(torch.cat([g.flatten() for g in gm(points)]), eager)
    # Positive control. Deliberately supply a distinct output buffer on detached inputs.
    with Observe() as control:
        g, y = torch.tensor([2.]), torch.tensor([.5])
        out = torch.empty_like(g)
        ops[1](g, y, grad_input=out)
        assert out.item() == 1.5
    assert count(control.calls)[str(ops[1])] == 1
    report = dict(torch=torch.__version__, device='cpu', eager=count(watch.calls),
                  fx=count(nodes), control=count(control.calls), max_abs_error=errors,
                  calls=watch.calls, nodes=nodes)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2))
    print({k:v for k,v in report.items() if k not in ('calls','nodes')})

if __name__ == '__main__':
    main()
