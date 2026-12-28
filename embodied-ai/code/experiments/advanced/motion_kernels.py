"""Warp kernels imported only by real L54 runs."""
import warp as wp

@wp.func
def free_step(x: float, v: float, a: float, h: float):
    return x + (v + h * a) * h

@wp.kernel
def advance(x: wp.array(dtype=float), v: wp.array(dtype=float), a: wp.array(dtype=float),
            h: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = wp.max(free_step(x[i], v[i], a[i], h), 0.0)

@wp.kernel
def quadratic(x: wp.array(dtype=float), loss: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(loss, 0, 0.5 * x[i] * x[i])

@wp.kernel
def by_world(offsets: wp.array(dtype=int), amounts: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    acc = float(0.0)
    for j in range(offsets[i], offsets[i+1]):
        acc += amounts[j]
    out[i] = acc

@wp.kernel
def by_pair(owner: wp.array(dtype=int), amounts: wp.array(dtype=float), out: wp.array(dtype=float)):
    j = wp.tid()
    wp.atomic_add(out, owner[j], amounts[j])

@wp.kernel
def square(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = x[i] * x[i]

