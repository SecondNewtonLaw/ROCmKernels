"""Validate and benchmark the half-workspace Muon path against the fp32 reference.

The fp16 path keeps gradients, momentum, sumsq and the n x n Newton-Schulz
matrices in fp32; only the y workspace is fp16. This script compares the final
parameter with the torch reference and with the fp32 kernel path from the same
initial state, then times both.

    F:\\rocm-test\\venv\\Scripts\\python.exe tools/MuonValidate/validate_half.py
    ... validate_half.py --shapes 8192x128 --bench
"""
import argparse
import ctypes
import math

import torch

DLL = r"F:\Coding\ROCm\ROCmKernels\build\local-release\ROCmKernels.Kernels.Shared.dll"
MOMENTUM, WEIGHT_DECAY, LR = 0.95, 0.01, 1e-2
C3, C4, C5 = 3.4445, -4.7750, 2.0315
SPLITS = 8

P, I, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_ubyte
lib = ctypes.CDLL(DLL)


def bind(name, argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = I
    return fn


prepare = bind("muon_fp32_prepare", [P, P, P, P, P, I, I, I, ctypes.c_float, P])
gram_split = bind("muon_fp32_gram_split", [P, P, P, P, P, I, I, I, ctypes.c_float, ctypes.c_float, ctypes.c_float, I, I, P])
multiply = bind("muon_fp32_multiply", [P, P, P, P, I, I, I, I, P])
make_b = bind("muon_fp32_make_b", [P, P, P, I, I, ctypes.c_float, ctypes.c_float, ctypes.c_float, P])
apply_fp32 = bind("muon_fp32_apply", [P, P, P, P, P, I, I, I, I, I, ctypes.c_float, ctypes.c_float, P])

prepare_half = bind("muon_fp16_prepare", [P, P, P, P, P, I, I, I, ctypes.c_float, P])
gram_half = bind("muon_fp16_gram_split", [P, P, P, P, P, I, I, I, ctypes.c_float, ctypes.c_float, ctypes.c_float, I, I, P])
multiply_half = bind("muon_fp16_multiply", [P, P, P, P, I, I, I, I, P])
apply_half = bind("muon_fp16_apply", [P, P, P, P, P, I, I, I, I, I, ctypes.c_float, ctypes.c_float, P])

STREAM = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
FLUSH = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")


def ptr(tensor):
    return ctypes.c_void_p(tensor.data_ptr())


class Group:
    """One shape group: count matrices of [rows][columns]."""

    def __init__(self, rows, columns, count, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.rows, self.columns, self.count = rows, columns, count
        self.tall = rows >= columns
        self.m, self.n = (rows, columns) if self.tall else (columns, rows)
        self.parameter = torch.randn(count, rows, columns, device="cuda", generator=g)
        self.gradient = torch.randn(count, rows, columns, device="cuda", generator=g)
        self.buffer = torch.zeros(count, rows, columns, device="cuda")
        self.workspace = torch.empty(count, self.m, self.n, device="cuda")
        self.workspace_half = torch.empty(count, self.m, self.n, dtype=torch.float16, device="cuda")
        self.sumsq = torch.zeros(count, device="cuda")
        self.flags = torch.zeros(count, device="cuda", dtype=torch.int32)
        self.identity = torch.eye(self.n, device="cuda").expand(count, self.n, self.n).contiguous()
        side = max(1, self.n // 128)
        self.partials = torch.empty(count * SPLITS * side * side * 128 * 128, device="cuda")
        self.a = torch.empty(count, self.n, self.n, device="cuda")
        self.a2 = torch.empty(count, self.n, self.n, device="cuda")
        self.b = torch.empty(count, self.n, self.n, device="cuda")
        self.parameter_ptrs = self._pointers(self.parameter)
        self.gradient_ptrs = self._pointers(self.gradient)
        self.buffer_ptrs = self._pointers(self.buffer)

    def _pointers(self, tensor):
        return torch.tensor([tensor[i].data_ptr() for i in range(self.count)], device="cuda", dtype=torch.int64)

    def snapshot(self):
        return (self.parameter.clone(), self.gradient.clone(), self.buffer.clone())

    def restore(self, state):
        self.parameter.copy_(state[0])
        self.gradient.copy_(state[1])
        self.buffer.copy_(state[2])


def reference_step(group, parameter, buffer):
    """One reactive.MuonNS.step, batched over the count."""
    gradient = group.gradient
    buffer = buffer.lerp(gradient, 1 - MOMENTUM)
    parameter = parameter * (1 - LR * WEIGHT_DECAY)
    z = gradient.lerp(buffer, MOMENTUM)
    x = z.clone()
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    x = x / (x.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(5):
        a = x @ x.transpose(1, 2)
        x = C3 * x + (C4 * a + C5 * (a @ a)) @ x
    u = x.transpose(1, 2) if transposed else x
    parameter = parameter + u * (-LR * 0.2 * math.sqrt(max(group.rows, group.columns)))
    return parameter, buffer


def run_fp32(group, fused=True):
    m, n, c = group.m, group.n, group.count
    prepare(ptr(group.gradient_ptrs), ptr(group.buffer_ptrs), ptr(group.workspace), ptr(group.flags), ptr(group.sumsq), c,
            group.rows, group.columns, MOMENTUM, STREAM)
    step = LR * 0.2 * math.sqrt(max(group.rows, group.columns))
    decay = LR * WEIGHT_DECAY
    for iteration in range(5):
        scaled = iteration == 0
        gram_split(ptr(group.workspace), None, ptr(group.a), ptr(group.partials), ptr(group.sumsq), c, m, n, 1.0, 0.0, 0.0,
                   scaled, SPLITS if m >= 1024 else 1, STREAM)
        multiply(ptr(group.a), ptr(group.a), ptr(group.a2), ptr(group.sumsq), c, n, n, 0, STREAM)
        make_b(ptr(group.a), ptr(group.a2), ptr(group.b), c, n, C3, C4, C5, STREAM)
        if fused and iteration == 4:
            apply_fp32(ptr(group.workspace), ptr(group.b), ptr(group.parameter_ptrs), ptr(group.flags), ptr(group.sumsq), c, m, n,
                       0, 0 if group.tall else 1, decay, step, STREAM)
        else:
            multiply(ptr(group.workspace), ptr(group.b), ptr(group.workspace), ptr(group.sumsq), c, m, n, scaled, STREAM)
    if not fused:
        apply_fp32(ptr(group.workspace), ptr(group.identity), ptr(group.parameter_ptrs), ptr(group.flags), ptr(group.sumsq), c, m, n,
                   0, 0 if group.tall else 1, decay, step, STREAM)


def run_fp16(group, fused=True):
    m, n, c = group.m, group.n, group.count
    prepare_half(ptr(group.gradient_ptrs), ptr(group.buffer_ptrs), ptr(group.workspace_half), ptr(group.flags), ptr(group.sumsq), c,
                 group.rows, group.columns, MOMENTUM, STREAM)
    step = LR * 0.2 * math.sqrt(max(group.rows, group.columns))
    decay = LR * WEIGHT_DECAY
    for iteration in range(5):
        scaled = iteration == 0
        gram_half(ptr(group.workspace_half), None, ptr(group.a), ptr(group.partials), ptr(group.sumsq), c, m, n, 1.0, 0.0, 0.0,
                  scaled, SPLITS if m >= 1024 else 1, STREAM)
        multiply(ptr(group.a), ptr(group.a), ptr(group.a2), ptr(group.sumsq), c, n, n, 0, STREAM)
        make_b(ptr(group.a), ptr(group.a2), ptr(group.b), c, n, C3, C4, C5, STREAM)
        if fused and iteration == 4:
            apply_half(ptr(group.workspace_half), ptr(group.b), ptr(group.parameter_ptrs), ptr(group.flags), ptr(group.sumsq), c, m, n,
                       0, 0 if group.tall else 1, decay, step, STREAM)
        else:
            multiply_half(ptr(group.workspace_half), ptr(group.b), ptr(group.workspace_half), ptr(group.sumsq), c, m, n, scaled, STREAM)
    if not fused:
        apply_half(ptr(group.workspace_half), ptr(group.identity), ptr(group.parameter_ptrs), ptr(group.flags), ptr(group.sumsq), c, m, n,
                   0, 0 if group.tall else 1, decay, step, STREAM)


def check(rows, columns, count, seed, steps):
    group = Group(rows, columns, count, seed)
    state = group.snapshot()
    expected, expected_buffer = state[0].clone(), state[2].clone()
    for _ in range(steps):
        expected, expected_buffer = reference_step(group, expected, expected_buffer)

    group.restore(state)
    for _ in range(steps):
        run_fp32(group)
    fp32_error = ((group.parameter - expected).norm() / expected.norm()).item()
    fp32_buffer_error = ((group.buffer - expected_buffer).norm() / expected_buffer.norm()).item()

    group.restore(state)
    for _ in range(steps):
        run_fp16(group)
    fp16_error = ((group.parameter - expected).norm() / expected.norm()).item()
    fp16_buffer_error = ((group.buffer - expected_buffer).norm() / expected_buffer.norm()).item()

    print(f"{count:2d}x{rows}x{columns} steps={steps}: fp32 param {fp32_error:.2e} buffer {fp32_buffer_error:.2e} | "
          f"fp16 param {fp16_error:.2e} buffer {fp16_buffer_error:.2e}")
    return fp16_error


def bench(fn, reps=1):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(15):
        FLUSH.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(True)
        stop = torch.cuda.Event(True)
        start.record()
        for _ in range(reps):
            fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / reps)
    samples.sort()
    return samples[len(samples) // 2]


def bench_shape(rows, columns, count, seed):
    group = Group(rows, columns, count, seed)
    fp32 = bench(lambda: run_fp32(group))
    fp32_unfused = bench(lambda: run_fp32(group, fused=False))
    fp16 = bench(lambda: run_fp16(group))
    print(f"{count}x{rows}x{columns}: fp32 {fp32:.3f} ms (unfused {fp32_unfused:.3f}) | fp16 {fp16:.3f} ms | "
          f"{fp32 / fp16:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="128x128,384x128,8192x128,128x8192,256x128,128x1024")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-shapes", default="8192x128,384x128,128x128")
    args = parser.parse_args()

    worst = 0.0
    for shape in args.shapes.split(","):
        rows, columns = (int(value) for value in shape.split("x"))
        count = 1 if rows * columns > 4_000_000 else 4
        worst = max(worst, check(rows, columns, count, 1234, args.steps))
    print(f"worst fp16 parameter error {worst:.2e}")

    if args.bench:
        for shape in args.bench_shapes.split(","):
            rows, columns = (int(value) for value in shape.split("x"))
            count = 1 if rows * columns > 4_000_000 else 4
            bench_shape(rows, columns, count, 1234)


if __name__ == "__main__":
    main()
