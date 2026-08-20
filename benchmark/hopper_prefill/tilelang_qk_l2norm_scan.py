#!/usr/bin/env python3
import argparse
import json
import math
import statistics

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import l2norm_qk_fwd


@tilelang.jit(
    out_idx=[2, 3],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def make_qk_l2norm(head_dim=128, block_rows=1, threads=128):
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        q: T.Tensor((rows, head_dim), "bfloat16"),
        k: T.Tensor((rows, head_dim), "bfloat16"),
        qo: T.Tensor((rows, head_dim), "bfloat16"),
        ko: T.Tensor((rows, head_dim), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as bx:
            qf = T.alloc_fragment((block_rows, head_dim), "float32")
            kf = T.alloc_fragment((block_rows, head_dim), "float32")
            q2 = T.alloc_fragment((block_rows, head_dim), "float32")
            k2 = T.alloc_fragment((block_rows, head_dim), "float32")
            qs = T.alloc_fragment((block_rows,), "float32")
            ks = T.alloc_fragment((block_rows,), "float32")
            qout = T.alloc_fragment((block_rows, head_dim), "bfloat16")
            kout = T.alloc_fragment((block_rows, head_dim), "bfloat16")

            T.copy(q[bx * block_rows, 0], qf)
            T.copy(k[bx * block_rows, 0], kf)
            for i, j in T.Parallel(block_rows, head_dim):
                q2[i, j] = qf[i, j] * qf[i, j]
                k2[i, j] = kf[i, j] * kf[i, j]
            T.reduce_sum(q2, qs, dim=1)
            T.reduce_sum(k2, ks, dim=1)
            for i in T.Parallel(block_rows):
                qs[i] = T.rsqrt(qs[i] + T.float32(1e-6))
                ks[i] = T.rsqrt(ks[i] + T.float32(1e-6))
            for i, j in T.Parallel(block_rows, head_dim):
                qout[i, j] = qf[i, j] * qs[i]
                kout[i, j] = kf[i, j] * ks[i]
            T.copy(qout, qo[bx * block_rows, 0])
            T.copy(kout, ko[bx * block_rows, 0])

    return kernel


def pct(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo)


def bench(fn, rounds=7, inner=1000):
    for _ in range(100):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) / inner)
    return {
        "round_ms": samples,
        "p50_ms": pct(samples, 0.5),
        "p90_ms": pct(samples, 0.9),
        "mean_ms": statistics.fmean(samples),
    }


def error(a, b):
    d = a.float() - b.float()
    return {
        "max_abs": d.abs().max().item(),
        "rmse": d.square().mean().sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), dim=0
        ).item(),
        "exact": bool(torch.equal(a, b)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--inner", type=int, default=1000)
    args = p.parse_args()
    rows = args.tokens * 16
    torch.manual_seed(20260820 + args.tokens)
    q = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    qref, kref = l2norm_qk_fwd(q, k)
    torch.cuda.synchronize()
    result = {
        "tokens": args.tokens,
        "rows": rows,
        "triton": bench(lambda: l2norm_qk_fwd(q, k), inner=args.inner),
        "tilelang": {},
    }
    for threads in (32, 64, 128):
        for block_rows in (1, 2, 4, 8):
            name = f"t{threads}_r{block_rows}"
            mod = make_qk_l2norm(head_dim=128, block_rows=block_rows, threads=threads)
            qo, ko = mod(q, k)
            torch.cuda.synchronize()
            result["tilelang"][name] = {
                "q_error": error(qo, qref),
                "k_error": error(ko, kref),
                "timing": bench(lambda m=mod: m(q, k), inner=args.inner),
                "resource_usage": str(mod.resource_usage),
            }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
