#!/usr/bin/env python3
import argparse
import json
import math
import statistics
import time

import torch

from flash_qla.ops.gated_delta_rule.chunk import (
    CHUNK_SIZE,
    chunk_gated_delta_rule_pool_inference,
)
from flash_qla.ops.gated_delta_rule.chunk.hopper import fused_gdr_fwd, kkt_solve
from flash_qla.ops.utils import chunk_local_cumsum
from flash_qla.utils import l2norm_fwd

HK, HV, D = 16, 32, 128


def percentile(values, q):
    values = sorted(values)
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] if lo == hi else values[lo] * (hi - p) + values[hi] * (p - lo)


def measure(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gpu, wall = [], []
    for _ in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        before = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - before) * 1000)
        gpu.append(start.elapsed_time(end))

    def summary(x):
        return {
            "mean": statistics.fmean(x),
            "p50": percentile(x, 0.50),
            "p90": percentile(x, 0.90),
            "p99": percentile(x, 0.99),
            "min": min(x),
            "max": max(x),
        }

    return {"gpu_ms": summary(gpu), "wall_ms": summary(wall)}


def make_inputs(lengths, seed):
    batch, total = len(lengths), sum(lengths)
    torch.manual_seed(seed + batch * 100000 + total)
    q = torch.randn(1, total, HK, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(1, total, HV, D, device="cuda", dtype=torch.bfloat16)
    g = torch.nn.functional.logsigmoid(
        torch.randn(1, total, HV, device="cuda", dtype=torch.bfloat16)
    )
    beta = torch.sigmoid(torch.randn_like(g))
    cu = torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
        device="cuda",
        dtype=torch.int32,
    )
    indices = torch.arange(batch, device="cuda", dtype=torch.int32) + 2
    pool = torch.randn(batch + 4, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    dense = pool[indices.long()].contiguous()
    return q, k, v, g, beta, cu, indices, pool, dense


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--seed", type=int, default=20260820)
    p.add_argument("--nvtx-iterations", type=int, default=0)
    args = p.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    q, k, v, g, beta, cu, indices, pool, dense = make_inputs(lengths, args.seed)

    # Materialize dependencies once for isolated-stage measurement.
    qn, _ = l2norm_fwd(q)
    kn, _ = l2norm_fwd(k)
    gc = chunk_local_cumsum(g=g, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
    A = kkt_solve(k=kn, b=beta, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
    torch.cuda.synchronize()

    funcs = {
        "q_l2norm": lambda: l2norm_fwd(q),
        "k_l2norm": lambda: l2norm_fwd(k),
        "g_chunk_cumsum": lambda: chunk_local_cumsum(
            g=g, cu_seqlens=cu, chunk_size=CHUNK_SIZE
        ),
        "kkt_solve": lambda: kkt_solve(
            k=kn, b=beta, cu_seqlens=cu, chunk_size=CHUNK_SIZE
        ),
        "gdn_main_pool_load_store": lambda: fused_gdr_fwd(
            q=qn,
            k=kn,
            v=v,
            a=A,
            g=gc,
            b=beta,
            initial_state=pool,
            initial_state_indices=indices,
            output_final_state=True,
            output_h=False,
            output_o=True,
            cu_seqlens=cu,
            state_v_first=True,
        ),
        "gdn_main_dense_load_no_store": lambda: fused_gdr_fwd(
            q=qn,
            k=kn,
            v=v,
            a=A,
            g=gc,
            b=beta,
            initial_state=dense,
            output_final_state=False,
            output_h=False,
            output_o=True,
            cu_seqlens=cu,
            state_v_first=True,
        ),
        "gdn_main_no_load_no_store": lambda: fused_gdr_fwd(
            q=qn,
            k=kn,
            v=v,
            a=A,
            g=gc,
            b=beta,
            initial_state=None,
            output_final_state=False,
            output_h=False,
            output_o=True,
            cu_seqlens=cu,
            state_v_first=True,
        ),
        "full_pool_native": lambda: chunk_gated_delta_rule_pool_inference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state_source=pool,
            initial_state_indices=indices,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            state_v_first=True,
        ),
    }

    results = {}
    for name, fn in funcs.items():
        print(f"measuring {name}", flush=True)
        results[name] = measure(fn, args.warmup, args.repeats)

    for _ in range(args.nvtx_iterations):
        for name in (
            "q_l2norm",
            "k_l2norm",
            "g_chunk_cumsum",
            "kkt_solve",
            "gdn_main_pool_load_store",
        ):
            torch.cuda.nvtx.range_push(name)
            funcs[name]()
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    report = {
        "lengths": lengths,
        "batch": len(lengths),
        "total_tokens": sum(lengths),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
