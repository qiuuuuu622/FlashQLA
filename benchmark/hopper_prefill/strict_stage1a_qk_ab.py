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
ORDERS = [
    ("baseline", "stage1a"),
    ("stage1a", "baseline"),
    ("stage1a", "baseline"),
    ("baseline", "stage1a"),
]


def pct(v, q):
    v = sorted(v)
    p = (len(v) - 1) * q
    lo = math.floor(p)
    hi = math.ceil(p)
    return v[lo] if lo == hi else v[lo] * (hi - p) + v[hi] * (p - lo)


def stats(v):
    return {
        "mean": statistics.fmean(v),
        "p50": pct(v, 0.5),
        "p90": pct(v, 0.9),
        "p99": pct(v, 0.99),
        "min": min(v),
        "max": max(v),
    }


def measure(fn, reps):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    gpu = []
    wall = []
    for _ in range(reps):
        torch.cuda.synchronize()
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        t = time.perf_counter()
        s.record()
        fn()
        e.record()
        e.synchronize()
        wall.append((time.perf_counter() - t) * 1000)
        gpu.append(s.elapsed_time(e))
    return {"gpu_ms": stats(gpu), "wall_ms": stats(wall)}


def err(a, b):
    d = (a.float() - b.float()).abs()
    return {
        "max_abs": d.max().item(),
        "rmse": d.square().mean().sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), dim=0
        ).item(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=100)
    a = p.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    B = len(lengths)
    T = sum(lengths)
    torch.manual_seed(20260820 + B * 100000 + T)
    q = torch.randn(1, T, HK, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(1, T, HV, D, device="cuda", dtype=torch.bfloat16)
    g = torch.nn.functional.logsigmoid(
        torch.randn(1, T, HV, device="cuda", dtype=torch.bfloat16)
    )
    beta = torch.sigmoid(torch.randn_like(g))
    cu = torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
        device="cuda",
        dtype=torch.int32,
    )
    idx = torch.arange(B, device="cuda", dtype=torch.int32) + 2
    seed = torch.randn(B + 4, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    pools = {n: seed.clone() for n in ("baseline", "stage1a")}

    def baseline():
        qn, _ = l2norm_fwd(q)
        kn, _ = l2norm_fwd(k)
        gc = chunk_local_cumsum(g=g, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
        A = kkt_solve(k=kn, b=beta, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
        return fused_gdr_fwd(
            q=qn,
            k=kn,
            v=v,
            a=A,
            g=gc,
            b=beta,
            initial_state=pools["baseline"],
            initial_state_indices=idx,
            output_final_state=True,
            output_h=False,
            output_o=True,
            cu_seqlens=cu,
            state_v_first=True,
        )[0]

    def stage1a():
        return chunk_gated_delta_rule_pool_inference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state_source=pools["stage1a"],
            initial_state_indices=idx,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            state_v_first=True,
        )

    fns = {"baseline": baseline, "stage1a": stage1a}
    outs = {}
    for n in fns:
        pools[n].copy_(seed)
        outs[n] = fns[n]()
    torch.cuda.synchronize()
    parity = {
        "output": err(outs["stage1a"], outs["baseline"]),
        "state": err(pools["stage1a"][idx.long()], pools["baseline"][idx.long()]),
    }
    rounds = []
    for rid, order in enumerate(ORDERS):
        row = {"round": rid, "order": order, "backends": {}}
        for n in order:
            row["backends"][n] = measure(fns[n], a.repeats)
        rounds.append(row)
    result = {
        "lengths": lengths,
        "batch": B,
        "total_tokens": T,
        "parity": parity,
        "rounds": rounds,
    }
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
