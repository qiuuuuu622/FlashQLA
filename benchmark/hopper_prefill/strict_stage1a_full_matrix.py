#!/usr/bin/env python3
import argparse
import collections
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
    for _ in range(12):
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


def make(lengths):
    B = len(lengths)
    T = sum(lengths)
    torch.manual_seed(420000 + B * 1000 + T)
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
    idx = (torch.randperm(B + 8, device="cuda", dtype=torch.int32)[:B] + 2).to(
        torch.int32
    )
    seed = torch.randn(B + 12, HV, D, D, device="cuda", dtype=torch.float32)
    pools = {name: seed.clone() for name in ("baseline", "stage1a")}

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

    return {"baseline": baseline, "stage1a": stage1a}, pools, idx, seed


def error(a, b):
    d = (a.float() - b.float()).abs()
    return {
        "max_abs": d.max().item(),
        "rmse": d.square().mean().sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), dim=0
        ).item(),
    }


def run_shape(label, lengths, reps, weight, source):
    fns, pools, idx, seed = make(lengths)
    # Fresh-state correctness.
    outs = {}
    for name in ("baseline", "stage1a"):
        pools[name].copy_(seed)
        outs[name] = fns[name]()
    torch.cuda.synchronize()
    parity = {
        "stage1a": {
            "output": error(outs["baseline"], outs["stage1a"]),
            "state": error(pools["baseline"][idx.long()], pools["stage1a"][idx.long()]),
        }
    }
    rounds = []
    for rid, order in enumerate(ORDERS):
        row = {"round": rid, "order": order, "backends": {}}
        for name in order:
            row["backends"][name] = measure(fns[name], reps)
        rounds.append(row)
    return {
        "label": label,
        "source": source,
        "weight": weight,
        "batch": len(lengths),
        "lengths": lengths,
        "total_tokens": sum(lengths),
        "parity": parity,
        "rounds": rounds,
    }


def shapes(trace):
    observed = collections.Counter()
    with open(trace) as f:
        for line in f:
            x = json.loads(line)
            observed[tuple(x["seq_lengths"])] += 1
    out = []
    for i, (lengths, weight) in enumerate(observed.most_common()):
        out.append((f"empirical_{i:03d}", list(lengths), weight, "empirical"))
    boundaries = []
    for L in (1, 63, 64, 65, 127, 128, 129, 511, 512, 513, 2048, 8191, 8192):
        boundaries.append((f"boundary_b1_l{L}", [L]))
    for B, L in (
        (2, 64),
        (2, 128),
        (2, 4096),
        (4, 64),
        (4, 128),
        (4, 2048),
        (7, 1),
        (7, 64),
        (7, 1170),
        (8, 1),
        (8, 64),
        (8, 128),
        (8, 1024),
    ):
        boundaries.append((f"boundary_b{B}_l{L}", [L] * B))
    seen = set(observed)
    for label, lengths in boundaries:
        if tuple(lengths) not in seen:
            out.append((label, lengths, 0, "boundary"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    selected = shapes(a.trace)
    if a.limit is not None:
        selected = selected[: a.limit]
    with open(a.output, "w") as f:
        for label, lengths, weight, source in selected:
            r = run_shape(label, lengths, a.repeats, weight, source)
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")
            f.flush()


main()
