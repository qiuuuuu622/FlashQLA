#!/usr/bin/env python3
import argparse
import json
import statistics
import torch
import tilelang
import tilelang.language as T


def make_kernel(cluster_size: int, use_multicast: bool, n: int = 8192):
    mask = (1 << cluster_size) - 1

    @T.prim_func
    def kernel(a: T.Tensor((n,), "float16"), b: T.Tensor((cluster_size, n), "float16")):
        with T.Kernel(
            cluster_size, threads=128, cluster_dims=(cluster_size, 1, 1)
        ) as pid:
            shared = T.alloc_shared((n,), "float16")
            ready = T.alloc_barrier(32)
            tx = T.get_thread_binding()
            if tx < 32:
                if use_multicast:
                    T.tma_copy(
                        a[0:n],
                        shared,
                        barrier=ready,
                        leader_scope_threads=32,
                        annotations={"cluster_mask": mask},
                    )
                else:
                    T.tma_copy(
                        a[0:n],
                        shared,
                        barrier=ready,
                        leader_scope_threads=32,
                    )
                T.barrier_arrive(ready)
            T.barrier_wait(ready, 0)
            for i in T.Parallel(n):
                b[pid, i] = shared[i]

    return kernel


def quantile(xs, q):
    xs = sorted(xs)
    p = (len(xs) - 1) * q
    lo = int(p)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] * (hi - p) + xs[hi] * (p - lo)


def measure(mod, x, warmup=100, rounds=7, inner=1000):
    for _ in range(warmup):
        mod(x)
    torch.cuda.synchronize()
    rows = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(inner):
            mod(x)
        e.record()
        e.synchronize()
        rows.append(s.elapsed_time(e) * 1000.0 / inner)
    return {
        "round_us": rows,
        "p50_us": quantile(rows, 0.5),
        "p90_us": quantile(rows, 0.9),
        "mean_us": statistics.fmean(rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cluster", type=int, choices=(2, 4), required=True)
    p.add_argument("--n", type=int, default=8192)
    args = p.parse_args()
    x = torch.randn(args.n, device="cuda", dtype=torch.float16)
    mods = {}
    sources = {}
    parity = {}
    for name, mc in (("unicast", False), ("multicast", True)):
        mods[name] = tilelang.compile(
            make_kernel(args.cluster, mc, args.n),
            out_idx=[1],
            execution_backend="cython",
        )
        sources[name] = mods[name].get_kernel_source()
        y = mods[name](x)
        torch.cuda.synchronize()
        parity[name] = {
            "max_abs": (y - x[None, :]).abs().max().item(),
            "all_equal": bool(torch.equal(y, x[None, :].expand_as(y))),
            "has_multicast_ptx_path": "tma_load_multicast" in sources[name],
        }
    # ABBA to expose clock/order sensitivity.
    by_round = []
    for order in (
        ("unicast", "multicast"),
        ("multicast", "unicast"),
        ("multicast", "unicast"),
        ("unicast", "multicast"),
    ):
        row = {"order": order, "results": {}}
        for name in order:
            row["results"][name] = measure(mods[name], x)
        by_round.append(row)
    u = statistics.median(r["results"]["unicast"]["p50_us"] for r in by_round)
    m = statistics.median(r["results"]["multicast"]["p50_us"] for r in by_round)
    print(
        json.dumps(
            {
                "cluster": args.cluster,
                "elements": args.n,
                "bytes_per_cta": args.n * 2,
                "parity": parity,
                "rounds": by_round,
                "aggregate": {
                    "unicast_p50_us": u,
                    "multicast_p50_us": m,
                    "speedup": u / m,
                    "reduction_pct": (u - m) / u * 100,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
