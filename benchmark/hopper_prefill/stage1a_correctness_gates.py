#!/usr/bin/env python3
import json
import torch

from flash_qla.ops.gated_delta_rule.chunk import (
    CHUNK_SIZE,
    chunk_gated_delta_rule_pool_inference,
)
from flash_qla.ops.gated_delta_rule.chunk.hopper import fused_gdr_fwd, kkt_solve
from flash_qla.ops.utils import chunk_local_cumsum
from flash_qla.utils import l2norm_fwd

HK, HV, D = 16, 32, 128


def metrics(a, b):
    af, bf = a.float(), b.float()
    delta = af - bf
    return {
        "max_abs": delta.abs().max().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            af.flatten(), bf.flatten(), dim=0
        ).item(),
        "a_norm": af.norm().item(),
        "b_norm": bf.norm().item(),
        "norm_drift_rel": abs(af.norm().item() - bf.norm().item())
        / max(bf.norm().item(), 1e-12),
        "finite": bool(torch.isfinite(af).all() and torch.isfinite(bf).all()),
    }


def make_step(seed, tokens=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(
        1, tokens, HK, D, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn_like(q)
    v = torch.randn(
        1, tokens, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    g = torch.nn.functional.logsigmoid(
        torch.randn(1, tokens, HV, generator=gen, device="cuda", dtype=torch.bfloat16)
    )
    beta = torch.sigmoid(
        torch.randn(1, tokens, HV, generator=gen, device="cuda", dtype=torch.bfloat16)
    )
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    return q, k, v, g, beta, cu


def baseline(step, pool, idx):
    q, k, v, g, beta, cu = step
    qn, _ = l2norm_fwd(q)
    kn, _ = l2norm_fwd(k)
    gc = chunk_local_cumsum(g=g, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
    a = kkt_solve(k=kn, b=beta, cu_seqlens=cu, chunk_size=CHUNK_SIZE)
    return fused_gdr_fwd(
        q=qn,
        k=kn,
        v=v,
        a=a,
        g=gc,
        b=beta,
        initial_state=pool,
        initial_state_indices=idx,
        output_final_state=True,
        output_h=False,
        output_o=True,
        cu_seqlens=cu,
        state_v_first=True,
    )[0]


def stage1a(step, pool, idx):
    q, k, v, g, beta, cu = step
    return chunk_gated_delta_rule_pool_inference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state_source=pool,
        initial_state_indices=idx,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )


def recurrent_gate():
    torch.manual_seed(20260820)
    pool_seed = torch.randn(5, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    base_pool, test_pool = pool_seed.clone(), pool_seed.clone()
    idx = torch.tensor([2], device="cuda", dtype=torch.int32)
    checkpoints = {}
    for step_id in range(1, 257):
        step = make_step(100000 + step_id)
        out_base = baseline(step, base_pool, idx)
        out_test = stage1a(step, test_pool, idx)
        if step_id in (1, 8, 32, 64, 256):
            checkpoints[str(step_id)] = {
                "output": metrics(out_test, out_base),
                "state": metrics(test_pool[2], base_pool[2]),
            }
    untouched = {str(i): metrics(test_pool[i], pool_seed[i]) for i in (0, 1, 3, 4)}
    return {"checkpoints": checkpoints, "untouched_slots": untouched}


def slot_gate():
    step = make_step(33001, tokens=17)
    torch.manual_seed(33002)
    pool_seed = torch.randn(4, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    # Negative slot maps to the final pool slot, which SGLang reserves as a
    # scratch lane. It may change the scratch slot, but never a live slot.
    pool = pool_seed.clone()
    base_pool = pool_seed.clone()
    idx = torch.tensor([-1], device="cuda", dtype=torch.int32)
    out = stage1a(step, pool, idx)
    out_base = baseline(step, base_pool, idx)
    return {
        "output_finite": bool(torch.isfinite(out).all()),
        "output_vs_baseline": metrics(out, out_base),
        "live_slots_unchanged": metrics(pool[:-1], pool_seed[:-1]),
        "scratch_slot_vs_baseline": metrics(pool[-1], base_pool[-1]),
        "scratch_slot_changed": metrics(pool[-1], pool_seed[-1])["max_abs"] > 0,
    }


def graph_gate():
    step = make_step(44001, tokens=128)
    torch.manual_seed(44002)
    seed = torch.randn(3, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    idx = torch.tensor([1], device="cuda", dtype=torch.int32)
    eager_pool = seed.clone()
    graph_pool = seed.clone()

    # Compile/cache every dynamic helper before capture.
    for _ in range(5):
        graph_pool.copy_(seed)
        eager = stage1a(step, graph_pool, idx)
    torch.cuda.synchronize()
    graph_pool.copy_(seed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = stage1a(step, graph_pool, idx)
    torch.cuda.synchronize()

    # Compare two sequential state-updating graph replays with eager Stage1A.
    graph_pool.copy_(seed)
    eager_pool.copy_(seed)
    rows = {}
    for replay_id in (1, 2):
        graph.replay()
        eager = stage1a(step, eager_pool, idx)
        torch.cuda.synchronize()
        rows[str(replay_id)] = {
            "output": metrics(captured, eager),
            "state": metrics(graph_pool[1], eager_pool[1]),
        }
    return {"capture_succeeded": True, "replays": rows}


def main():
    result = {"recurrent": recurrent_gate(), "negative_slot": slot_gate()}
    try:
        result["cuda_graph"] = graph_gate()
    except Exception as exc:
        result["cuda_graph"] = {
            "capture_succeeded": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
