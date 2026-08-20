#!/usr/bin/env python3
import json
import math
from pathlib import Path

ROOT = Path("/root/flashqla_prefill_pool_native_e2e_ab_20260820")
CAMPAIGNS = {
    "old_pool_native": ("round1", "round2"),
    "stage1a_fused_qk": ("stage1a_round1", "stage1a_round2"),
}
BACKENDS = ("flashqla", "triton")
CONCURRENCIES = (64, 32, 16, 8, 4, 2, 1)


def pct(values, q):
    values = sorted(values)
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] if lo == hi else values[lo] * (hi - p) + values[hi] * (p - lo)


def stats(values):
    return {
        "mean": sum(values) / len(values),
        **{f"p{int(q * 100)}": pct(values, q) for q in (0.5, 0.9, 0.95, 0.99)},
    }


def load_requests(round_name, backend, concurrency):
    path = (
        ROOT / round_name / backend / "results" / f"c{concurrency}" / "requests.jsonl"
    )
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if json.loads(line)["ok"]
    ]


def load_throughput(round_name, backend, concurrency):
    path = (
        ROOT / round_name / backend / "results" / f"c{concurrency}" / "throughput.json"
    )
    return json.loads(path.read_text())


def aggregate(rounds, backend, concurrency):
    requests = [
        r
        for round_name in rounds
        for r in load_requests(round_name, backend, concurrency)
    ]
    throughput = [
        load_throughput(round_name, backend, concurrency) for round_name in rounds
    ]
    out = {
        "ttft_ms": stats([r["ttft_ms"] for r in requests]),
        "tpot_ms": stats([r["tpot_ms"] for r in requests]),
        "itl_ms": stats([v for r in requests for v in r["itl_values_ms"]]),
        "e2e_ms": stats([r["e2e_ms"] for r in requests]),
        "output_tps": sum(x["completion_tokens"] for x in throughput)
        / sum(x["duration_s"] for x in throughput),
        "success": sum(x["requests_success"] for x in throughput),
        "tokens": sum(x["completion_tokens"] for x in throughput),
    }
    return out


def main():
    result = {}
    for campaign, rounds in CAMPAIGNS.items():
        result[campaign] = {}
        for c in CONCURRENCIES:
            f = aggregate(rounds, "flashqla", c)
            t = aggregate(rounds, "triton", c)
            change = {}
            for metric in ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"):
                change[metric] = {
                    field: 100 * (f[metric][field] / t[metric][field] - 1)
                    for field in ("mean", "p50", "p90", "p95", "p99")
                }
            change["output_tps"] = 100 * (f["output_tps"] / t["output_tps"] - 1)
            result[campaign][str(c)] = {
                "flashqla": f,
                "triton": t,
                "change_pct": change,
            }

    comparison = {}
    for c in CONCURRENCIES:
        old = result["old_pool_native"][str(c)]["change_pct"]
        new = result["stage1a_fused_qk"][str(c)]["change_pct"]
        comparison[str(c)] = {
            "old_ttft_change_pct": old["ttft_ms"]["mean"],
            "new_ttft_change_pct": new["ttft_ms"]["mean"],
            "ttft_advantage_delta_pp": old["ttft_ms"]["mean"] - new["ttft_ms"]["mean"],
            "old_tpot_change_pct": old["tpot_ms"]["mean"],
            "new_tpot_change_pct": new["tpot_ms"]["mean"],
            "tpot_advantage_delta_pp": old["tpot_ms"]["mean"] - new["tpot_ms"]["mean"],
            "old_itl_change_pct": old["itl_ms"]["mean"],
            "new_itl_change_pct": new["itl_ms"]["mean"],
            "itl_advantage_delta_pp": old["itl_ms"]["mean"] - new["itl_ms"]["mean"],
            "old_e2e_change_pct": old["e2e_ms"]["mean"],
            "new_e2e_change_pct": new["e2e_ms"]["mean"],
            "e2e_advantage_delta_pp": old["e2e_ms"]["mean"] - new["e2e_ms"]["mean"],
            "old_output_tps_change_pct": old["output_tps"],
            "new_output_tps_change_pct": new["output_tps"],
            "output_tps_advantage_delta_pp": new["output_tps"] - old["output_tps"],
        }
    payload = {"campaigns": result, "comparison": comparison}
    out_dir = ROOT / "stage1a_summary"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "campaign_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
