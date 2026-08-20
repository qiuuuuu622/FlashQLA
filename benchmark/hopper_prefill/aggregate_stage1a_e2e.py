#!/usr/bin/env python3
import csv
import json
import math
from pathlib import Path

ROOT = Path("/root/flashqla_prefill_pool_native_e2e_ab_20260820")
ROUNDS = ["stage1a_round1", "stage1a_round2"]
BACKENDS = ["flashqla", "triton"]
CONCURRENCIES = [64, 32, 16, 8, 4, 2, 1]


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def stats(values):
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values),
        "max": max(values),
    }


def load_requests(round_name, backend, concurrency):
    path = (
        ROOT / round_name / backend / "results" / f"c{concurrency}" / "requests.jsonl"
    )
    rows = []
    for line in path.read_text().splitlines():
        item = json.loads(line)
        if item["ok"]:
            rows.append(item)
    return rows


def load_throughput(round_name, backend, concurrency):
    path = (
        ROOT / round_name / backend / "results" / f"c{concurrency}" / "throughput.json"
    )
    return json.loads(path.read_text())


def main():
    output = {
        "method": {
            "latency": "Pool successful per-request observations across both GPU-swap rounds; token_itl pools every inter-token interval.",
            "throughput": "Sum completion tokens from both rounds divided by sum measured wall duration.",
            "relative_change": "100 * (FlashQLA / Triton - 1); negative is better for latency, positive is better for throughput.",
        },
        "concurrency": {},
    }
    flat_rows = []
    for concurrency in CONCURRENCIES:
        by_backend = {}
        for backend in BACKENDS:
            requests = []
            throughput_rows = []
            for round_name in ROUNDS:
                requests.extend(load_requests(round_name, backend, concurrency))
                throughput_rows.append(
                    load_throughput(round_name, backend, concurrency)
                )
            metrics = {
                "ttft_ms": stats([r["ttft_ms"] for r in requests]),
                "tpot_ms": stats([r["tpot_ms"] for r in requests]),
                "request_itl_mean_ms": stats([r["itl_mean_ms"] for r in requests]),
                "token_itl_ms": stats(
                    [v for r in requests for v in r["itl_values_ms"]]
                ),
                "e2e_ms": stats([r["e2e_ms"] for r in requests]),
            }
            completion_tokens = sum(t["completion_tokens"] for t in throughput_rows)
            duration_s = sum(t["duration_s"] for t in throughput_rows)
            metrics["output_throughput_tps"] = completion_tokens / duration_s
            metrics["request_throughput_rps"] = (
                sum(t["requests_success"] for t in throughput_rows) / duration_s
            )
            metrics["requests_success"] = sum(
                t["requests_success"] for t in throughput_rows
            )
            metrics["completion_tokens"] = completion_tokens
            by_backend[backend] = metrics

        changes = {}
        for metric in [
            "ttft_ms",
            "tpot_ms",
            "request_itl_mean_ms",
            "token_itl_ms",
            "e2e_ms",
        ]:
            changes[metric] = {}
            for field in ["mean", "p50", "p90", "p95", "p99"]:
                f = by_backend["flashqla"][metric][field]
                t = by_backend["triton"][metric][field]
                changes[metric][field] = 100.0 * (f / t - 1.0)
        for metric in ["output_throughput_tps", "request_throughput_rps"]:
            changes[metric] = 100.0 * (
                by_backend["flashqla"][metric] / by_backend["triton"][metric] - 1.0
            )

        output["concurrency"][str(concurrency)] = {
            "flashqla": by_backend["flashqla"],
            "triton": by_backend["triton"],
            "relative_change_pct": changes,
        }

        flat_rows.append(
            {
                "concurrency": concurrency,
                "flash_ttft_mean_ms": by_backend["flashqla"]["ttft_ms"]["mean"],
                "triton_ttft_mean_ms": by_backend["triton"]["ttft_ms"]["mean"],
                "ttft_change_pct": changes["ttft_ms"]["mean"],
                "flash_tpot_mean_ms": by_backend["flashqla"]["tpot_ms"]["mean"],
                "triton_tpot_mean_ms": by_backend["triton"]["tpot_ms"]["mean"],
                "tpot_change_pct": changes["tpot_ms"]["mean"],
                "flash_itl_mean_ms": by_backend["flashqla"]["token_itl_ms"]["mean"],
                "triton_itl_mean_ms": by_backend["triton"]["token_itl_ms"]["mean"],
                "itl_change_pct": changes["token_itl_ms"]["mean"],
                "flash_e2e_mean_ms": by_backend["flashqla"]["e2e_ms"]["mean"],
                "triton_e2e_mean_ms": by_backend["triton"]["e2e_ms"]["mean"],
                "e2e_change_pct": changes["e2e_ms"]["mean"],
                "flash_output_tps": by_backend["flashqla"]["output_throughput_tps"],
                "triton_output_tps": by_backend["triton"]["output_throughput_tps"],
                "output_tps_change_pct": changes["output_throughput_tps"],
            }
        )

    out_dir = ROOT / "stage1a_summary"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "pooled_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    with (out_dir / "pooled_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys())
        writer.writeheader()
        writer.writerows(flat_rows)
    print(json.dumps(flat_rows, indent=2))


if __name__ == "__main__":
    main()
