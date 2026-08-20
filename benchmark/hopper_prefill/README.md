# Hopper Prefill benchmark harnesses

These scripts reproduce the component and end-to-end analysis described in
[`docs/hopper_prefill_optimization_h100.md`](../../docs/hopper_prefill_optimization_h100.md).

| Script | Purpose |
|---|---|
| `profile_prefill_stages.py` | CUDA-event and NVTX decomposition of Q/K L2Norm, G cumsum, KKT, GDN main, state I/O, and the complete pool-native component |
| `strict_stage1a_qk_ab.py` | Representative-shape ABBA comparison of separate and fused Q/K normalization |
| `strict_stage1a_full_matrix.py` | Four-round ABBA comparison across the empirical shape trace and boundary shapes |
| `stage1a_correctness_gates.py` | 256-step recurrent, slot-isolation, scratch-slot, and CUDA Graph correctness gates |
| `cluster_tma_split_phase_probe.py` | Standalone CTA-cluster/TMA multicast capability and latency probe |
| `tilelang_qk_l2norm_scan.py` | TileLang Q/K L2Norm thread/block-row configuration scan |
| `aggregate_stage1a_e2e.py` | Pool raw observations from both GPU-swap rounds |
| `compare_prefill_campaigns.py` | Compare the old and current FlashQLA-versus-Triton margins |

The scripts assume the Qwen3.6 H100 environment used for the recorded
campaign. Absolute paths in the two aggregation scripts intentionally point to
the preserved remote result tree; adjust `ROOT` when copying results elsewhere.

The `results/` directory contains the 413-shape component observations, final
correctness output, pooled end-to-end metrics, and cross-campaign comparison.
Per-request end-to-end JSONL files remain under
`/root/flashqla_prefill_pool_native_e2e_ab_20260820` because they include the
complete workload result set and are substantially larger.
