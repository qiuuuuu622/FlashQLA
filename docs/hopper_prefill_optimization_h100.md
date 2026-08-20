# H100 pool-native Prefill optimization campaign

This document records the component profiling, strict component A/B tests,
Hopper-specific experiments, correctness gates, and SGLang end-to-end results
for the FlashQLA pool-native Prefill backend. The fixed code baseline is commit
`184d4f97f4a4a86da0a4b82c6d6b0ed1e9c2d0ed`.

## Outcome

The production change fuses the two inference-only Q/K L2 normalization calls
into one compiled operation and avoids materializing the two unused `rstd`
outputs. It preserves the public SGLang backend interface, FP32 recurrent
state, disabled Auto-CP behavior, pool slot semantics, and Triton Decode
backend.

Across 393 empirical shapes from the target workload, the frequency-weighted
component P50 changed from 0.436164 ms to 0.384896 ms:

- speedup: 1.13320x;
- latency reduction: 11.7543%;
- bootstrap 95% speedup confidence interval: 1.13126x to 1.13518x;
- per-shape speedup range: 1.07743x to 1.22549x.

All 393 empirical and 20 additional boundary shapes produced exact output and
state values. The 256-step recurrent, negative/scratch slot, live-slot
isolation, and two-replay CUDA Graph gates also passed exactly.

No Hopper-only experiment produced a safe, universal improvement over this
version. CTA clusters, DSM, TMA multicast, TMA cache hints, and producer-
consumer fusion remain rejected experiments and are not in the production
path.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 |
| SGLang | 0.5.16 |
| FlashQLA package | 0.1.2+5bc39a2 plus commit 184d4f9 and this change |
| TileLang | 0.1.11 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| Nsight Systems | 2026.3.1 |
| Model | `/root/models/qwen3.6_BF16` |
| Component shape trace | `/root/flashqla_prefill_component_opt_20260820/real_shape_trace/gdn_prefill_shapes.jsonl` |
| End-to-end dataset | `/root/flashqla_prefill_pool_native_e2e_ab_20260820/input/requests_200_seed42_max8k_openai.jsonl` |

## Baseline profile

Nsight Systems on the representative B2, 8,192-token shape attributed the
pool-native component GPU time as follows:

| Stage | Share | Representative time |
|---|---:|---:|
| fused GDN main with pool load/store | 62.5% | 143.18 us |
| KKT solve | 18.9% | 61.69 us |
| Q and K L2Norm | 14.2% | 2 x 23.97 us |
| G chunk cumsum | 1.2% | 4.03 us |

The baseline report is
`/root/flashqla_hopper_opt_20260820/nsys_baseline/b2_8192.nsys-rep`.
The post-change report is
`/root/flashqla_hopper_opt_20260820/nsys_stage1a/b2_8192.nsys-rep`.

## Strict component results

The harness runs four ABBA rounds on one GPU after warm-up and records CUDA
event time and CPU wall time. The following rows are representative GPU P50
speedups:

| Batch | Total tokens | Speedup | Latency reduction |
|---:|---:|---:|---:|
| 1 | 2,048 | 1.1957x | 16.37% |
| 1 | 3,072 | 1.1783x | 15.13% |
| 1 | 8,192 | 1.1127x | 10.13% |
| 2 | 8,192 | 1.1476x | 12.86% |
| 4 | 8,192 | 1.1571x | 13.58% |

Frequency-weighted speedups by observed batch were B1 1.1463x, B2 1.1164x,
B3 1.1111x, B4 1.1203x, B5 1.1240x, B6 1.1317x, and B7 1.1229x.

Raw component observations are stored in
`/root/flashqla_hopper_opt_20260820/stage1a_full_matrix/results.jsonl`.

## Hopper-specific experiments

| Experiment | Result | Decision |
|---|---|---|
| CTA cluster plus TMA multicast, 2 CTAs, 16 KiB per CTA | 1.53% slower than unicast | Reject |
| CTA cluster plus TMA multicast, 4 CTAs, 16 KiB per CTA | 0.63% slower than unicast | Reject |
| DSM and installed TileLang cluster tests | aligned fast paths passed; installed 0.1.11 has a non-16-byte fallback limitation | Do not use in production path |
| TMA cache hints | -0.85% to +0.28% across five shapes | Reject as noise/no universal gain |
| Standalone TileLang fused Q/K L2Norm | about 0.198 ms versus compiled baseline 0.0803 ms | Reject; about 2.46x slower |
| Normalize Q/K inside GDN producer-consumer kernel | +16.8% at B1x2048 but -29.4% at B1x8192 and -14.6% at B2x8192 | Reject shape-dependent branch |
| Tuned normalization rows | B4x8192 reached 1.249x, but B1x8192 remained 5.7% slower | Reject; no unified configuration |
| KKT plus cumsum prototype | generated NaN KKT output | Reject before performance testing |

The decisive limitation is that larger shapes are dominated by FP32 recurrent
state traffic and matrix-vector reduction. Multicasting Q/K fragments does not
remove that traffic, while cluster synchronization and reduced occupancy add
overhead. A shape-dependent dispatch could win selected cases, but it was not
accepted because the campaign required one maintainable configuration.

## Correctness gates

The final code passed:

- 413/413 shape comparisons with exact output and state;
- 256 sequential recurrent Decode-style state updates with exact output and
  state at every checkpoint;
- untouched live slots remaining byte-identical;
- `initial_state_indices=-1` mapping to the final scratch slot exactly;
- CUDA Graph capture and two sequential state-updating replays exactly.

The final gate output is
`/root/flashqla_hopper_opt_20260820/stage1a_correctness_gates_after_restore.json`.

## SGLang end-to-end configuration

The current FlashQLA Prefill backend was compared with the SGLang Triton
Prefill backend. Decode used Triton on both sides. Both used FA3 full
attention, TP1, compressed-tensors, a 32,768-token context,
`chunked-prefill-size=8192`, `max-prefill-tokens=16384`,
`max-running-requests=64`, CUDA Graphs enabled, and RadixCache disabled.

Each concurrency processed the same 200 requests with fixed 128-token output
and `ignore_eos=true`. Every level was warmed before measurement. Two rounds
exchanged GPU0/GPU1 and their CPU/client affinities. All 5,600 measured
requests succeeded and every backend/concurrency/round produced exactly 25,600
output tokens.

### TTFT and output throughput

Cells are `FlashQLA / Triton (FlashQLA relative change)`. Lower latency and
higher throughput are better.

| Concurrency | TTFT mean (ms) | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | Output throughput (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 64 | 3262.47 / 3422.36 (-4.67%) | 2632.80 / 2846.36 (-7.50%) | 6317.57 / 6589.11 (-4.12%) | 9469.81 / 9786.10 (-3.23%) | 849.56 / 817.66 (+3.90%) |
| 32 | 1668.67 / 1762.37 (-5.32%) | 1400.76 / 1470.85 (-4.77%) | 3156.06 / 3244.17 (-2.72%) | 4276.63 / 4495.22 (-4.86%) | 793.43 / 764.31 (+3.81%) |
| 16 | 971.02 / 1044.92 (-7.07%) | 872.48 / 929.38 (-6.12%) | 1769.91 / 1852.53 (-4.46%) | 2450.51 / 2596.94 (-5.64%) | 707.97 / 684.67 (+3.40%) |
| 8 | 599.18 / 633.03 (-5.35%) | 532.52 / 566.44 (-5.99%) | 1120.85 / 1168.54 (-4.08%) | 1697.63 / 1784.13 (-4.85%) | 593.83 / 577.11 (+2.90%) |
| 4 | 353.93 / 368.69 (-4.00%) | 282.47 / 290.97 (-2.92%) | 715.07 / 742.10 (-3.64%) | 1066.28 / 1130.18 (-5.65%) | 450.21 / 440.11 (+2.29%) |
| 2 | 212.37 / 223.65 (-5.04%) | 149.47 / 155.24 (-3.72%) | 458.66 / 478.32 (-4.11%) | 906.96 / 953.33 (-4.86%) | 309.99 / 304.98 (+1.64%) |
| 1 | 157.50 / 164.34 (-4.16%) | 92.86 / 97.90 (-5.16%) | 387.45 / 406.04 (-4.58%) | 650.25 / 673.20 (-3.41%) | 195.13 / 193.06 (+1.07%) |

### TPOT, ITL, and E2E latency

| Concurrency | TPOT mean (ms) | token ITL mean (ms) | E2E mean (ms) |
|---:|---:|---:|---:|
| 64 | 45.407 / 46.931 (-3.25%) | 45.739 / 47.270 (-3.24%) | 9029.20 / 9382.64 (-3.77%) |
| 32 | 25.812 / 26.574 (-2.87%) | 26.014 / 26.757 (-2.78%) | 4946.75 / 5137.24 (-3.71%) |
| 16 | 14.560 / 14.733 (-1.17%) | 14.653 / 14.843 (-1.28%) | 2820.19 / 2915.97 (-3.28%) |
| 8 | 8.855 / 8.981 (-1.41%) | 8.908 / 9.039 (-1.45%) | 1723.70 / 1773.66 (-2.82%) |
| 4 | 6.157 / 6.247 (-1.43%) | 6.199 / 6.295 (-1.52%) | 1135.90 / 1162.02 (-2.25%) |
| 2 | 4.826 / 4.844 (-0.36%) | 4.855 / 4.881 (-0.54%) | 825.31 / 838.83 (-1.61%) |
| 1 | 3.925 / 3.926 (-0.04%) | 3.952 / 3.954 (-0.05%) | 655.92 / 662.96 (-1.06%) |

### Comparison with the earlier pool-native campaign

This is a cross-campaign comparison, not a strict incremental A/B. It asks
whether the optimized FlashQLA-versus-Triton margin is larger than in the
earlier two-round campaign.

| Concurrency | TTFT margin, old to current | E2E margin, old to current | Throughput margin, old to current |
|---:|---:|---:|---:|
| 64 | -4.29% to -4.67% | -3.07% to -3.77% | +3.25% to +3.90% |
| 32 | -6.16% to -5.32% | -3.10% to -3.71% | +3.16% to +3.81% |
| 16 | -3.13% to -7.07% | -2.72% to -3.28% | +2.79% to +3.40% |
| 8 | -4.77% to -5.35% | -2.37% to -2.82% | +2.43% to +2.90% |
| 4 | -6.01% to -4.00% | -1.77% to -2.25% | +1.78% to +2.29% |
| 2 | -3.87% to -5.04% | -1.18% to -1.61% | +1.18% to +1.64% |
| 1 | -3.59% to -4.16% | -0.87% to -1.06% | +0.88% to +1.07% |

The E2E margin and throughput margin improved at all seven concurrency levels.
The TTFT margin improved at five of seven levels and regressed at concurrency
32 and 4, so it is more sensitive to run-to-run scheduling noise. The most
robust end-to-end evidence is the directionally consistent E2E and throughput
improvement.

## Reproduction

Run the component profile and strict full-shape matrix from the repository:

```bash
export PYTHONPATH=/root/FlashQLA_prefill_opt_20260820
export CUDA_VISIBLE_DEVICES=0

python3 benchmark/hopper_prefill/profile_prefill_stages.py \
  --lengths 4096,4096 \
  --warmup 50 --repeats 200 \
  --output /tmp/b2_8192_profile.json

python3 benchmark/hopper_prefill/strict_stage1a_full_matrix.py \
  --trace /root/flashqla_prefill_component_opt_20260820/real_shape_trace/gdn_prefill_shapes.jsonl \
  --repeats 30 \
  --output /tmp/stage1a_full_matrix.jsonl

python3 benchmark/hopper_prefill/stage1a_correctness_gates.py \
  > /tmp/stage1a_correctness_gates.json
```

Run the two SGLang GPU-swap rounds:

```bash
cd /root/sglang_flashqla_adapter_0.5.16

ROOT=/root/flashqla_prefill_pool_native_e2e_ab_20260820 \
ROUND=stage1a_round1 FLASH_GPU=0 TRITON_GPU=1 \
FLASH_CPU=46-53 TRITON_CPU=33-40 \
FLASH_CLIENT_CPU=158-165 TRITON_CLIENT_CPU=145-152 \
FLASH_PORT=8400 TRITON_PORT=8401 \
bash ./run_prefill_pool_native_e2e_ab.sh

ROOT=/root/flashqla_prefill_pool_native_e2e_ab_20260820 \
ROUND=stage1a_round2 FLASH_GPU=1 TRITON_GPU=0 \
FLASH_CPU=33-40 TRITON_CPU=46-53 \
FLASH_CLIENT_CPU=145-152 TRITON_CLIENT_CPU=158-165 \
FLASH_PORT=8410 TRITON_PORT=8411 \
bash ./run_prefill_pool_native_e2e_ab.sh
```

The pooled summary and cross-campaign comparison are generated by
`aggregate_stage1a_e2e.py` and `compare_prefill_campaigns.py`. The complete
remote result tree is
`/root/flashqla_prefill_pool_native_e2e_ab_20260820`.

## Conclusion

The accepted optimization is deliberately smaller than the attempted Hopper
specialization: it removes fixed launch/intermediate-output overhead while
retaining one uniform, exact path. It delivers an 11.75% frequency-weighted
component latency reduction and increases the earlier FlashQLA-versus-Triton
end-to-end throughput margin at every measured concurrency. Hopper cluster and
TMA features did not help this FP32-state-dominated kernel under the installed
TileLang 0.1.11 toolchain and target workload.
