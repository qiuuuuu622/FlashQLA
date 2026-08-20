# H100 SGLang pool-native Prefill A/B results

This document records an exploratory end-to-end comparison of FlashQLA
pool-native Prefill against the original SGLang Triton Prefill backend. Decode
used Triton on both sides, so the experiment isolates the Prefill backend as
closely as possible.

## Test environment

| Item | Value |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 |
| GPU count used per round | 2 × H100, one server per GPU |
| Driver | 550.54.15 |
| CUDA reported by PyTorch | 13.0 |
| Model | `/root/models/qwen3.6_BF16` |
| SGLang | 0.5.16 |
| FlashQLA | 0.1.2 + PR #20 and this branch |
| TileLang | 0.1.11 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.12.1 |
| compressed-tensors | 0.17.1 |

The server configuration used TP1, a 32,768-token context, FA3 full attention,
compressed-tensors model loading, `chunked-prefill-size=8192`,
`max-prefill-tokens=16384`, `max-running-requests=64`, and CUDA Graphs enabled.
RadixCache was disabled on both sides so prefix-cache affinity could not mask
the Prefill backend difference.

The only backend difference was:

```text
pool-native: --linear-attn-prefill-backend flashqla --linear-attn-decode-backend triton
baseline:    --linear-attn-prefill-backend triton   --linear-attn-decode-backend triton
```

## Dataset and load generation

| Item | Value |
|---|---:|
| Dataset | `requests_200_seed42_max8k_openai.jsonl` |
| File size | 6,082,527 bytes |
| Requests per backend per concurrency per round | 200 |
| Message count per record | 4–52, mean 12.945 |
| Prompt tokens reported per 200-request run | 1,065,527 |
| Output tokens per request | fixed 128 (`ignore_eos=true`) |
| Completion tokens per 200-request run | 25,600 |
| Concurrency order | 64, 32, 16, 8, 4, 2, 1 |

Every target concurrency was warmed before measurement. Each measured level
used the same 200 records and a synchronization barrier so both servers began
at the same host timestamp.

Two rounds exchanged GPUs and their matching CPU/client affinities:

| Round | pool-native | Triton |
|---|---|---|
| 1 | GPU0 | GPU1 |
| 2 | GPU1 | GPU0 |

The final distributions pool 400 requests per backend and concurrency. Output
throughput is computed as the two rounds' total completion tokens divided by
their total wall time. All 2,800 requests per backend (5,600 total) completed
successfully.

## TTFT and throughput

Cells show `pool-native / Triton (relative change)`. Lower latency is better;
higher throughput is better.

| Concurrency | TTFT mean (ms) | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | Output throughput (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 64 | 3284 / 3432 (-4.29%) | 2656 / 2812 (-5.57%) | 6378 / 6655 (-4.17%) | 9474 / 9824 (-3.56%) | 842.9 / 816.3 (+3.25%) |
| 32 | 1608 / 1714 (-6.16%) | 1402 / 1475 (-4.95%) | 2913 / 3213 (-9.34%) | 4299 / 4496 (-4.39%) | 787.3 / 763.1 (+3.16%) |
| 16 | 989 / 1021 (-3.13%) | 874 / 925 (-5.53%) | 1816 / 1858 (-2.27%) | 2480 / 2571 (-3.53%) | 704.0 / 684.9 (+2.79%) |
| 8 | 601 / 632 (-4.77%) | 540 / 564 (-4.17%) | 1117 / 1168 (-4.41%) | 1704 / 1789 (-4.74%) | 591.6 / 577.6 (+2.43%) |
| 4 | 354 / 377 (-6.01%) | 284 / 303 (-6.31%) | 711 / 758 (-6.15%) | 1089 / 1138 (-4.29%) | 448.3 / 440.5 (+1.78%) |
| 2 | 215 / 224 (-3.87%) | 150 / 156 (-3.72%) | 460 / 480 (-4.10%) | 917 / 955 (-3.98%) | 308.3 / 304.7 (+1.18%) |
| 1 | 159 / 165 (-3.59%) | 94.6 / 98.3 (-3.79%) | 389 / 405 (-3.84%) | 660 / 678 (-2.61%) | 194.5 / 192.8 (+0.88%) |

## TPOT, ITL, and end-to-end latency

| Concurrency | TPOT mean (ms) | Token ITL mean (ms) | E2E mean (ms) | E2E change |
|---:|---:|---:|---:|---:|
| 64 | 45.85 / 46.96 (-2.36%) | 46.15 / 47.26 (-2.36%) | 9107 / 9396 | -3.07% |
| 32 | 26.60 / 27.02 (-1.57%) | 26.78 / 27.21 (-1.56%) | 4986 / 5146 | -3.10% |
| 16 | 14.55 / 14.92 (-2.49%) | 14.66 / 15.00 (-2.27%) | 2836 / 2915 | -2.72% |
| 8 | 8.89 / 8.98 (-1.04%) | 8.95 / 9.04 (-0.97%) | 1730 / 1772 | -2.37% |
| 4 | 6.19 / 6.18 (+0.27%) | 6.24 / 6.22 (+0.29%) | 1141 / 1161 | -1.77% |
| 2 | 4.84 / 4.85 (-0.20%) | 4.87 / 4.87 (-0.14%) | 830 / 840 | -1.18% |
| 1 | 3.93 / 3.93 (+0.03%) | 3.95 / 3.95 (-0.01%) | 658 / 664 | -0.87% |

Token-level ITL P99 was noisy. Pool-native was 18.19% higher at concurrency 16
and 41.20% higher at concurrency 4, while mean ITL, TPOT, E2E, and request
success did not show corresponding regressions. The experiment therefore does
not claim a universal tail-ITL improvement.

## Interpretation

- Mean TTFT improved by 3.13%–6.16% at every measured concurrency.
- Output throughput improved by 2.79%–3.25% at concurrency 16–64 and by
  0.88%–1.78% at concurrency 1–4.
- Mean E2E latency improved at every level, with the largest reductions at
  high concurrency.
- TPOT and ITL improvements at high concurrency are secondary scheduling
  effects because Decode remained Triton on both sides. At low concurrency
  they were effectively unchanged.
- The earlier component benchmark measured approximately 1.548× weighted
  GDN-Prefill speedup. Only a small portion transfers to end-to-end latency
  because full attention, MoE/GEMM, scheduling, and Decode remain unchanged.

These are H100 simulation results for this model and workload. They should not
be directly projected to H20 production without repeating component and
end-to-end measurements on the target hardware.

## Correctness limitation

Component tests passed finite-value, slot-isolation, output-cosine, and
state-cosine gates. A strict state-norm drift threshold of 1% was exceeded in
2 of 5 B1×2048, 256-step seeds, with a maximum observed drift of 1.498%.
Consequently, this end-to-end campaign is exploratory performance evidence,
not a declaration that the numerical gate is resolved.

## Fused Q/K normalization follow-up

The follow-up optimization keeps the same pool-native backend semantics and
replaces the two inference-only Q and K L2Norm calls with one compiled fused
Q/K operation. A strict ABBA component comparison against commit `184d4f9`
covered 393 empirical workload shapes plus 20 boundary shapes. The
frequency-weighted component P50 improved from 0.436164 ms to 0.384896 ms, a
1.13320x speedup or 11.7543% latency reduction. All 413 output/state
comparisons were exact, as were the 256-step recurrent, slot-isolation, scratch
slot, and CUDA Graph gates.

The SGLang follow-up repeated the two-round GPU/CPU-affinity exchange described
above. FlashQLA used the fused Q/K pool-native Prefill path; Triton remained the
Prefill baseline. Both sides continued to use Triton Decode, FA3 full
attention, fixed 128-token output, disabled RadixCache, and otherwise identical
server and workload settings. Each cell is `FlashQLA / Triton (relative
change)`; lower latency and higher throughput are better.

### Follow-up pooled means

| Concurrency | TTFT mean (ms) | TPOT mean (ms) | Token ITL mean (ms) | E2E mean (ms) | Output throughput (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 64 | 3262.47 / 3422.36 (-4.67%) | 45.407 / 46.931 (-3.25%) | 45.739 / 47.270 (-3.24%) | 9029.20 / 9382.64 (-3.77%) | 849.56 / 817.66 (+3.90%) |
| 32 | 1668.67 / 1762.37 (-5.32%) | 25.812 / 26.574 (-2.87%) | 26.014 / 26.757 (-2.78%) | 4946.75 / 5137.24 (-3.71%) | 793.43 / 764.31 (+3.81%) |
| 16 | 971.02 / 1044.92 (-7.07%) | 14.560 / 14.733 (-1.17%) | 14.653 / 14.843 (-1.28%) | 2820.19 / 2915.97 (-3.28%) | 707.97 / 684.67 (+3.40%) |
| 8 | 599.18 / 633.03 (-5.35%) | 8.855 / 8.981 (-1.41%) | 8.908 / 9.039 (-1.45%) | 1723.70 / 1773.66 (-2.82%) | 593.83 / 577.11 (+2.90%) |
| 4 | 353.93 / 368.69 (-4.00%) | 6.157 / 6.247 (-1.43%) | 6.199 / 6.295 (-1.52%) | 1135.90 / 1162.02 (-2.25%) | 450.21 / 440.11 (+2.29%) |
| 2 | 212.37 / 223.65 (-5.04%) | 4.826 / 4.844 (-0.36%) | 4.855 / 4.881 (-0.54%) | 825.31 / 838.83 (-1.61%) | 309.99 / 304.98 (+1.64%) |
| 1 | 157.50 / 164.34 (-4.16%) | 3.925 / 3.926 (-0.04%) | 3.952 / 3.954 (-0.05%) | 655.92 / 662.96 (-1.06%) | 195.13 / 193.06 (+1.07%) |

### Earlier margin to follow-up margin

This cross-campaign table does not replace the strict component A/B. It shows
whether the FlashQLA-versus-Triton end-to-end margin grew after the accepted
optimization.

| Concurrency | TTFT margin, earlier to follow-up | E2E margin, earlier to follow-up | Throughput margin, earlier to follow-up |
|---:|---:|---:|---:|
| 64 | -4.29% to -4.67% | -3.07% to -3.77% | +3.25% to +3.90% |
| 32 | -6.16% to -5.32% | -3.10% to -3.71% | +3.16% to +3.81% |
| 16 | -3.13% to -7.07% | -2.72% to -3.28% | +2.79% to +3.40% |
| 8 | -4.77% to -5.35% | -2.37% to -2.82% | +2.43% to +2.90% |
| 4 | -6.01% to -4.00% | -1.77% to -2.25% | +1.78% to +2.29% |
| 2 | -3.87% to -5.04% | -1.18% to -1.61% | +1.18% to +1.64% |
| 1 | -3.59% to -4.16% | -0.87% to -1.06% | +0.88% to +1.07% |

The follow-up E2E and output-throughput margins improved at all seven
concurrency levels. The TTFT margin improved at five of seven levels and was
smaller at concurrency 32 and 4, so it is more sensitive to cross-campaign
scheduling noise. Full percentile tables, component profiling, rejected Hopper
experiments, commands, and raw-result locations are recorded in
[`hopper_prefill_optimization_h100.md`](hopper_prefill_optimization_h100.md).
