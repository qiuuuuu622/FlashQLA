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
