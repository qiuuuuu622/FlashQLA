# SGLang backend integration

This branch provides FlashQLA kernels for both phases of SGLang GDN linear
attention:

- pool-native chunked Prefill through
  `chunk_gated_delta_rule_pool_inference`;
- paged Decode through `recurrent_gated_delta_rule_update`;
- packed paged Decode through `recurrent_gated_delta_rule_packed_update`.

The Prefill and Decode backends are independently selectable. The pool-native
Prefill path reads SGLang's FP32 V-major state pool directly and updates selected
slots in place. It deliberately does not use Auto-CP and avoids the dense state
gather, transpose, contiguous copy, and `index_copy_` adapter path.

## Requirements

The validated environment uses:

- NVIDIA Hopper (SM90), tested on H100;
- CUDA 13.0 through PyTorch 2.11;
- SGLang 0.5.16;
- TileLang 0.1.11.

Install this branch in the Python environment used to launch SGLang:

```bash
python3 -m pip install -e /path/to/FlashQLA
```

Verify that both serving entry points are visible:

```bash
python3 - <<'PY'
from flash_qla import (
    chunk_gated_delta_rule_pool_inference,
    recurrent_gated_delta_rule_packed_update,
    recurrent_gated_delta_rule_update,
)

print(chunk_gated_delta_rule_pool_inference)
print(recurrent_gated_delta_rule_update)
print(recurrent_gated_delta_rule_packed_update)
PY
```

## Connect the kernels to SGLang

SGLang selects a linear-attention implementation through
`GDNKernelDispatcher`. The `flashqla` backend class must map the dispatcher
methods as follows:

| SGLang method | FlashQLA entry point |
|---|---|
| `extend()` | `chunk_gated_delta_rule_pool_inference` |
| `decode()` | `recurrent_gated_delta_rule_update` |
| `packed_decode()` | `recurrent_gated_delta_rule_packed_update` |

For SGLang 0.5.16, update
`sglang/srt/layers/attention/linear/kernels/gdn_flashqla.py`. Import the
pool-native function in `FlashQLAGDNKernel.__init__`:

```python
from flash_qla.ops.gated_delta_rule.chunk import (
    chunk_gated_delta_rule_pool_inference,
)

self._pool_prefill_fn = chunk_gated_delta_rule_pool_inference
```

The `extend()` implementation should pass SGLang's state pool and slot indices
directly:

```python
def extend(
    self,
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    **kwargs,
):
    output = self._pool_prefill_fn(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=kwargs.get("scale"),
        initial_state_source=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=query_start_loc,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )
    return output, None, None
```

Do not gather `ssm_states[cache_indices]` or write the result back with
`index_copy_`; doing so selects the old dense adapter and removes much of the
pool-native benefit. Negative cache indices are CUDA Graph padding lanes and
must not modify the state pool.

The Decode adapter should call the paged functions with
`initial_state_source=ssm_states` and
`initial_state_indices=cache_indices`. Packed Decode additionally consumes the
packed `mixed_qkv` projection directly.

## Select Prefill and Decode independently

Use SGLang's two independent command-line options:

```text
--linear-attn-prefill-backend <triton|flashqla>
--linear-attn-decode-backend <triton|flashqla>
```

The supported experiment matrix is:

| Prefill | Decode | Arguments |
|---|---|---|
| Triton | Triton | `--linear-attn-prefill-backend triton --linear-attn-decode-backend triton` |
| FlashQLA pool-native | Triton | `--linear-attn-prefill-backend flashqla --linear-attn-decode-backend triton` |
| Triton | FlashQLA paged | `--linear-attn-prefill-backend triton --linear-attn-decode-backend flashqla` |
| FlashQLA pool-native | FlashQLA paged | `--linear-attn-prefill-backend flashqla --linear-attn-decode-backend flashqla` |

Example standalone launch:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path /path/to/model \
  --served-model-name model \
  --host 127.0.0.1 \
  --port 8400 \
  --tp-size 1 \
  --context-length 32768 \
  --prefill-attention-backend fa3 \
  --linear-attn-prefill-backend flashqla \
  --linear-attn-decode-backend flashqla \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 16384 \
  --max-running-requests 64 \
  --trust-remote-code
```

To measure only the pool-native Prefill change, keep Decode on Triton. To
measure only the FlashQLA Decode change, keep Prefill on Triton.

## Correctness and deployment notes

- The state pool layout is `[num_slots, H_v, V, K]`, with FP32 recurrent state.
- `cache_indices` is an `int32` device tensor in the validated SGLang path.
- Warm every production batch/sequence regime before timing so TileLang JIT
  compilation is excluded.
- Validate eager execution and CUDA Graph replay, negative padding indices,
  untouched slots, and multi-step recurrent state before deployment.
- Component testing found stable output agreement, but a strict 1% state-norm
  drift gate was exceeded in 2 of 5 B1×2048, 256-step seeds (maximum 1.498%).
  Treat the current branch as experimental until that numerical tail is
  resolved or an application-level tolerance is justified.
