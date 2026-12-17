# actual-server: the managed-engine contract

`actual-server` is the fork's llama-server. The Actual client
runs it as a managed child process and passes every inference request to it
unchanged, so everything model-facing lives here: templates, sampling,
grammar, tool parsing, reasoning, prompt caching, speculative decoding,
response storage and chaining. Any manager process can drive it the same
way; the Actual client is one.

There is no embedded (in-process) mode: the batcher and session FFI
(`aci-batcher.*`, `include/aci-chat.h`) were removed.

## Launch

The daemon passes deployment facts and the model's sidecar files:

```
actual-server -m MODEL [--mmproj F] [--mtp-draft F] [--dspark-draft F]
  --host 127.0.0.1 --port P --alias ID --parent-pid DAEMON_PID -ngl auto -np N --kv-unified
  --fit on --fit-strict on --fit-target MiB --fit-host-target MiB --fit-ctx 2048
  --cache-ram MiB [--no-cache-idle-slots] --ctx-checkpoints 0 [--rpc HOST:PORT,...]
  --no-media-remote-fetch --metrics --no-webui
```

with the per-spawn API key in `LLAMA_API_KEY`. Fork flags:

| flag | meaning |
|---|---|
| `--fit-strict on` | refuse to load when `--fit` cannot find a safe configuration (never overcommit the host) |
| `--fit-host-target MiB` | host memory the fit must leave free (unified memory, CPU buffers) |
| `--mtp-draft FILE` | sidecar MTP drafter (n_max 4, n_min 0) |
| `--dspark-draft FILE` | DSpark/DFlash block drafter, qualified against the target at startup (plain DFlash first; DSpark needs a local CUDA device); the load is retried without it on failure |
| `--spec-auto on\|off` | use an embedded MTP head when the model has one and no speculative config is given (default on) |
| `--no-media-remote-fetch` | never fetch image/audio URLs from requests |
| `--parent-pid PID` | exit as soon as process PID exits (every mode, including `--rpc-serve`), so a crashed or SIGKILLed daemon never leaves the engine holding model memory |
| `--responses-store-mib N` | size of the bounded `/v1/responses` store (default 64; 0 disables storing and chaining) |
| `--rpc-serve PORT` (`--rpc-serve-cache-dir DIR`) | run as a ggml RPC worker for a cluster leader instead of serving HTTP |
| `--rpc-topology hub\|ring` | RPC topology (ring only in builds with `ACI_RPC_RING`) |

## Readback

- `GET /health`: 503 while loading, 200 when ready (public).
- `GET /props`: `modalities` and the `aci` object: `context_length`,
  `total_slots`, `supports_reasoning`, `reasoning_capabilities`,
  `speculative_mode` (`dspark` | `dflash` | `mtp` | `none`), `dspark_status`,
  `decision_model`.
- `GET /metrics` (with `--metrics`): the upstream gauges plus
  `llamacpp:prompt_cache_*` and `llamacpp:kv_*` accounting.
- Every final response and final stream chunk carries `timings` (prompt and
  decode counts and durations, draft acceptance), so a managing daemon reads
  engine phases without changing requests.

## Routes the daemon relies on

`/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with
`previous_response_id` and `store`, backed by a bounded in-memory store:
1024 entries, 64 MiB, 1 h idle TTL; `background: true` is refused with 400), `/v1/responses/compact`,
`/v1/responses/input_tokens`, `/v1/messages`, `/v1/messages/count_tokens`,
`/v1/chat/completions/input_tokens`, `/tokenize`, `/detokenize`.

## Laya decision models

A GGUF with `general.architecture = laya` is served without a llama model
load (`actual-laya.*`, `aci_server_run_laya`).

## Code map

- `actual-policy.*`: speculative policy (MTP auto rule, sidecar MTP, DSpark /
  DFlash qualification), RPC registration, speculative-mode reporting.
- `actual-engine.*`: startup wiring, the `/props` `aci` object, `/metrics` lines.
- `actual-http.*`: `/v1/responses/compact` and the laya serving mode.
- `actual-parent.*`: the `--parent-pid` watcher (getppid polling on POSIX, a process handle on Windows).
- `actual-responses.*`: the response store, `previous_response_id` /
  `item_reference` / `compaction` expansion.
- `actual-glibc-compat.c`: with `-DACI_PORTABLE_LINUX=ON` (static Linux builds),
  the shim plus static libstdc++/libgcc that let a binary built on a newer
  distro run on glibc 2.35 (Ubuntu 22.04).
- Tests: `tests/test-actual-policy.cpp`, `tests/test-actual-responses.cpp`,
  `tests/test-actual-server-dspark.cpp`, `tests/test-actual-server-laya.cpp`.
