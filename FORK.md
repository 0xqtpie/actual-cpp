# How this tree differs from upstream llama.cpp

This file lists every way this tree differs from upstream llama.cpp. Each file that exists only here, differs from
upstream, or is an upstream file missing here belongs to exactly one entry below. `scripts/check-fork-manifest.sh`
enforces that in CI: a file no entry claims, a pattern that matches nothing, or a file claimed twice fails the check.

Upstream base: `ce045362e1b7d8ee0302c3f39da47a4e481c9e09`

The base is the upstream commit of the last sync. The check verifies it instead of trusting it (see the head of
`scripts/check_fork_manifest.py`); update the line when upstream is merged.

## Classes

| Class | Meaning |
|---|---|
| SPEED | Meant to be faster than upstream on the hardware named. The entry names the test that pins the route and quotes a measurement only if one is in this tree. |
| FEATURE | Something the Actual client uses that upstream lacks. The entry names the flag, endpoint or field. |
| FIX | A bug fix or hardening that upstream lacks. The entry says whether it should be offered upstream. |
| INFRA | CI, documents, tests and tooling that exist to serve the entries above. |
| UNJUSTIFIED | No reason could be established. A candidate for deletion or for restoring upstream's file. |

Reading the entries:

- "Measurement in tree: none" means no number comparing the path with upstream is checked in. It does not mean the
  path is slow. Measurements with their conditions are published in
  [In Search of Perfection](https://actual.inc/blog/in-search-of-perfection); they are not repeated here.
- "Client" says whether the Actual client passes the flag or reads the field. It was checked by searching the
  client's source.
- Several source files carry hunks of more than one entry. Such a file is listed under the entry that owns most of
  it, or under a "shared files" entry, and the text says what else it carries.
- Paths are patterns: `*` matches within one path segment, `**` across segments, and a trailing `/` a directory.

## CUDA

### `cuda-q4k-int8-gemm`: int8 Q4_K prefill GEMM

- Class: SPEED
- Hardware: DGX Spark (GB10) and RTX Blackwell (sm_120), one CUDA device.
- Switch: `GGML_CUDA_Q4K_SOA=0` turns it off. `GGML_CUDA_Q4K_SOA_MIN_NE11` and `GGML_CUDA_Q4K_SOA_MIN_SLICE` move
  its thresholds.
- Tests: `test-backend-ops-cuda-q4ksoa`, `-uncapped`, `-min-slice-text`, `-cuda-pf`, `-cuda-pf-q4k-off`.
- Measurement in tree: none. A code comment cites a report that is not in the tree.

An int8 tensor-core GEMM that reads Q4_K weights in place from the GGUF bytes, with a fused gate/up + SwiGLU arm
for FFN blocks. On sm_120 it takes batches of whole 2048-token slices only. `-DGGML_CUDA_Q4K_GEMM_PLANT=1` (and
`GGML_CUDA_SOA_GEMM_PLANT` for the Q8_0 GEMM) builds a deliberately wrong kernel that the tests must catch.

```paths
ggml/src/ggml-cuda/mmq-q4k-gemm.cu
ggml/src/ggml-cuda/mmq-q4k-gemm.cuh
```

### `cuda-q8-soa`: Q8_0 structure-of-arrays layout and int8 GEMM

- Class: SPEED
- Hardware: DGX Spark (GB10) and RTX Blackwell (sm_120), one CUDA device.
- Switch: `GGML_CUDA_Q8_0_SOA=0`. `GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11` and `_MAX_NE11` move the GEMM's batch range.
- Tests: `test-backend-ops-cuda-q8soa`, `-q8soa-off`, `-q8soa-min-ne11`, `test-cuda-weight-lifecycle`.
- Measurement in tree: the one-time repack cost only (docs/build.md: about 0.4 s for a 27B Q8_0 model on GB10,
  about 0.24 s on an RTX PRO 6000). No number against upstream.

Each contiguous Q8_0 weight is repacked in place on first use into int8 values followed by the row's scales. The
decode kernels, MMQ, the few-row kernel and GET_ROWS read that layout, and an int8 GEMM takes prefill batches.
`getrows.cu` also carries a guard that skips out-of-range row indices.

```paths
ggml/src/ggml-cuda/mmq-soa-gemm.cu
ggml/src/ggml-cuda/mmq-soa-gemm.cuh
ggml/src/ggml-cuda/soa.cuh
ggml/src/ggml-cuda/graph.cuh
ggml/src/ggml-cuda/getrows.cu
ggml/src/ggml-cuda/getrows.cuh
ggml/src/ggml-cuda/mmq-config.cuh
ggml/src/ggml-cuda/vendors/hip.h
ggml/src/ggml-cuda/vendors/musa.h
tests/test-cuda-weight-lifecycle.cpp
```

### `cuda-kqf16`: fused Q4_K/Q6_K f16 GEMM

- Class: SPEED
- Hardware: DGX Spark (GB10) and RTX Blackwell (sm_120).
- Switch: `GGML_CUDA_Q4K_F16_FUSED=0`. `GGML_CUDA_KQF16_Q6K_MIN_NE11` moves the Q6_K threshold.
- Tests: `test-backend-ops-cuda-kqf16`, `-kqf16-off`, `-cuda-q6k`.
- Measurement in tree: a code comment in `kqf16.cu` gives the GB10 Q6_K crossover against MMQ (`ffn_down` 33% less
  time at 256 tokens, 39% less at 512). It compares with this tree's MMQ, not with upstream, and cites a report
  that is not in the tree.

Decodes K-quant weights inside an f16 tensor-core GEMM. It replaces dequantize + cuBLAS on sm_120 and MMQ on GB10
for batches of 2048 tokens or more.

```paths
ggml/src/ggml-cuda/kqf16.cu
ggml/src/ggml-cuda/kqf16.cuh
ggml/src/ggml-cuda/kqf16-mm.cuh
```

### `cuda-gemm-ring`: mbarrier ring main loop for the two int8 GEMMs

- Class: SPEED
- Hardware: DGX Spark (GB10) and RTX Blackwell (sm_120); needs an sm_90 or newer image.
- Switch: `GGML_CUDA_GEMM_RING=0`. `GGML_CUDA_RING_DEBUG_STALL=1` is for tests.
- Tests: `test-cuda-gemm-ring-gate` (thresholds, no GPU needed), `test-backend-ops-cuda-gemm-ring-stall`.
- Measurement in tree: a comment in `gemm-ring-gate.h`: on an RTX PRO 6000 the ring was 7.5% to 9.8% faster than
  the barrier loop for the Q8_0 GEMM and 19% to 21% faster for the Q4_K GEMM, weighted over 256 to 2048 tokens.
  That compares the two loops of this tree's GEMMs.

Replaces the per-stage CTA barrier of `cuda-q4k-int8-gemm` and `cuda-q8-soa` with an mbarrier ring. Outputs are
bitwise identical.

```paths
ggml/src/ggml-cuda/gemm-ring-gate.h
tests/test-cuda-gemm-ring-gate.cpp
```

### `cuda-few-row`: few-row multiply, this tree's version

- Class: SPEED
- Hardware: on by default on DGX Spark (GB10) only.
- Switch: `GGML_CUDA_MMQ_FEW=0` (off), `upstream` (upstream's ranges), `all` (tests).
- Tests: `test-backend-ops-cuda-mmq-few`, `-all`, `-upstream`, `-off`.
- Measurement in tree: none. docs/build.md says it was measured faster than MMVQ and MMQ on GB10 without a number.

Upstream has a few-row multiply as well. This tree's file adds a fourth column group (32 rows instead of 24), a
reader for the Q8_0 SoA layout, a quantized input shared per context and a route table. It lacks what upstream's
has gained since: the NVFP4, F8_E4M3 and BF16 variants, the tall-matrix launch and the HIP path. That is a loss
against upstream on those cases. On GPUs other than GB10 the default keeps MMVQ and MMQ for plain mat-muls, but
routes the expert mat-muls of MoE models (`MUL_MAT_ID`) to this kernel above the MMVQ batch limit.

```paths
ggml/src/ggml-cuda/mmq-few.cu
ggml/src/ggml-cuda/mmq-few.cuh
```

### `cuda-flash-attn`: flash attention over long and shared caches

- Class: SPEED
- Hardware: masked-chunk skip on every GPU that runs the tensor-core kernel; block alignment and unpadded GQA
  tiles on DGX Spark (GB10) only.
- Switch: `GGML_CUDA_FA_SKIP_MASKED=0`, `GGML_CUDA_FA_ALIGN_BLOCKS=0`, `GGML_CUDA_FA_GQA_NOPAD=0`.
  Reading each sequence's stream by index (see `kv-streams`) has no switch.
- Tests: `test-cuda-fattn-skip`, `test-cuda-fattn-align`, the `gqa_nopad` and `kv_streams` cases of
  `test-backend-ops`.
- Measurement in tree: for block alignment only, in docs/build.md: with 24 starting points a launch over a
  64k-cell cache takes four times as long as with 3.

The kernel skips 256-cell chunks of the KV cache that the mask hides from a whole query tile, aligns Stream-K
blocks to output tiles on GB10, and reads K/V of several sequences through a stream index. The files also carry
one fix: the mask scan no longer reads past the mask for a last, partial query tile.

```paths
ggml/src/ggml-cuda/fattn.cu
ggml/src/ggml-cuda/fattn.cuh
ggml/src/ggml-cuda/fattn-common.cuh
ggml/src/ggml-cuda/fattn-mma-f16.cuh
ggml/src/ggml-cuda/fattn-tile.cuh
ggml/src/ggml-cuda/fattn-vec.cuh
tests/test-cuda-fattn-skip.cpp
tests/test-cuda-fattn-align.cpp
```

### `cuda-prefill-fusions`: prefill graph fusions

- Class: SPEED
- Hardware: RTX Blackwell (sm_120) and DGX Spark (GB10); which fusion runs where is in
  docs/development/cuda-qwen-prefill.md.
- Switch: `GGML_CUDA_DISABLE_FUSION=1` (upstream's switch for every fusion), `GGML_CUDA_MMQ_XIMAGE=0`,
  and the switches of the GEMMs above.
- Tests: `test-backend-ops-cuda-pf*`, `-cuda-rms-silu`; each case checks a per-fusion counter.
- Measurement in tree: none.

Shared f16 or int8 activation conversion between matmuls, norms and SwiGLU written in the next GEMM's input
format, `RMS_NORM * w * silu(projection)` as one kernel, a transposed-source concat, and the fused norm and
softplus kernels around gated delta net layers. `lfm-base.cpp` and `mamba-base.cpp` reshape their convolution
state to two dimensions so that one of these fusions matches. `fusion.cu` also carries arms of the GEMM entries
and upstream's gated-delta-net fusions, unchanged. Two things in it were not explained by anything in the tree:
`norm.cu` picks a specialised kernel when the row has exactly 5120 columns, and on sm_120 a second
ADD + RMS_NORM + MUL fusion shadows the first on prefill without writing the shared activation images.

```paths
ggml/src/ggml-cuda/fusion.cu
ggml/src/ggml-cuda/fusion.cuh
ggml/src/ggml-cuda/mm-f16.cuh
ggml/src/ggml-cuda/norm.cu
ggml/src/ggml-cuda/norm.cuh
ggml/src/ggml-cuda/unary.cu
ggml/src/ggml-cuda/unary.cuh
ggml/src/ggml-cuda/quantize.cu
ggml/src/ggml-cuda/quantize.cuh
ggml/src/ggml-cuda/concat.cu
ggml/src/ggml-cuda/template-instances/*
src/models/lfm-base.cpp
src/models/mamba-base.cpp
docs/development/cuda-qwen-prefill.md
```

### `cuda-shared`: CUDA files shared by the entries above

- Class: SPEED
- Hardware: as the entries above; some hunks apply to every NVIDIA GPU.
- Switch: none of their own.
- Tests: the `test-backend-ops` variants of the entries above.
- Measurement in tree: none.

Routing, counters, caches and test hooks for the CUDA entries above live in these files. They also carry changes
that have no switch and no measurement in the tree, and that are therefore the weakest part of this section:

- one Q8_1 activation quantization shared by several MMQ or MMVQ matmuls of the same input (every NVIDIA GPU);
- sm_120 micro-paths for Q8_0 MMQ (paired scale loads, int4 tile loads, narrow tiles) and Q4_K scale word loads;
- on sm_120, K-quant weights of 2048 or more rows leave MMQ, and dequantize + cuBLAS accumulates in f32;
- a wider Q4_K/Q6_K dequantize kernel (`convert.cu`);
- a Q4_K mat-vec pair kernel that runs only for sm_120 and an input of exactly 5 rows (`mmvq.cu`);
- a GB10 prefetch in MMVQ;
- `ggml_dsv4_hc_post_gated` (`dsv4-hc.cu`), used by the qwen4exp graph.

`common.cuh` adds only the alias `GGML_CUDA_CC_DGX_SPARK` for `GGML_CUDA_CC_GB10`; both names are in use.
`ggml-cuda.cu` also has one fix (ROLL requires a contiguous source) and an unused include.

```paths
ggml/src/ggml-cuda/ggml-cuda.cu
ggml/src/ggml-cuda/common.cuh
ggml/src/ggml-cuda/common-context.cuh
ggml/src/ggml-cuda/mm.cu
ggml/src/ggml-cuda/mm.cuh
ggml/src/ggml-cuda/mmq.cu
ggml/src/ggml-cuda/mmq.cuh
ggml/src/ggml-cuda/mmq-load-tiles.cuh
ggml/src/ggml-cuda/mmq-vec-dot.cuh
ggml/src/ggml-cuda/mmvq.cu
ggml/src/ggml-cuda/mmvq.cuh
ggml/src/ggml-cuda/vecdotq.cuh
ggml/src/ggml-cuda/convert.cu
ggml/src/ggml-cuda/dsv4-hc.cu
```

## Metal

### `metal-few-row-wide`: few-row multiply up to 64 rows

- Class: SPEED
- Hardware: Apple GPUs without the tensor API (M1 to M4).
- Switch: `GGML_METAL_MMA_ROWS_MAX=16` restores upstream's limit; `GGML_METAL_FEWROW_MMA=0` turns the kernels off.
- Tests: `test-metal-mma-rows-32`, `test-metal-mma-rows-64`.
- Measurement in tree: none.

Upstream's few-row MMA kernels stop at 16 rows. Here they take Q4_K, Q6_K and Q8_0 matmuls of 17 to 64 rows
(parallel decode at 17 to 64 slots), except for the widest Q6_K and Q8_0 weights.

```paths
tests/test-metal-mma-rows.cpp
```

### `metal-tensor-gemm`: tensor-API GEMM for Q4_K, Q6_K and Q8_0

- Class: SPEED
- Hardware: Apple GPUs with the Metal 4 tensor API (M5 class), after an on-device self-test.
- Switch: `GGML_METAL_Q4K_TENSOR=0`, `GGML_METAL_Q8_0_TENSOR=0`; `GGML_METAL_Q4KT_EXACT=1` and
  `GGML_METAL_Q4KT_MIN_NE11` change its numerics and batch range.
- Tests: `test-backend-ops-metal-q4kt`, `-q8t`, `-kq-off`, `-kq-exact`, `-kq-min64`, `-metallib-tensor`.
- Measurement in tree: none.

A tensor-op GEMM with f16 activations for matmuls of 17 or more rows, enabled per weight type once it reproduces
`kernel_mul_mm` bit for bit on the device. `rpc-server.cpp` keeps it off for RPC workers unless the variables are
set, because clients on other platforms do not ask for its larger allocation sizes.

```paths
ggml/src/ggml-metal/kernels/mul_mm_q4kt.metal
tools/rpc/rpc-server.cpp
```

### `metal-q8-int8-gemm`: int8 Q8_0 GEMM, opt-in

- Class: SPEED
- Hardware: Apple GPUs with the tensor API. Off by default.
- Switch: `GGML_METAL_Q8_0_INT8=1` turns it on; `GGML_METAL_Q8_0_INT8_GLU=0` turns off its fused FFN step.
- Tests: `test-backend-ops-metal-q8i` sets the variable and runs the GEMM and fused-FFN cases. On a GPU without
  the tensor API those cases report "not supported".
- Measurement in tree: none. docs/build.md says it is faster and less accurate.

Q8_0 weights against int8-quantized activations. It has no default route and no measurement in the tree.

```paths
ggml/src/ggml-metal/kernels/mul_mm_q8i.metal
```

### `metal-flash-attn`: flash attention block map and row-list read

- Class: SPEED
- Hardware: the partial-tile block map on every Apple GPU; the row-list K/V read by default on the M3 Ultra only
  (head size 256, f16 K/V, long caches).
- Switch: `GGML_METAL_FA_BLK_PART=0`, `GGML_METAL_FA_VEC_ROW_LIST=0|1`.
- Tests: `test-metal-fa-partial`, `test-metal-fa-vec-row-list`.
- Measurement in tree: none with a number. A comment says that on an M3 Ultra the strided read's time per row
  doubles once the K rows of one head span more than about 130 MB.

The block map scans the rows present in a last, partial query tile, so blocks hidden from all of them are skipped.
The one-row kernels can read K/V through a row list.

```paths
ggml/src/ggml-metal/kernels/fa_aux.metal
ggml/src/ggml-metal/kernels/fa_vec_common.metal
tests/test-metal-fa-partial.cpp
tests/test-metal-fa-vec-row-list.cpp
```

### `metal-kernels-misc`: gated delta net, convolution, norm and tile kernels

- Class: SPEED
- Hardware: every Apple GPU.
- Switch: `GGML_METAL_GDN_RB=0`, `GGML_METAL_CONV_CAT=0`, `GGML_METAL_CPY4=0`. The convolution
  channel packing, the fused ADD + RMS_NORM and the static-K tile have no switch.
- Tests: the head-size-128 gated-delta-net cases and the `add_rms_norm` cases of `test-backend-ops`. No counter
  shows that the concat or copy kernels ran.
- Measurement in tree: none.

A row-blocked gated delta net kernel for head size 128, a time-major concat and convolution for prefill, a
four-wide f32 copy, 32 convolution channels per threadgroup, a fused ADD + RMS_NORM (+ MUL), and a static-K tile
in the tensor matmul.

```paths
ggml/src/ggml-metal/kernels/gated_delta_net.metal
ggml/src/ggml-metal/kernels/ssm.metal
ggml/src/ggml-metal/kernels/norm.metal
ggml/src/ggml-metal/kernels/quantize.metal
ggml/src/ggml-metal/kernels/mul_mm_tensor.metal
```

### `metal-reliability`: recovery, copy ordering and free-memory reporting

- Class: FIX
- Offer upstream: yes, all three.
- Switch: none. `GGML_METAL_TEST_FAIL_CMDBUF` injects a failure for the recovery test. `GGML_METAL_PROF=<path>`, in
  the same file, writes per-op GPU times (docs/build.md); it has no test.
- Tests: `test-metal-recover`, `test-metal-cpy-async`, `test-server-mem-guard`.

After a failed command buffer the backend fails the next graph once and recovers, instead of failing every graph
until it is recreated. An asynchronous copy no longer waits on an event queued behind its own work, which the
driver ended with a GPU timeout after about 5 s. The free memory Metal reports is capped at what the system has
available.

```paths
ggml/src/ggml-apple-memory.h
ggml/src/ggml-metal/ggml-metal-context.m
tests/test-metal-recover.cpp
tests/test-metal-cpy-async.cpp
```

### `metal-shared`: Metal files shared by the entries above

- Class: SPEED
- Hardware: as the entries above.
- Switch: none of their own.
- Tests: those of the entries above.
- Measurement in tree: none.

Route selection, self-tests, pipelines and counters of the Metal entries. `ggml-metal-device.m` also rejects the
K/V stream index and the gated HC post op (see `kv-streams`), so both run on the CPU for Metal builds.
`ggml-metal-device.cpp` includes one header twice.

```paths
ggml/src/ggml-metal/CMakeLists.txt
ggml/src/ggml-metal/ggml-metal-common.cpp
ggml/src/ggml-metal/ggml-metal-common.h
ggml/src/ggml-metal/ggml-metal-device.cpp
ggml/src/ggml-metal/ggml-metal-device.h
ggml/src/ggml-metal/ggml-metal-device.m
ggml/src/ggml-metal/ggml-metal-impl.h
ggml/src/ggml-metal/ggml-metal-ops.cpp
ggml/src/ggml-metal/ggml-metal-ops.h
ggml/src/ggml-metal/ggml-metal.cpp
```

## Context, KV cache and sampling

### `kv-streams`: sequences in scattered slots share one batch

- Class: SPEED
- Hardware: CPU and CUDA. Other backends report the input as unsupported.
- Switch: none.
- Tests: `test-scattered-seq` (through `test-llama-archs`), `test-batch-alloc`, the `kv_streams` cases of
  `test-backend-ops`.
- Measurement in tree: none.

Flash attention takes an index that picks each sequence's K/V stream
(`ggml_flash_attn_ext_set_kv_streams`), so sequences that do not sit in consecutive slots are decoded in one
batch. `split_equal` is rewritten for it and returns an error instead of aborting when the kept tail does not fit.
The ggml files in this entry also carry `ggml_dsv4_hc_post_gated` and a broadcasting `ggml_get_rows`; the ten
other backends' diffs only reject those inputs. No CI job builds the
OpenVINO backend, so its rejection has not been compiled here.

```paths
ggml/include/ggml.h
ggml/src/ggml.c
ggml/src/ggml-backend.cpp
ggml/src/ggml-cpu/ops.cpp
ggml/src/ggml-cpu/spacemit/ime.cpp
ggml/src/ggml-cann/ggml-cann.cpp
ggml/src/ggml-et/ggml-et.cpp
ggml/src/ggml-hexagon/htp-kparams.cpp
ggml/src/ggml-opencl/ggml-opencl.cpp
ggml/src/ggml-openvino/ggml-openvino.cpp
ggml/src/ggml-sycl/ggml-sycl.cpp
ggml/src/ggml-virtgpu/ggml-backend-device.cpp
ggml/src/ggml-vulkan/ggml-vulkan.cpp
ggml/src/ggml-webgpu/ggml-webgpu.cpp
ggml/src/ggml-zdnn/fattn.cpp
src/llama-batch.cpp
src/llama-batch.h
src/llama-graph.cpp
src/llama-graph.h
tests/test-batch-alloc.cpp
tests/test-llama-archs.cpp
```

### `kv-seq-blocks`: per-sequence blocks in a shared KV cache

- Class: SPEED
- Hardware: where flash attention skips masked chunks: the CUDA tensor-core kernel and the Metal kernels.
- Switch: `LLAMA_KV_SEQ_EXTENT=0`.
- Tests: `test-kv-seq-blocks`.
- Measurement in tree: none.

In a cache shared by several sequences (`--kv-unified`) each sequence fills its own blocks of 256 cells, so the
flash-attention kernels can skip the other sequences' chunks. `llama-kv-cache.cpp` also carries the threaded mask
fill (`kq-mask-threads`), the stream index (`kv-streams`) and the occupancy counters (`kv-occupancy`).

```paths
src/llama-kv-cache.cpp
src/llama-kv-cache.h
src/llama-kv-cells.h
tests/test-kv-seq-blocks.cpp
```

### `kq-mask-threads`: threaded attention mask fill

- Class: SPEED
- Hardware: any; applies to masks of 4M cells or more.
- Switch: `LLAMA_KQ_MASK_THREADS=1`.
- Tests: `test-kq-mask-parallel`.
- Measurement in tree: none.

The attention mask of a large batch is filled on up to 8 threads. The code is in `src/llama-kv-cache.cpp`
(listed under `kv-seq-blocks`).

```paths
tests/test-kq-mask-parallel.cpp
```

### `kv-occupancy`: KV occupancy and context accessors

- Class: FEATURE
- Client-facing: KV occupancy in the server's `/metrics` (`llamacpp:kv_*`), which the client reads.
- Switch: none.
- Tests: `test-kv-occupancy`.

`llama_get_kv_occupancy` and its implementation in every KV cache and memory type, a pinned host buffer type for
state copies, and the hooks that tell a cache whether flash attention is on.

```paths
src/llama-ext.h
src/llama-context.cpp
src/llama-context.h
src/llama-memory.h
src/llama-memory-hybrid.cpp
src/llama-memory-hybrid.h
src/llama-memory-hybrid-iswa.cpp
src/llama-memory-hybrid-iswa.h
src/llama-memory-recurrent.cpp
src/llama-memory-recurrent.h
src/llama-kv-cache-dsa.cpp
src/llama-kv-cache-dsa.h
src/llama-kv-cache-dsa-iswa.cpp
src/llama-kv-cache-dsa-iswa.h
src/llama-kv-cache-dsv4.cpp
src/llama-kv-cache-dsv4.h
src/llama-kv-cache-iswa.cpp
src/llama-kv-cache-iswa.h
src/llama-kv-cache-msa.cpp
src/llama-kv-cache-msa.h
tests/test-kv-occupancy.cpp
```

### `parallel-sampling`: sampling across slots in parallel

- Class: SPEED
- Hardware: any; applies to the server with several busy slots.
- Switch: none.
- Tests: `test-sampler-multi`, on the small model `test-llama-archs` generates.
- Measurement in tree: none.

All slots of a decode step are sampled on worker threads and return the same tokens as the serial path.

```paths
common/sampling.cpp
common/sampling.h
tests/test-sampler-multi.cpp
```

### `ssm-beta-alpha-concat`: joined beta/alpha projection for Qwen 3.5 class models

- Class: SPEED
- Hardware: CPU and CUDA, single-token steps.
- Switch: `LLAMA_SSM_AB_SEPARATE=1`.
- Tests: `test-ssm-beta-alpha-cat`, `test-ssm-beta-alpha-cat-model`.
- Measurement in tree: none.

The two small projections of a gated delta net layer are concatenated at load time and run as one matmul. The
model saver skips the derived tensor. `qwen4exp.cpp` also switches to the gated HC post op, and `llama-model.cpp`
maps the `laya` architecture name (see `laya`).

```paths
src/llama-model.cpp
src/llama-model.h
src/llama-model-saver.cpp
src/models/delta-net-base.cpp
src/models/models.h
src/models/qwen35.cpp
src/models/qwen35moe.cpp
src/models/qwen4exp.cpp
tests/test-ssm-beta-alpha-cat.cpp
```

## Server and client contract

### `engine-contract`: the managed-engine interface of actual-server

- Class: FEATURE
- Client-facing: `--parent-pid`, `--rpc-serve` and `--rpc-serve-cache-dir`, the `aci` object in `/props`, the
  extra `/metrics` lines, and the `actual-server` binary with `-DACI_PORTABLE_LINUX=ON`. The client passes or
  reads each of them.
- Switch: none.
- Tests: `test-actual-policy` covers the `/props` and `/metrics` builders. `--parent-pid` and `--rpc-serve` have
  no test.

What the Actual client relies on when it runs the server as a child process;
tools/server/README-actual.md describes it. One metric is a placeholder: `llamacpp:live_checkpoint_bytes` is not maintained and always reports 0. The client
reads it, and runs the server with `--ctx-checkpoints 0`, for which 0 is the true value; with checkpoints on it is
wrong.

```paths
tools/server/actual-engine.cpp
tools/server/actual-engine.h
tools/server/actual-parent.cpp
tools/server/actual-parent.h
tools/server/actual-glibc-compat.c
tools/server/CMakeLists.txt
tools/server/README-actual.md
```

### `speculative-policy`: MTP and block-drafter policy

- Class: FEATURE
- Client-facing: `--mtp-draft` and `--dspark-draft` (the client passes both), `speculative_mode` and
  `dspark_status` in `/props` (the client reads the first). The client does not pass `--spec-auto` or set
  `LLAMA_SPEC_DRAFT_ADAPT` and `LLAMA_SPEC_DRAFT_STREAMS_MAX`; it gets their defaults: an embedded MTP head is used,
  and its draft length follows load.
- Switch: `--spec-auto off`, `LLAMA_SPEC_DRAFT_ADAPT=0`, `LLAMA_SPEC_DRAFT_STREAMS_MAX=0`.
- Tests: `test-actual-policy`, `test-server-spec-policy`, `test-dflash-e2e`, `test-dflash-d2t-load`,
  `test-effective-ubatch`, `test-rs-window-ngram`, `test-rs-rollback-exact`, `test-recurrent-state-rollback`.
  `test-actual-server-dspark` is built but not registered with CTest: it needs a target model and a DSpark drafter
  for it, which are passed on its command line and are not generated or downloaded by the build.

The server turns on an embedded MTP head by itself, takes a sidecar MTP drafter, qualifies a DSpark or DFlash
drafter at startup and reloads without it on failure, and lets the MTP draft length follow load. The entry also
holds load-time checks that turn a malformed drafter into a named error, and layer-input taps in five model
graphs. Those checks should be offered upstream.

```paths
tools/server/actual-policy.cpp
tools/server/actual-policy.h
tools/server/server-spec-policy.h
tools/batched-bench/batched-bench.cpp
common/speculative.cpp
common/speculative.h
src/models/dflash.cpp
src/models/deepseek2.cpp
src/models/deepseek32.cpp
src/models/glm-dsa.cpp
src/models/glm4-moe.cpp
src/models/kimi-linear.cpp
docs/speculative.md
tests/test-actual-policy.cpp
tests/test-server-spec-policy.cpp
tests/test-actual-server-dspark.cpp
tests/test-dflash-e2e.cpp
tests/test-dflash-d2t-load.cpp
tests/test-effective-ubatch.cpp
tests/test-rs-window-ngram.cpp
tests/test-rs-rollback-exact.cpp
tests/test-recurrent-state-rollback.cpp
```

### `fit-strict`: strict memory fitting and the memory guard

- Class: FEATURE
- Client-facing: `--fit-strict` and `--fit-host-target` (the client passes both), `aci.memory` in `/props` (the
  client reads `planned.total`).
- Switch: `--fit-strict off` (the default).
- Tests: the fit cases of `test-server-task`, `test-server-mem-guard`. The loop that evicts context checkpoints
  to keep the host margin has no test.

The server refuses to load when `--fit` finds no safe configuration, counts the projector, drafter and prompt
cache into the fit, and on unified memory shrinks the context instead of moving layers off the GPU.

```paths
common/fit.cpp
common/fit.h
tools/server/server-mem-guard.h
tests/test-server-mem-guard.cpp
```

### `responses-store`: bounded /v1/responses store

- Class: FEATURE
- Client-facing: `previous_response_id` and `store` on `/v1/responses`, `/v1/responses/compact` (the client
  routes it), `--responses-store-mib`. The client does not pass the flag and gets the default store
  of 64 MiB, which its response chaining relies on.
- Switch: `--responses-store-mib 0`.
- Tests: `test-actual-responses`. There is no HTTP-level test.

A bounded in-memory store (1024 entries, 64 MiB, 1 h idle) behind response chaining and compaction.
`actual-http.cpp` also holds the routes of the `laya` entry, and `server-chat.cpp` the audio and video input
items.

```paths
tools/server/actual-responses.cpp
tools/server/actual-responses.h
tools/server/actual-http.cpp
tools/server/actual-http.h
tools/server/server-chat.cpp
tests/test-actual-responses.cpp
```

### `laya`: decision-model serving

- Class: FEATURE
- Client-facing: a GGUF with `general.architecture = laya` is served without a llama model load; the client reads
  `decision_model` from `/props`.
- Switch: none.
- Tests: `test-tokenizer-toks-laya-*` covers the tokenizer. `test-actual-server-laya` is built but not registered
  with CTest (it needs a converted laya GGUF on its command line), and `tests/laya/check_parity.py` is run by hand.

A converter, a self-contained ggml graph with its own CLI, and a separate route table in the server. Open
question: upstream at the base commit serves decision models natively (`SERVER_TASK_TYPE_DECISION`, with a small
laya test model). Whether this separate stack of about 2,200 lines is still needed was not established. The
architecture tables in `llama-arch.cpp` also carry laya key and tensor names that nothing reads, and the
allow-lists of the layer-input taps (`speculative-policy`).

```paths
tools/laya/
tools/CMakeLists.txt
tools/server/actual-laya.cpp
tools/server/actual-laya.h
conversion/laya.py
conversion/__init__.py
gguf-py/gguf/constants.py
gguf-py/gguf/gguf_writer.py
gguf-py/gguf/tensor_mapping.py
src/llama-arch.cpp
src/llama-arch.h
tests/laya/README.md
tests/laya/check_parity.py
tests/laya/gen_fixtures.py
tests/laya/requirements.txt
tests/laya/golden/
tests/test-actual-server-laya.cpp
```

### `prefill-budget`: prompt scheduling across slots

- Class: SPEED
- Hardware: any; applies to the server with several slots.
- Switch: `--prefill-min-chunk` (default 128) sets the smallest prompt chunk started when the budget is short.
  Serving prompts oldest first within the batch has no switch. The client passes neither this flag nor
  `--prefill-decode-cap` and gets the defaults.
- Tests: `test-server-prefill-budget`.
- Measurement in tree: none.

Per step, pending prompts are served oldest request first under a token budget, and a prompt about to finish is
batched ahead. The cap on prompt tokens while other slots decode
(`--prefill-decode-cap`) is off by default and nothing sets it: see "Inside other entries" below.

```paths
tools/server/server-prefill-budget.h
tests/test-server-prefill-budget.cpp
```

### `prompt-cache`: prompt cache accounting and state checkpoints

- Class: FIX
- Offer upstream: yes for the failure handling; the staging path depends on this tree's allocator.
- Client-facing: `llamacpp:prompt_cache_*` in `/metrics`, which the client reads.
- Switch: none.
- Tests: `test-server-task`, `test-state-save-load-exact`, `test-common-state-alloc`.

A short state write is discarded instead of staying cached, a failed restore clears the sequence and drops the
entry, accounting is byte-exact, prompts with media are not cached, and checkpoint buffers are huge-page aligned
and prefaulted. A comment in `common/common.cpp` gives the reason for the last: about 0.4 GB/s into unbacked
memory on GB10 against about 50 GB/s into resident huge pages. The header keeps I/O hooks that only tests use.

```paths
tools/server/server-slot-sched.cpp
tools/server/server-slot-sched.h
tests/test-server-task.cpp
tests/test-state-save-load-exact.cpp
tests/test-common-state-alloc.cpp
```

### `reasoning-effort`: reasoning effort clamp

- Class: FEATURE
- Client-facing: `reasoning_capabilities` in `/props`, which the client reports; requests with an effort the
  template does not know are clamped to the nearest one it accepts.
- Switch: none.
- Tests: `test-actual-reasoning-effort-clamp`.

Templates that raise on an unknown effort value turned a client's value into a failed request.

```paths
common/chat.cpp
common/chat.h
tests/test-actual-reasoning-effort-clamp.cpp
```

### `server-shared`: server and argument files shared by the entries above

- Class: FEATURE
- Client-facing: `--no-media-remote-fetch` (the client passes it) and the flags of the entries above.
- Switch: none of their own.
- Tests: those of the entries above; `--no-media-remote-fetch` is covered in `test-server-task`.

Flag definitions and the server's main files, which carry hunks of `engine-contract`, `speculative-policy`,
`fit-strict`, `responses-store`, `laya`, `prefill-budget`, `prompt-cache`, `reasoning-effort` and
`parallel-sampling`. `--no-media-remote-fetch` is a privacy and SSRF gate that should be offered upstream.
`tools/server/README.md` documents the MTP policy.

```paths
common/arg.cpp
common/arg.h
common/common.cpp
common/common.h
tools/server/server.cpp
tools/server/server-context.cpp
tools/server/server-context.h
tools/server/server-task.cpp
tools/server/server-task.h
tools/server/server-common.cpp
tools/server/server-common.h
tools/server/README.md
```

## Fixes

### `toks-tokenizer`: tokenization through toks

- Class: FIX
- Offer upstream: the cases where the native tokenizer differs from Hugging Face tokenizers should be reported;
  the library itself is a separate project.
- Switch: `ACI_TOKS=0` at run time, `-DACI_TOKS=OFF` at build time. `convert_hf_to_gguf.py --no-tokenizer-json`
  writes a GGUF without the embedded `tokenizer.json`.
- Tests: `test-tokenizer-toks-*`, including a control that loads the Qwen 3.8 vocab with the native tokenizer
  and must fail. `test-tokenizer-toks-embedded-*` builds vocab-only GGUFs that embed a `tokenizer.json` and
  covers the embedded route, with controls for a file that does not describe the vocab, a wrong canary and
  `ACI_TOKS=0`; `test-tokenizer-toks-embedded-spm-*` does the same for sentencepiece BPE vocabularies.
  `test-tokenizer-toks-fallback-*` covers the count and the warning for a text toks does not encode.
  `test-tokenizer-toks-warm-*` checks that warm memo/cache state survives across calls, threads,
  and chunk boundaries and verifies `llama_tokenize_batch` and parallel exactness. `test-tokenizer-toks-chunk-*`
  compares `llama_tokenize` with one toks call over the whole text on texts built to make cutting hard, at the
  sizes where the bridge starts cutting and threading, for each kind of tokenizer; it also holds
  `llama_tokenize_batch` to `llama_tokenize`'s return values. `test-server-rerank-batch` holds the server's batch
  form of the rerank prompt to the per-document form. `test-tokenizer-toks-bench`
  measures bridge overhead against direct toks and native tokenization.
  `gguf-py/tests/test_embed_tokenizer.py` covers `gguf_embed_tokenizer.py`.
  `scripts/tests/test_toks_canary_probes.py` keeps the converter's probe texts equal to the loader's.
  Families whose vocab is not in `models/` are tested when the build is configured with
  `-DACI_TOKS_VOCAB_DIR=<dir>` and are reported as skipped otherwise; the `toks families` CI job rebuilds those vocabs
  from pinned Hugging Face revisions, checks their sha256s and runs the tests with them.

[toks](https://github.com/actual-computer/toks) is vendored under `vendor/toks` (Apache-2.0). Two routes hand a
vocabulary to it; everything else uses the native tokenizer. The reason is correctness: for example, the native
tokenizer skips Qwen 3.8's NFC normalization.

- Embedded: a GGUF that carries its model's `tokenizer.json` in `tokenizer.huggingface.json` (a key upstream defines
  and never writes) is tokenized from that file, with no per-model code, for BPE, WordPiece (`bert`), Unigram (`t5`)
  and sentencepiece BPE (`llama`) vocabularies. Three keys this fork adds go with it:
  `tokenizer.huggingface.canary.texts`, `.ids` and `.source`, the ids Hugging Face tokenizers returns for probe texts
  and what computed them. `convert_hf_to_gguf.py` writes the keys by default, and
  `gguf-py/gguf/scripts/gguf_embed_tokenizer.py` adds them to a GGUF that exists (a split one included: only its
  first part is rewritten) and reports with `--check` which backend a GGUF gets and why. Both go by
  `gguf-py/gguf/hf_tokenizer_json.py`: the file embedded is the model's own when the tokenizer transformers loads
  returns the same ids on every probe; a model without such a file gets the loaded tokenizer's pipeline only when its
  sentencepiece model confirms it, because a tokenizer class that rebuilds its pipeline is not by that evidence the
  model's (the measurements are in `tests/toks-fixtures/embedded-spm/README.md`); otherwise nothing is embedded.
  The loader uses the file only if every GGUF token is the file's token of the same id, toks loads it, and toks
  reproduces the recorded ids; a GGUF without recorded ids must agree with the native tokenizer on the probes
  instead. Each added token's special flag is taken from the GGUF token type, so `parse_special = false` means what
  it means natively. A sentencepiece vocabulary is served only if each of its control tokens is still found in text,
  which a chat template needs, and if the file agrees with the GGUF's own sentencepiece settings on plain text;
  a byte token may be spelled there as the byte itself, as Gemma's file spells the tab. The embedded file adds its own size to the GGUF (12.8 MB for Qwen 3.8), and the other
  keys of a conversion are unchanged.
- Rebuilt: without the key, a BPE vocabulary whose fingerprint is on a verified list is encoded from a
  `tokenizer.json` rebuilt from the GGUF metadata and a per-family template, after a load-time check. The template
  also carries what Hugging Face knows about the family's added tokens and a GGUF does not say: `lstrip`, `rstrip`
  and `single_word`, the spelling of a token the converter stored differently, and the ordinary vocabulary tokens
  that `llama-vocab.cpp` re-types as control tokens by their text (`</s>` in the Qwen vocabularies), which the
  rebuilt tokenizer leaves in the vocabulary as Hugging Face does. The native tokenizer is not changed by any of
  this: with `ACI_TOKS=0`, or for a vocabulary that is not on the list, those texts tokenize as they do upstream.

A failed check logs its reason and leaves the vocabulary to the next route, then to the native tokenizer.
A text toks cannot encode (over 512 MiB, or needing a scratch over 4 GiB or one the system refuses) is tokenized natively, which outside BPE vocabularies can
give other ids: each is counted and the first three, then every power of two, are logged with the reason. `ACI_TOKS_FALLBACK_OVER_BYTES` forces that path for tests.
`llama-vocab.cpp` also strips whitespace left of `<mask>` for ModernBERT vocabularies.
`llama-toks.cpp` encodes straight into the caller's buffer (`llama_toks_encode_into`) with a scratch from a per-vocab
pool of up to 64. A call that finds no other running takes the first, so requests that arrive one at a time on
different HTTP threads reuse one warm scratch; threads that tokenize at the same moment keep one each. The pool
holds as many as calls ever overlapped (5 to 9 MiB resident each for BPE, about 4 MiB for WordPiece
and Unigram). A text over 256 KiB is encoded in parts at cuts toks certifies, each found from a window around its target
so that the cuts of a growing conversation stay put; a text with no certified cut is encoded whole, with a scratch of
up to 4 GiB. One text of 2 MiB or more, and a batch of four or more texts (`llama_tokenize_batch` in `include/llama.h`;
`common_tokenize_batch`, the `/embeddings` and `/rerank` endpoints and array prompts in `common/common.cpp`,
`tools/server/server-common.cpp` and `tools/server/server-context.cpp`, which other entries list), go to a per-vocab
`toks_par` thread pool, created by the first such call: at most 4 threads, the caller included, never more than
`llama_vocab_set_tokenize_threads` allows (the server passes `--threads-batch`, else `--threads`; 1 turns the pool
off), and only while no other call is tokenizing with the vocab. The pool is destroyed after a text over 32 MiB so
that it does not keep that text's staging.
`ACI_TOKS_CORRUPT_GOLDEN` is a fault injector for tests in production code. The converter hook is in
`conversion/base.py` and the keys are in `gguf-py/gguf/constants.py` and `src/llama-arch.cpp`, files other entries
list. `gguf-py/pyproject.toml` names the `gguf-embed-tokenizer` script.
`cmake/toks.cmake` builds toks from its own `CMakeLists.txt` into libllama, with its asm kernels (NEON, AVX2) on
Linux, macOS and Windows x86-64 (an MSVC build has clang-cl assemble them) and its portable C build, about half the
speed, elsewhere. The configure log and the load log name the tier, and `test-tokenizer-toks-tier` fails when a
target that has kernels binds the scalar tier (`vendor/toks/VENDOR.md`).
`tests/toks-fixtures/tools/toks_family.py` writes a family's table rows and its frozen challenge from a Hugging Face
repo at a pinned revision, and keeps the family only when every id matches Hugging Face tokenizers.
Three converter changes exist so that the generator can write the vocab of a model from its tokenizer files alone:
`--vocab-only` for Qwen4 without the checkpoint (`conversion/qwen4exp.py`), Hunyuan-A13B from its `tokenizer.json`
now that the repo no longer ships its tokenizer class (`conversion/hunyuan.py`, byte for byte what the class-based
path writes), and the check hash of the current sarvam-30b tokenizer (`convert_hf_to_gguf_update.py`).

```paths
vendor/toks/
include/llama.h
cmake/toks.cmake
cmake/toks-stamp.cmake
src/llama-toks.cpp
src/llama-toks.h
src/llama-vocab.cpp
src/llama-vocab.h
src/CMakeLists.txt
gguf-py/gguf/hf_tokenizer_json.py
conversion/qwen4exp.py
conversion/hunyuan.py
convert_hf_to_gguf_update.py
gguf-py/gguf/scripts/gguf_embed_tokenizer.py
gguf-py/pyproject.toml
gguf-py/tests/test_embed_tokenizer.py
scripts/tests/test_toks_canary_probes.py
tests/test-tokenizer-toks.cpp
tests/test-tokenizer-toks-bench.cpp
tests/test-server-rerank-batch.cpp
tests/test-tokenizer-toks-chunk.cpp
tests/test-tokenizer-toks-embed.cpp
tests/test-tokenizer-toks-fallback.cpp
tests/test-tokenizer-toks-warm.cpp
tests/toks-scr-inspect.c
tests/toks-scr-inspect.h
tests/test-tokenizer-toks-tier.cpp
tests/toks-coverage.cmake
tests/toks-fallback.cmake
tests/toks-fixtures/
tests/.gitattributes
models/ggml-vocab-*.gguf
```

### `required-tool-grammar`: tool_choice=required allows nothing before the call

- Class: FIX
- Offer upstream: yes.
- Switch: none.
- Tests: `test-chat`, `test-chat-auto-parser`.

With `tool_choice: required` the grammars let a model write content or reasoning first and then stop without
calling a tool. The auto parser and seven template parsers now forbid that.

```paths
common/chat-auto-parser-generator.cpp
common/parsers/*.cpp
tests/test-chat.cpp
tests/test-chat-auto-parser.cpp
```

### `rpc-message-cap`: size limit on RPC messages

- Class: FIX
- Offer upstream: yes.
- Switch: none.
- Tests: `test-rpc-message-cap`.

The RPC server allocated whatever a 64-bit length prefix asked for. Messages above 256 MiB are refused, and the
client splits large tensor uploads to stay below the limit. An upstream client that sends one larger message to a
server from this tree is refused.

```paths
ggml/src/ggml-rpc/ggml-rpc.cpp
tools/rpc/CMakeLists.txt
tests/test-rpc-message-cap.cpp
```

### `video-frame-cap`: bounded video input

- Class: FIX
- Offer upstream: yes.
- Switch: none.
- Tests: `tools/server/tests/unit/test_vision_api.py` (skipped without ffmpeg).

A video is sampled to at most 32 frames, and a missing stream duration falls back to the container's.

```paths
tools/mtmd/mtmd-helper.cpp
tools/mtmd/mtmd-helper.h
tools/mtmd/mtmd-helper-video-ffmpeg.cpp
```

### `converter-pinning`: pinned revisions and retries in the converter

- Class: FIX
- Offer upstream: yes.
- Switch: `--remote-revision`.
- Tests: `gguf-py/tests/test_utility.py`, `test-convert-hf-to-gguf-options`.

`convert_hf_to_gguf.py --remote-revision` pins the Hugging Face revision for every remote read, and remote range
reads retry on 429 and 5xx. `gguf-py/gguf/utility.py` also lacks the class docstring
upstream has, because its example names a retired test model (`model-policy`).

```paths
convert_hf_to_gguf.py
conversion/base.py
conversion/deepseek.py
gguf-py/gguf/utility.py
gguf-py/tests/test_utility.py
tests/test-convert-hf-to-gguf-options.cmake
```

### `pinned-ui-assets`: pinned prebuilt web UI

- Class: FIX
- Offer upstream: as an option.
- Switch: `HF_UI_VERSION` selects another build.
- Tests: none.

The build downloads the prebuilt web UI at a fixed version and checks its sha256, instead of following the latest
build.

```paths
ui/apps/chat/CMakeLists.txt
scripts/ui-assets.cmake
```

## Repository

### `public-repo`: community files, CI and documents

- Class: INFRA

The README, the contribution and security documents, the pull request template, the public workflows, and the
edits to upstream documents (the build guide's sections on this tree's kernels, link fixes, notes on pages that
describe upstream's releases). Upstream's own workflows, actions, issue templates and CODEOWNERS are absent
because they run on upstream's infrastructure.

```paths
README.md
CONTRIBUTING.md
SECURITY.md
AGENTS.md
CLAUDE.md
CODEOWNERS
.github/
media/actual-cpp-cover.jpg
docs/build.md
docs/docker.md
docs/install.md
docs/release.md
docs/autoparser.md
docs/development/HOWTO-add-model.md
grammars/README.md
```

### `build-and-test-wiring`: build options and test registration

- Class: INFRA

`tests/CMakeLists.txt` registers the tests of the entries above, and `tests/test-backend-ops.cpp` holds their
cases and the route counters they check. The root `CMakeLists.txt` adds the `ACI_TOKS` option, a default install
rpath for shared-library builds, and a fix for configuring the `llama` app without the tools.
`.gitattributes` keeps the pre-tokenizer references byte-exact on checkout. `.gitignore` has three entries with
nothing to ignore (`/.continuation.md`, `local-sdk/`, `/actual-cpp-*.tar.gz/`).

```paths
CMakeLists.txt
.gitattributes
.gitignore
tests/.gitignore
tests/CMakeLists.txt
tests/test-backend-ops.cpp
```

### `model-policy`: retired test models

- Class: INFRA

One family of small test models is not used in this tree. The examples and documents that named it were edited,
and the server tests run on other models instead: upstream's test files are kept with the preset `tinytext`
(a small public Gemma 3 test model) in place of upstream's, and the chat tests use a public Gemma 4 E2B model
(tools/server/tests/README.md). What this costs:

- Three upstream server test files are absent because no allowed model fits them: `test_infill.py` (an infill
  model), `test_lora.py` and `test_speculative.py` (a model with matching adapters and drafter). So is
  `tests/test-quantize-be.sh`, which downloads one of the retired models.
- Three tests were removed from restored files for the same reason: the split-model load in `test_basic.py` and
  the shared-directory and LoRA cases in `test_cache_disk.py`.
- 26 restored tests are expected to fail because their expected text or token counts were recorded with
  upstream's model. They are listed in `tools/server/tests/known-failures.txt` and fail the same way against
  upstream's own server binary; they need new expected values.
- `test_template.py` checks this tree's clamp where upstream expects an error (`reasoning-effort`).

One entry in `known-failures.txt` is a defect of this tree, not a baseline: while the server sleeps, `/metrics`
leaves out the prompt-cache lines of `engine-contract` that the awake scrape has.

```paths
tools/server/tests/README.md
tools/server/tests/conftest.py
tools/server/tests/utils.py
tools/server/tests/known-failures.txt
tools/server/tests/unit/test_basic.py
tools/server/tests/unit/test_cache_disk.py
tools/server/tests/unit/test_chat_completion.py
tools/server/tests/unit/test_compat_anthropic.py
tools/server/tests/unit/test_compat_gcp.py
tools/server/tests/unit/test_compat_oai_responses.py
tools/server/tests/unit/test_compat_oai_speech.py
tools/server/tests/unit/test_compat_oai_transcription.py
tools/server/tests/unit/test_completion.py
tools/server/tests/unit/test_ctx_shift.py
tools/server/tests/unit/test_ignore_eos.py
tools/server/tests/unit/test_infill.py
tools/server/tests/unit/test_kv_keep_only_active.py
tools/server/tests/unit/test_lora.py
tools/server/tests/unit/test_metrics.py
tools/server/tests/unit/test_proxy.py
tools/server/tests/unit/test_realtime.py
tools/server/tests/unit/test_router.py
tools/server/tests/unit/test_security.py
tools/server/tests/unit/test_service.py
tools/server/tests/unit/test_sleep.py
tools/server/tests/unit/test_slot_save.py
tools/server/tests/unit/test_speculative.py
tools/server/tests/unit/test_template.py
tools/server/tests/unit/test_tokenize.py
tools/server/tests/unit/test_tool_call.py
tools/server/tests/unit/test_vision_api.py
tests/test-quantize-be.sh
tests/test-model-resolution.cpp
docs/backend/ET.md
docs/function-calling.md
examples/convert-llama2c-to-ggml/README.md
examples/eval-callback/CMakeLists.txt
examples/llama.swiftui/llama.swiftui/Models/LlamaState.swift
examples/llama.swiftui/llama.swiftui/UI/DownloadButton.swift
ui/apps/chat/tests/unit/model-families.test.ts
```

### `fork-manifest`: this file and its check

- Class: INFRA

```paths
FORK.md
scripts/check_fork_manifest.py
scripts/check-fork-manifest.sh
scripts/fork-delta.sh
scripts/tests/test_fork_manifest.py
```

## Unjustified

No whole file is left without a reason. These parts of the entries above have none, or have an open question:

- `--prefill-decode-cap` (`prefill-budget`): a cap on prompt tokens per step while other slots decode. It is off by
  default and neither the client nor any test of a default configuration turns it on. Removing it means deleting
  the flag in `common/arg.cpp`, the `n_prefill_decode_cap` parameter, the cap argument of
  `server_prefill_budget::make` and its cases in `test-server-prefill-budget`.
- The laya stack (`laya`): upstream serves decision models natively, so this second implementation may be
  replaceable. The laya key and tensor names in `llama-arch.cpp` that nothing reads would go with it.
- The CUDA changes with no switch and no measurement listed under `cuda-shared`.
- `llamacpp:live_checkpoint_bytes` (`engine-contract`): a placeholder that always reports 0.
