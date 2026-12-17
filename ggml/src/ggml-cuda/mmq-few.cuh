#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// Few-row MMQ (ggml-org/llama.cpp#31533): int8 MMA mat-mul for 2 to 32 src1 columns, see mmq-few.cu.

// True when the device and this build can run the kernel at all.
bool ggml_cuda_mmq_few_device_supported(int cc);

// The mode a GGML_CUDA_MMQ_FEW value selects (0 off, 1 the device's measured routes, 2 all, 3 upstream's ranges), or
// -1 for a value that is not recognized; nullptr and "" select 1.
int ggml_cuda_mmq_few_parse_mode(const char * value);

// Test hook: replaces the GGML_CUDA_MMQ_FEW mode (0 off, 1 the device's measured routes, 2 all, 3 upstream's ranges)
// until called with -1; returns the previous override.
int ggml_cuda_mmq_few_set_mode_override(int mode);

// True when the kernel can run this mat-mul on the device: type, shapes, strides, alignment, layout and build.
bool ggml_cuda_mmq_few_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// The route decision as a function of the mode (see ggml_cuda_mmq_few_set_mode_override) and the compute capability
// alone: true when a mat-mul with this weight type, row length, number of weight rows and number of src1 columns is
// routed to the kernel. Mode 1 routes nothing off DGX Spark.
bool ggml_cuda_mmq_few_route_table(int mode, int cc, ggml_type type, int64_t ne00, int64_t ne01, int64_t ncols);

// ggml_cuda_mmq_few_route_table in the current mode (GGML_CUDA_MMQ_FEW or the test override).
bool ggml_cuda_mmq_few_routed(ggml_type type, int cc, int64_t ne00, int64_t ne01, int64_t ncols);

// routed and supported: a mat-mul the kernel declines keeps its MMVQ or MMQ path
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// Entry point of the dispatch in mm.cu and fusion.cu. ids != nullptr: MUL_MAT_ID, as ggml_cuda_should_use_mmq_few_id.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// MUL_MAT_ID routed and supported, with the destination checked separately from the plain-matmul overload above.
bool ggml_cuda_should_use_mmq_few_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
