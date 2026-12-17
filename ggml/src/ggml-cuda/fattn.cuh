#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// cells per chunk that the mma kernel skips when masked for every row of a query tile; 0 if the device does not run it
uint32_t ggml_cuda_fattn_chunk_cells(int device);

// test hook: whether FLASH_ATTN_EXT may take the unpadded GQA tiles on GB10 (0 no, 1 yes, -1 back to
// GGML_CUDA_FA_GQA_NOPAD); returns the previous override
int ggml_cuda_fattn_gqa_nopad_set_override(int mode);
