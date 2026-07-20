#include "llama.h"

int main(void) {
    int32_t (*n_embd_head_k)(const struct llama_model *) = llama_model_n_embd_head_k;
    int32_t (*n_embd_head_v)(const struct llama_model *) = llama_model_n_embd_head_v;
    return n_embd_head_k == NULL || n_embd_head_v == NULL;
}
