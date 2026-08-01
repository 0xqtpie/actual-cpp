#include "llama.h"

static int32_t (*volatile n_embd_head_k)(const struct llama_model *) = llama_model_n_embd_head_k;
static int32_t (*volatile n_embd_head_v)(const struct llama_model *) = llama_model_n_embd_head_v;

int main(void) {
    return n_embd_head_k == NULL || n_embd_head_v == NULL;
}
