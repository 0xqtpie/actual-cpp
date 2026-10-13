#include "aci-batcher.h"
#include "aci-laya.h"

#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "server-context.h"

#ifdef GGML_USE_RPC
#include "ggml-rpc.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

struct aci_batcher {
    std::unique_ptr<aci_laya> laya;
    uint64_t decision_cache_limit_bytes = 0;
    common_params params;
    std::unique_ptr<server_context> ctx_server = std::make_unique<server_context>();
    std::unique_ptr<server_routes> routes;
    std::thread loop_thread;
    std::atomic<bool> stopping { false };
    std::mutex error_mu;
    std::string last_error;
    // Drain for teardown vs in-flight chat calls.
    //
    // aci_batcher_chat registers itself in `in_flight` (under drain_mu) before
    // touching routes/ctx_server and deregisters when it returns. aci_batcher_free
    // sets `shutting_down`, joins the loop thread, then waits under drain_mu until
    // in_flight == 0 — i.e. every in-flight chat call has returned — before
    // destroying routes/ctx_server. This closes a use-after-free where free()
    // joins the loop and `delete`s the batcher while a chat thread is still
    // blocked in routes->post_chat_completions() / rd.next(should_stop).
    //
    // Contract: the caller must not start NEW aci_batcher_chat calls after
    // aci_batcher_free has been invoked; in-flight calls initiated before free
    // are drained safely and may return an abort/error string.
    std::mutex drain_mu;
    std::condition_variable drain_cv;
    int in_flight = 0;
    bool shutting_down = false;
    uint32_t context_length = 0;
    bool supports_reasoning = false;
    std::string reasoning_capabilities_json =
        R"({"efforts":[],"defaultEffort":null,"canDisable":false})";
    bool supports_vision = false;
    bool supports_audio = false;
    bool supports_video = false;
    std::string speculative_mode = "none";
    std::string dspark_status = "not_configured";
};

static char * aci_strdup(const std::string & value) {
    char * out = static_cast<char *>(std::malloc(value.size() + 1));
    if (!out) {
        return nullptr;
    }
    std::memcpy(out, value.c_str(), value.size() + 1);
    return out;
}

static void aci_batcher_set_error(aci_batcher * batcher, const std::string & error) {
    if (!batcher) {
        return;
    }
    std::lock_guard<std::mutex> lock(batcher->error_mu);
    batcher->last_error = error;
}

static std::vector<std::string> split_csv(const std::string & input) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= input.size()) {
        const size_t comma = input.find(',', start);
        std::string item = input.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        item = string_strip(item);
        if (!item.empty()) {
            out.push_back(std::move(item));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

static bool model_path_has_mtp_head(const std::string & path) {
    if (path.empty() || !string_ends_with(path, ".gguf")) {
        return false;
    }

    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        return false;
    }

    bool has_mtp = false;
    const int64_t n_kv = gguf_get_n_kv(ctx);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key_cstr = gguf_get_key(ctx, i);
        if (key_cstr == nullptr) {
            continue;
        }

        const std::string_view key(key_cstr);
        if (!string_ends_with(key, ".nextn_predict_layers")) {
            continue;
        }

        switch (gguf_get_kv_type(ctx, i)) {
            case GGUF_TYPE_UINT32:
                has_mtp = gguf_get_val_u32(ctx, i) > 0;
                break;
            case GGUF_TYPE_INT32:
                has_mtp = gguf_get_val_i32(ctx, i) > 0;
                break;
            case GGUF_TYPE_UINT64:
                has_mtp = gguf_get_val_u64(ctx, i) > 0;
                break;
            case GGUF_TYPE_INT64:
                has_mtp = gguf_get_val_i64(ctx, i) > 0;
                break;
            default:
                has_mtp = true;
                break;
        }
        break;
    }

    gguf_free(ctx);
    return has_mtp;
}

static bool gguf_get_string_kv(gguf_context * ctx, const char * key, std::string & out) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_STRING) {
        return false;
    }
    out = gguf_get_val_str(ctx, key_id);
    return true;
}

static bool gguf_get_u32_kv(gguf_context * ctx, const std::string & key, uint32_t & out) {
    const int key_id = gguf_find_key(ctx, key.c_str());
    if (key_id < 0) {
        return false;
    }

    switch (gguf_get_kv_type(ctx, key_id)) {
        case GGUF_TYPE_UINT32:
            out = gguf_get_val_u32(ctx, key_id);
            return true;
        case GGUF_TYPE_INT32: {
            const int32_t value = gguf_get_val_i32(ctx, key_id);
            if (value < 0) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        case GGUF_TYPE_UINT64: {
            const uint64_t value = gguf_get_val_u64(ctx, key_id);
            if (value > UINT32_MAX) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        case GGUF_TYPE_INT64: {
            const int64_t value = gguf_get_val_i64(ctx, key_id);
            if (value < 0 || value > UINT32_MAX) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        default:
            return false;
    }
}

static bool model_path_layer_count(const std::string & path, uint32_t & n_layers) {
    if (path.empty() || !string_ends_with(path, ".gguf")) {
        return false;
    }

    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        return false;
    }

    std::string arch;
    bool ok = gguf_get_string_kv(ctx, "general.architecture", arch) &&
              gguf_get_u32_kv(ctx, arch + ".block_count", n_layers);
    gguf_free(ctx);
    return ok;
}

struct aci_dspark_target_metadata {
    uint32_t embedding_length = 0;
    uint32_t block_count = 0;
    size_t vocab_size = 0;
};

static bool gguf_get_array_size_kv(
        gguf_context * ctx,
        const char * key,
        enum gguf_type element_type,
        size_t & size) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx, key_id) != element_type) {
        return false;
    }
    size = gguf_get_arr_n(ctx, key_id);
    return true;
}

static bool gguf_get_positive_i32_array_max_kv(
        gguf_context * ctx,
        const char * key,
        size_t & size,
        uint32_t & max_value) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_INT32) {
        return false;
    }

    size = gguf_get_arr_n(ctx, key_id);
    if (size == 0) {
        return false;
    }

    const auto * values = static_cast<const int32_t *>(gguf_get_arr_data(ctx, key_id));
    max_value = 0;
    for (size_t i = 0; i < size; ++i) {
        if (values[i] <= 0) {
            return false;
        }
        max_value = std::max(max_value, static_cast<uint32_t>(values[i]));
    }
    return true;
}

static bool gguf_tensor_has_shape(
        gguf_context * ctx,
        const char * name,
        int64_t ne0,
        int64_t ne1) {
    const int tensor_id = gguf_find_tensor(ctx, name);
    if (tensor_id < 0) {
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(ctx, tensor_id);
    return ne[0] == ne0 && ne[1] == ne1 && ne[2] == 1 && ne[3] == 1;
}

static bool model_path_dspark_target_supported(
        const std::string & path,
        aci_dspark_target_metadata & metadata,
        std::string & status) {
    if (path.empty() || !string_ends_with(path, ".gguf")) {
        status = "target_not_gguf";
        return false;
    }

    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        status = "target_metadata_unreadable";
        return false;
    }

    std::string arch;
    uint32_t ftype = 0;
    const bool has_arch = gguf_get_string_kv(ctx, "general.architecture", arch);
    const bool has_ftype = gguf_get_u32_kv(ctx, "general.file_type", ftype);

    if (!has_arch || arch != "qwen3") {
        gguf_free(ctx);
        status = "target_architecture_unsupported";
        return false;
    }
    if (!has_ftype || (ftype != LLAMA_FTYPE_ALL_F32 &&
            ftype != LLAMA_FTYPE_MOSTLY_F16 &&
            ftype != LLAMA_FTYPE_MOSTLY_BF16)) {
        gguf_free(ctx);
        status = "target_quantization_unqualified";
        return false;
    }

    const bool has_embedding_length = gguf_get_u32_kv(
        ctx, "qwen3.embedding_length", metadata.embedding_length);
    const bool has_block_count = gguf_get_u32_kv(ctx, "qwen3.block_count", metadata.block_count);
    const bool has_vocab = gguf_get_array_size_kv(
        ctx, "tokenizer.ggml.tokens", GGUF_TYPE_STRING, metadata.vocab_size);
    gguf_free(ctx);
    if (!has_embedding_length || metadata.embedding_length == 0 ||
            !has_block_count || metadata.block_count == 0 ||
            !has_vocab || metadata.vocab_size == 0) {
        status = "target_metadata_incomplete";
        return false;
    }

    return true;
}

static bool model_path_dspark_draft_supported(
        const std::string & path,
        const aci_dspark_target_metadata & target,
        uint32_t & block_size,
        std::string & status) {
    if (path.empty() || !string_ends_with(path, ".gguf")) {
        status = "draft_not_gguf";
        return false;
    }

    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        status = "draft_metadata_unreadable";
        return false;
    }

    std::string arch;
    const bool has_arch = gguf_get_string_kv(ctx, "general.architecture", arch);
    const bool has_block_size = gguf_get_u32_kv(ctx, "dflash.block_size", block_size);
    uint32_t embedding_length = 0;
    const bool has_embedding_length = gguf_get_u32_kv(
        ctx, "dflash.embedding_length", embedding_length);
    size_t target_layer_count = 0;
    uint32_t max_target_layer = 0;
    const bool has_target_layers = gguf_get_positive_i32_array_max_kv(
        ctx, "dflash.target_layers", target_layer_count, max_target_layer);
    size_t vocab_size = 0;
    const bool has_vocab = gguf_get_array_size_kv(
        ctx, "tokenizer.ggml.tokens", GGUF_TYPE_STRING, vocab_size);

    const int markov_w1_id = gguf_find_tensor(ctx, "markov_w1.weight");
    const int64_t markov_rank = markov_w1_id < 0 ? 0 : gguf_get_tensor_ne(ctx, markov_w1_id)[0];
    const bool head_dimensions_representable = markov_rank > 0 &&
        markov_rank <= INT64_MAX - static_cast<int64_t>(embedding_length) &&
        vocab_size <= static_cast<size_t>(INT64_MAX);
    const bool head_shapes_valid = head_dimensions_representable &&
        gguf_tensor_has_shape(
            ctx, "markov_w1.weight", markov_rank, static_cast<int64_t>(vocab_size)) &&
        gguf_tensor_has_shape(
            ctx, "markov_w2.weight", markov_rank, static_cast<int64_t>(vocab_size)) &&
        gguf_tensor_has_shape(ctx, "conf_proj.weight", embedding_length + markov_rank, 1);
    const bool fc_shape_valid = embedding_length > 0 && target_layer_count > 0 &&
        target_layer_count <= static_cast<size_t>(INT64_MAX / target.embedding_length) &&
        gguf_tensor_has_shape(ctx, "fc.weight",
            static_cast<int64_t>(target_layer_count * target.embedding_length), embedding_length);

    if (!has_arch || arch != "dflash" || !head_shapes_valid) {
        gguf_free(ctx);
        status = "draft_not_dspark";
        return false;
    }
    if (!has_block_size || block_size == 0) {
        gguf_free(ctx);
        status = "draft_block_size_invalid";
        return false;
    }
    if (!has_embedding_length || !has_target_layers || !has_vocab ||
            embedding_length != target.embedding_length || vocab_size != target.vocab_size ||
            max_target_layer > target.block_count || !fc_shape_valid) {
        gguf_free(ctx);
        status = "target_draft_incompatible";
        return false;
    }

    gguf_free(ctx);

    return true;
}

static bool aci_batcher_has_local_cuda_device() {
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(device);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }

        const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char * name = reg == nullptr ? nullptr : ggml_backend_reg_name(reg);
        if (name != nullptr && std::strcmp(name, "CUDA") == 0) {
            return true;
        }
    }

    return false;
}

static bool gguf_has_tensor(gguf_context * ctx, const char * name) {
    return gguf_find_tensor(ctx, name) >= 0;
}

// Plain DFlash / DFlash2 block drafters (no DSpark Markov head) for any target architecture. The target model verifies
// every drafted token, so the target's quantization does not change outputs and is not restricted.
static bool model_path_dflash_draft_supported(
        const std::string & target_path,
        const std::string & draft_path,
        uint32_t & block_size,
        std::string & status) {
    if (!string_ends_with(target_path, ".gguf") || !string_ends_with(draft_path, ".gguf")) {
        status = "draft_not_gguf";
        return false;
    }
    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * tgt = gguf_init_from_file(target_path.c_str(), params);
    if (tgt == nullptr) {
        status = "target_metadata_unreadable";
        return false;
    }
    std::string tgt_arch;
    uint32_t tgt_embd = 0;
    uint32_t tgt_layers = 0;
    size_t tgt_vocab = 0;
    const bool tgt_ok = gguf_get_string_kv(tgt, "general.architecture", tgt_arch) &&
        gguf_get_u32_kv(tgt, (tgt_arch + ".embedding_length").c_str(), tgt_embd) &&
        gguf_get_u32_kv(tgt, (tgt_arch + ".block_count").c_str(), tgt_layers) &&
        gguf_get_array_size_kv(tgt, "tokenizer.ggml.tokens", GGUF_TYPE_STRING, tgt_vocab);
    gguf_free(tgt);
    if (!tgt_ok || tgt_embd == 0 || tgt_layers == 0 || tgt_vocab == 0) {
        status = "target_metadata_incomplete";
        return false;
    }

    gguf_context * ctx = gguf_init_from_file(draft_path.c_str(), params);
    if (ctx == nullptr) {
        status = "draft_metadata_unreadable";
        return false;
    }
    std::string arch;
    uint32_t embd = 0;
    size_t n_target_layers = 0;
    uint32_t max_target_layer = 0;
    size_t vocab = 0;
    const bool has_arch = gguf_get_string_kv(ctx, "general.architecture", arch);
    const bool has_block_size = gguf_get_u32_kv(ctx, "dflash.block_size", block_size);
    const bool meta_ok = gguf_get_u32_kv(ctx, "dflash.embedding_length", embd) &&
        gguf_get_positive_i32_array_max_kv(ctx, "dflash.target_layers", n_target_layers, max_target_layer) &&
        gguf_get_array_size_kv(ctx, "tokenizer.ggml.tokens", GGUF_TYPE_STRING, vocab);
    const bool fc_ok = meta_ok && n_target_layers <= static_cast<size_t>(INT64_MAX / tgt_embd) &&
        gguf_tensor_has_shape(ctx, "fc.weight", static_cast<int64_t>(n_target_layers * tgt_embd), embd);
    const bool dspark_head = gguf_has_tensor(ctx, "markov_w1.weight");
    gguf_free(ctx);

    if (!has_arch || arch != "dflash" || dspark_head) {
        status = "draft_not_dflash";
        return false;
    }
    if (!has_block_size || block_size < 2) {
        status = "draft_block_size_invalid";
        return false;
    }
    if (!meta_ok || embd != tgt_embd || vocab != tgt_vocab || max_target_layer > tgt_layers || !fc_ok) {
        status = "target_draft_incompatible";
        return false;
    }
    return true;
}

bool aci_batcher_configure_dspark(
        common_params & params,
        const aci_batcher_speculative_options_v1 & options,
        bool has_local_cuda_device,
        std::string & status) {
    const std::string draft_path = options.dspark_draft_path == nullptr
        ? ""
        : options.dspark_draft_path;
    if (draft_path.empty()) {
        status = "not_configured";
        return false;
    }
    if (params.n_gpu_layers == 0) {
        status = "gpu_offload_disabled";
        return false;
    }
    if (!params.rpc_servers.empty()) {
        status = "distributed_execution_unsupported";
        return false;
    }
    uint32_t dflash_block_size = 0;
    std::string dflash_status;
    if (model_path_dflash_draft_supported(params.model.path, draft_path, dflash_block_size, dflash_status)) {
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        params.speculative.draft.mparams.path = draft_path;
        params.speculative.draft.n_max = static_cast<int32_t>(dflash_block_size - 1);
        params.speculative.draft.n_min = 0;
        status = "enabled_dflash";
        return true;
    }
    if (dflash_status != "draft_not_dflash") {
        status = dflash_status;
        return false;
    }
    if (!has_local_cuda_device) {
        status = "local_cuda_unavailable";
        return false;
    }
    aci_dspark_target_metadata target_metadata;
    if (!model_path_dspark_target_supported(params.model.path, target_metadata, status)) {
        return false;
    }

    uint32_t block_size = 0;
    if (!model_path_dspark_draft_supported(draft_path, target_metadata, block_size, status)) {
        return false;
    }

    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    params.speculative.draft.mparams.path = draft_path;
    params.speculative.draft.n_max = static_cast<int32_t>(std::min<uint32_t>(block_size, 7));
    params.speculative.draft.n_min = 0;
    status = "enabled";
    return true;
}

static void configure_mtp_if_supported(common_params & params, const char * mtp_draft_path, int32_t n_rs_seq) {
    const int32_t n_draft = std::max(1, n_rs_seq);

    if (mtp_draft_path != nullptr && mtp_draft_path[0] != '\0') {
        params.speculative.draft.mparams.path = mtp_draft_path;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        params.speculative.draft.n_max = n_draft;
        params.speculative.draft.n_min = 0;
        return;
    }

    if (model_path_has_mtp_head(params.model.path)) {
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        params.speculative.draft.n_max = n_draft;
        params.speculative.draft.n_min = 0;
    }
}

static bool register_rpc_servers_for_batcher(const common_params & params, std::string & error) {
    if (params.rpc_servers.empty()) {
        return true;
    }

#ifdef GGML_USE_RPC
    for (const auto & server : split_csv(params.rpc_servers)) {
        ggml_backend_reg_t reg = ggml_backend_rpc_add_server(server.c_str());
        if (reg == nullptr) {
            error = "failed to register RPC server: " + server;
            return false;
        }
    }
    return true;
#else
    error = "RPC backend not available; build with GGML_RPC=ON";
    return false;
#endif
}

static bool register_rpc_ring_for_batcher(const common_params & params, uint32_t n_layers, std::string & error) {
    if (params.rpc_servers.empty() || params.rpc_topology != RPC_TOPOLOGY_RING) {
        return true;
    }

#if defined(GGML_USE_RPC) && defined(ACI_RPC_RING)
    if (!ggml_backend_rpc_init_ring(params.rpc_servers.c_str(), n_layers)) {
        error = "failed to initialize RPC ring topology";
        return false;
    }
    return true;
#else
    (void) n_layers;
#  ifndef GGML_USE_RPC
    error = "RPC ring topology requested but RPC backend is not available";
#  else
    error = "RPC ring topology requested but this build was compiled without ring support (rebuild with -DACI_RPC_RING=ON)";
#  endif
    return false;
#endif
}

common_params aci_batcher_common_params(
        const aci_batcher_params & input,
        const aci_batcher_prompt_state_options_v1 & options) {
    common_params params;
    params.model.path = input.model_path ? input.model_path : "";
    if (!params.model.path.empty()) {
        std::string model_alias = std::filesystem::path(params.model.path).filename().string();
        constexpr std::string_view gguf_suffix = ".gguf";
        if (model_alias.size() > gguf_suffix.size() &&
                model_alias.compare(model_alias.size() - gguf_suffix.size(), gguf_suffix.size(), gguf_suffix) == 0) {
            model_alias.resize(model_alias.size() - gguf_suffix.size());
        }
        if (!model_alias.empty()) {
            params.model_alias.insert(model_alias);
        }
    }
    params.mmproj.path = input.mmproj_path ? input.mmproj_path : "";
    params.mmproj_use_gpu = input.mmproj_use_gpu;
    // The embedded engine must never dial out for request-referenced media:
    // a remote image URL would make the node fetch attacker-chosen addresses
    // (SSRF + privacy leak). Inline base64 data: URLs only.
    params.media_remote_fetch = false;
    params.rpc_servers = input.rpc_servers ? input.rpc_servers : "";
    params.rpc_topology = input.rpc_topology == ACI_RPC_TOPOLOGY_RING ? RPC_TOPOLOGY_RING : RPC_TOPOLOGY_HUB;
    params.n_gpu_layers = input.n_gpu_layers;
    params.n_ctx = input.n_ctx;
    params.n_batch = input.n_batch;
    params.n_ubatch = input.n_ubatch;
    params.n_parallel = std::max(1, input.n_parallel);
    params.cpuparams.n_threads = input.n_threads;
    params.cpuparams_batch.n_threads = input.n_threads_batch;
    params.fit_params = input.fit_params;
    params.fit_params_strict = input.fit_params;
    params.fit_params_min_ctx = 2048;
    params.fit_params_target.assign(llama_max_devices(), input.memory_margin_bytes);
    params.fit_params_host_target = input.memory_margin_bytes;
    params.tensor_buft_overrides.assign(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    if (input.use_mmap) {
        params.load_mode = input.use_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
    } else if (input.use_mlock) {
        params.load_mode = LLAMA_LOAD_MODE_MLOCK;
    }
    params.check_tensors = input.check_tensors;
    params.flash_attn_type = input.flash_attn
        ? LLAMA_FLASH_ATTN_TYPE_AUTO
        : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.cache_type_k = static_cast<ggml_type>(input.cache_type_k);
    params.cache_type_v = static_cast<ggml_type>(input.cache_type_v);
    params.kv_unified = input.kv_unified;
    params.swa_full = input.swa_full;
    params.cont_batching = input.cont_batching;
    params.no_perf = false;
    params.cache_prompt = true;
    params.cache_idle_slots = options.cache_idle_slots != 0;
    params.cache_ram_mib = 0;
    params.cache_ram_bytes = static_cast<size_t>(options.prompt_cache_limit_bytes);
    params.n_ctx_checkpoints = 0;
    params.sleep_idle_seconds = -1;
    params.endpoint_slots = true;
    params.endpoint_metrics = false;
    configure_mtp_if_supported(params, input.mtp_draft_path, input.n_rs_seq);
    return params;
}

common_params aci_batcher_common_params(const aci_batcher_params & input) {
    return aci_batcher_common_params(input, aci_batcher_default_prompt_state_options_v1());
}

static bool emit_json_event(
        aci_stream_callback callback,
        void * user_data,
        const json & payload) {
    const std::string serialized = payload.dump();
    return callback(ACI_DELTA_JSON_EVENT, serialized.c_str(), -1, nullptr, user_data);
}

static bool emit_json_payload(
        aci_stream_callback callback,
        void * user_data,
        const std::string & payload) {
    return callback(ACI_DELTA_JSON_EVENT, payload.c_str(), -1, nullptr, user_data);
}

static bool emit_sse_events(
        const std::string & sse,
        aci_stream_callback callback,
        void * user_data) {
    size_t cursor = 0;
    while (cursor < sse.size()) {
        size_t next = sse.find("\n\n", cursor);
        const std::string block = sse.substr(cursor, next == std::string::npos ? std::string::npos : next - cursor);
        cursor = next == std::string::npos ? sse.size() : next + 2;

        std::string event_name;
        std::string data_payload;
        std::istringstream lines(block);
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.rfind("event: ", 0) == 0) {
                event_name = line.substr(7);
            } else if (line.rfind("data: ", 0) == 0) {
                if (!data_payload.empty()) {
                    data_payload.push_back('\n');
                }
                data_payload += line.substr(6);
            }
        }

        if (data_payload.empty() || data_payload == "[DONE]") {
            continue;
        }

        bool emitted = false;
        if (event_name.empty()) {
            emitted = emit_json_payload(callback, user_data, data_payload);
        } else {
            emitted = emit_json_event(callback, user_data, json {
                {"event", event_name},
                {"data", json::parse(data_payload)},
            });
        }
        if (!emitted) {
            return false;
        }
    }
    return true;
}

aci_batcher_params aci_batcher_default_params(void) {
    aci_batcher_params params {};
    params.model_path = nullptr;
    params.mmproj_path = nullptr;
    params.mtp_draft_path = nullptr;
    params.rpc_servers = nullptr;
    params.n_gpu_layers = -1;
    params.n_ctx = 0;
    params.n_batch = 2048;
    params.n_ubatch = 512;
    params.n_threads = -1;
    params.n_threads_batch = -1;
    params.n_parallel = 4;
    params.n_rs_seq = 4;
    params.cache_type_k = GGML_TYPE_F16;
    params.cache_type_v = GGML_TYPE_F16;
    params.memory_margin_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    params.rpc_topology = ACI_RPC_TOPOLOGY_HUB;
    params.fit_params = false;
    params.use_mmap = true;
    params.use_mlock = false;
    params.check_tensors = false;
    params.flash_attn = true;
    params.kv_unified = true;
    params.swa_full = false;
    params.cont_batching = true;
    params.mmproj_use_gpu = true;
    return params;
}

aci_batcher_prompt_state_options_v1 aci_batcher_default_prompt_state_options_v1(void) {
    aci_batcher_prompt_state_options_v1 options {};
    options.struct_size = sizeof(options);
    options.version = ACI_BATCHER_PROMPT_STATE_OPTIONS_VERSION_1;
    options.prompt_cache_limit_bytes = 0;
    options.cache_idle_slots = 0;
    options.max_checkpoints_per_slot = 0;
    return options;
}

aci_batcher_speculative_options_v1 aci_batcher_default_speculative_options_v1(void) {
    aci_batcher_speculative_options_v1 options {};
    options.struct_size = sizeof(options);
    options.version = ACI_BATCHER_SPECULATIVE_OPTIONS_VERSION_1;
    options.dspark_draft_path = nullptr;
    return options;
}

bool aci_batcher_validate_prompt_state_options(
        const aci_batcher_prompt_state_options_v1 * options,
        std::string & error) {
    if (options == nullptr) {
        error = "prompt-state options are null";
        return false;
    }
    if (options->struct_size < sizeof(aci_batcher_prompt_state_options_v1)) {
        error = "prompt-state options struct is too small";
        return false;
    }
    if (options->version != ACI_BATCHER_PROMPT_STATE_OPTIONS_VERSION_1) {
        error = "unsupported prompt-state options version";
        return false;
    }
    if (options->cache_idle_slots > 1) {
        error = "cache_idle_slots must be zero or one";
        return false;
    }
    if (options->max_checkpoints_per_slot != 0) {
        error = "embedded context checkpoints are not supported";
        return false;
    }
    if ((options->cache_idle_slots == 0) != (options->prompt_cache_limit_bytes == 0)) {
        error = "cache_idle_slots and prompt_cache_limit_bytes must be enabled or disabled together";
        return false;
    }
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        if (options->prompt_cache_limit_bytes > std::numeric_limits<size_t>::max()) {
            error = "prompt-cache byte limit exceeds the platform size range";
            return false;
        }
    }
    error.clear();
    return true;
}

bool aci_batcher_validate_speculative_options(
        const aci_batcher_speculative_options_v1 * options,
        std::string & error) {
    if (options == nullptr) {
        error = "speculative options are null";
        return false;
    }
    if (options->struct_size < sizeof(aci_batcher_speculative_options_v1)) {
        error = "speculative options struct is too small";
        return false;
    }
    if (options->version != ACI_BATCHER_SPECULATIVE_OPTIONS_VERSION_1) {
        error = "unsupported speculative options version";
        return false;
    }
    error.clear();
    return true;
}

aci_batcher * aci_batcher_init_with_options_v2(
        const aci_batcher_params * params_in,
        const aci_batcher_prompt_state_options_v1 * prompt_state_options,
        const aci_batcher_speculative_options_v1 * speculative_options) {
    if (params_in == nullptr || params_in->model_path == nullptr || params_in->model_path[0] == '\0') {
        return nullptr;
    }

    std::unique_ptr<aci_batcher> batcher(new aci_batcher());

    std::string error;
    if (!aci_batcher_validate_prompt_state_options(prompt_state_options, error)) {
        aci_batcher_set_error(batcher.get(), error);
        return batcher.release();
    }
    if (!aci_batcher_validate_speculative_options(speculative_options, error)) {
        aci_batcher_set_error(batcher.get(), error);
        return batcher.release();
    }

    batcher->params = aci_batcher_common_params(*params_in, *prompt_state_options);
    if (aci_laya_model_file(params_in->model_path)) {
        try {
            if (speculative_options->dspark_draft_path && speculative_options->dspark_draft_path[0]) {
                throw std::invalid_argument("Laya does not support DSpark");
            }
            batcher->laya = std::make_unique<aci_laya>(*params_in);
            batcher->decision_cache_limit_bytes = prompt_state_options->prompt_cache_limit_bytes;
            batcher->context_length = laya_model_hparams(batcher->laya->model.get()).max_len;
        } catch (const std::exception & e) {
            aci_batcher_set_error(batcher.get(), e.what());
        }
        return batcher.release();
    }
    const common_params fallback_params = batcher->params;
    const bool dspark_configured = aci_batcher_configure_dspark(
        batcher->params, *speculative_options, aci_batcher_has_local_cuda_device(), batcher->dspark_status);
    if (speculative_options->dspark_draft_path != nullptr &&
            speculative_options->dspark_draft_path[0] != '\0') {
        if (dspark_configured) {
            LOG_INF("%s: DSpark activation status: %s\n", __func__, batcher->dspark_status.c_str());
        } else {
            LOG_WRN("%s: DSpark disabled: %s\n", __func__, batcher->dspark_status.c_str());
        }
    }

    if (!register_rpc_servers_for_batcher(batcher->params, error)) {
        aci_batcher_set_error(batcher.get(), error);
        return batcher.release();
    }

    uint32_t n_layers = 0;
    if (batcher->params.rpc_topology == RPC_TOPOLOGY_RING &&
            !batcher->params.rpc_servers.empty() &&
            !model_path_layer_count(batcher->params.model.path, n_layers)) {
        aci_batcher_set_error(batcher.get(), "failed to read model layer count for RPC ring topology");
        return batcher.release();
    }
    if (!register_rpc_ring_for_batcher(
            batcher->params,
            n_layers,
            error)) {
        aci_batcher_set_error(batcher.get(), error);
        return batcher.release();
    }

    if (!batcher->ctx_server->load_model(batcher->params)) {
        if (!dspark_configured) {
            aci_batcher_set_error(batcher.get(), "server_context failed to load model");
            return batcher.release();
        }

        LOG_WRN("%s: DSpark load failed; retrying without DSpark\n", __func__);
        batcher->dspark_status = "load_failed_fallback";
        batcher->params = fallback_params;
        batcher->ctx_server = std::make_unique<server_context>();
        if (!batcher->ctx_server->load_model(batcher->params)) {
            aci_batcher_set_error(batcher.get(), "server_context failed to load model after DSpark fallback");
            return batcher.release();
        }
    }

    if (dspark_configured && batcher->dspark_status == "enabled") {
        batcher->speculative_mode = "dspark";
    } else if (dspark_configured && batcher->dspark_status == "enabled_dflash") {
        batcher->speculative_mode = "dflash";
    } else if (std::find(
            batcher->params.speculative.types.begin(),
            batcher->params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != batcher->params.speculative.types.end()) {
        batcher->speculative_mode = "mtp";
    }

    llama_context * ctx = batcher->ctx_server->get_llama_context();
    if (ctx == nullptr) {
        aci_batcher_set_error(batcher.get(), "server_context loaded without a context");
        return batcher.release();
    }

    batcher->context_length = llama_n_ctx(ctx);
    const auto meta = batcher->ctx_server->get_meta();
    batcher->supports_reasoning = meta.chat_params.enable_thinking;
    if (meta.chat_params.use_jinja) {
        const auto capabilities = common_chat_templates_reasoning_capabilities(meta.chat_params.tmpls.get());
        batcher->supports_reasoning = batcher->supports_reasoning || !capabilities.efforts.empty();
        json capabilities_json {
            { "efforts",       capabilities.efforts },
            { "defaultEffort", capabilities.default_effort ? json(*capabilities.default_effort) : json(nullptr) },
            { "canDisable",    capabilities.can_disable },
        };
        batcher->reasoning_capabilities_json = capabilities_json.dump();
    }
    batcher->supports_vision = meta.has_inp_image;
    batcher->supports_audio = meta.has_inp_audio;
    batcher->supports_video = meta.has_inp_video;
    batcher->routes = std::make_unique<server_routes>(batcher->params, *batcher->ctx_server);
    batcher->routes->update_meta(*batcher->ctx_server);
    batcher->loop_thread = std::thread([ptr = batcher.get()]() {
        ptr->ctx_server->start_loop();
    });

    return batcher.release();
}

aci_batcher * aci_batcher_init_with_options_v1(
        const aci_batcher_params * params_in,
        const aci_batcher_prompt_state_options_v1 * options) {
    const aci_batcher_speculative_options_v1 speculative_options =
        aci_batcher_default_speculative_options_v1();
    return aci_batcher_init_with_options_v2(params_in, options, &speculative_options);
}

aci_batcher * aci_batcher_init(const aci_batcher_params * params_in) {
    const aci_batcher_prompt_state_options_v1 options = aci_batcher_default_prompt_state_options_v1();
    return aci_batcher_init_with_options_v1(params_in, &options);
}

const char * aci_batcher_chat(
        aci_batcher * batcher,
        const char * request_json,
        aci_stream_callback callback,
        void * user_data) {
    return aci_batcher_chat_with_abort(
        batcher, request_json, callback, user_data, nullptr, nullptr);
}

const char * aci_batcher_chat_with_abort(
        aci_batcher * batcher,
        const char * request_json,
        aci_stream_callback callback,
        void * stream_user_data,
        aci_abort_callback abort_callback,
        void * abort_user_data) {
    if (batcher == nullptr || (!batcher->routes && !batcher->laya)) {
        return aci_strdup("{\"error\":\"aci_batcher is not initialized\"}");
    }
    if (request_json == nullptr) {
        return aci_strdup("{\"error\":\"request_json is null\"}");
    }

    // Register this call with the teardown drain. If free() has already started
    // tearing down, reject the call without touching routes/ctx_server. Otherwise
    // bump in_flight so free() will wait for us to return before it destroys the
    // batcher internals.
    {
        std::lock_guard<std::mutex> lk(batcher->drain_mu);
        if (batcher->shutting_down) {
            return aci_strdup("{\"error\":\"aci_batcher is shutting down\"}");
        }
        ++batcher->in_flight;
    }

    // RAII deregister: decrement in_flight on every exit path and wake free()
    // if we were the last in-flight call. This runs after the try/catch below
    // returns, so it covers normal return, exceptions, and early aborts.
    struct flight_guard {
        aci_batcher * b;
        ~flight_guard() {
            std::lock_guard<std::mutex> lk(b->drain_mu);
            if (--b->in_flight == 0) {
                b->drain_cv.notify_all();
            }
        }
    } guard { batcher };
    (void) guard;

    try {
        json body = json::parse(request_json);
        if (callback != nullptr) {
            body["stream"] = true;
        }

        std::atomic<bool> stopped { false };
        std::atomic<bool> aborted { false };
        auto should_stop = [&]() -> bool {
            if (aborted.load(std::memory_order_seq_cst)) {
                return true;
            }
            if (abort_callback != nullptr && abort_callback(abort_user_data)) {
                aborted.store(true, std::memory_order_seq_cst);
                return true;
            }
            return batcher->stopping.load(std::memory_order_seq_cst) ||
                   stopped.load(std::memory_order_seq_cst);
        };

        if (should_stop()) {
            return aci_strdup(aborted.load(std::memory_order_seq_cst)
                ? "{\"error\":\"aborted\"}"
                : "{\"error\":\"aci_batcher is shutting down\"}");
        }

        if (batcher->laya) {
            return aci_strdup(batcher->laya->chat(body, callback, stream_user_data, should_stop).dump());
        }

        server_http_req req {
            /* .params       = */ {},
            /* .headers      = */ {},
            /* .path         = */ body.value("__aci_response_format", std::string()) == "responses"
                ? "/v1/responses"
                : "/v1/chat/completions",
            /* .query_string = */ "",
            /* .body         = */ body.dump(),
            /* .files        = */ {},
            /* .should_stop  = */ should_stop,
        };

        server_http_res_ptr res = body.value("__aci_response_format", std::string()) == "responses"
            ? batcher->routes->post_responses_oai(req)
            : batcher->routes->post_chat_completions(req);

        if (aborted.load(std::memory_order_seq_cst)) {
            return aci_strdup("{\"error\":\"aborted\"}");
        }
        if (res == nullptr) {
            return aci_strdup("{\"error\":\"aci_batcher route returned null\"}");
        }

        if (callback == nullptr) {
            if (res->data.empty()) {
                return aci_strdup("{\"error\":\"aci_batcher route returned empty response\"}");
            }
            return aci_strdup(res->data);
        }

        if (res->status < 200 || res->status >= 300) {
            return aci_strdup(res->data.empty() ? "{\"error\":\"aci_batcher route failed\"}" : res->data);
        }

        if (res->next) {
            std::string chunk;
            while (true) {
                const bool has_next = res->next(chunk);
                if (!chunk.empty() && !emit_sse_events(chunk, callback, stream_user_data)) {
                    stopped.store(true, std::memory_order_seq_cst);
                    return aci_strdup("{\"error\":\"aborted\"}");
                }
                chunk.clear();
                if (!has_next) {
                    break;
                }
            }
        } else if (!res->data.empty() && !emit_sse_events(res->data, callback, stream_user_data)) {
            stopped.store(true, std::memory_order_seq_cst);
            return aci_strdup("{\"error\":\"aborted\"}");
        }

        if (aborted.load(std::memory_order_seq_cst)) {
            return aci_strdup("{\"error\":\"aborted\"}");
        }
        return aci_strdup("{\"ok\":true}");
    } catch (const std::exception & e) {
        aci_batcher_set_error(batcher, e.what());
        return aci_strdup(std::string("{\"error\":") + json(e.what()).dump() + "}");
    }
}

uint32_t aci_batcher_context_length(const aci_batcher * batcher) {
    return batcher ? batcher->context_length : 0;
}

bool aci_batcher_is_decision_model(const aci_batcher * batcher) {
    return batcher && batcher->laya != nullptr;
}

bool aci_batcher_supports_reasoning(const aci_batcher * batcher) {
    return batcher ? batcher->supports_reasoning : false;
}

const char * aci_batcher_reasoning_capabilities_json(const aci_batcher * batcher) {
    static constexpr char EMPTY_CAPABILITIES[] =
        R"({"efforts":[],"defaultEffort":null,"canDisable":false})";
    return batcher ? batcher->reasoning_capabilities_json.c_str() : EMPTY_CAPABILITIES;
}

bool aci_batcher_supports_vision(const aci_batcher * batcher) {
    return batcher ? batcher->supports_vision : false;
}

bool aci_batcher_supports_audio(const aci_batcher * batcher) {
    return batcher ? batcher->supports_audio : false;
}

bool aci_batcher_supports_video(const aci_batcher * batcher) {
    return batcher ? batcher->supports_video : false;
}

const char * aci_batcher_speculative_mode(const aci_batcher * batcher) {
    return batcher ? batcher->speculative_mode.c_str() : "none";
}

const char * aci_batcher_dspark_status(const aci_batcher * batcher) {
    return batcher ? batcher->dspark_status.c_str() : "not_initialized";
}

bool aci_batcher_get_prompt_state_stats_v1(
        const aci_batcher * batcher,
        aci_batcher_prompt_state_stats_v1 * stats) {
    if (stats == nullptr) {
        return false;
    }
    if (stats->struct_size < sizeof(aci_batcher_prompt_state_stats_v1) ||
            stats->version != ACI_BATCHER_PROMPT_STATE_STATS_VERSION_1) {
        return false;
    }
    if (batcher == nullptr) {
        return false;
    }

    const server_prompt_state_stats snapshot = batcher->ctx_server->get_prompt_state_stats();
    aci_batcher_prompt_state_stats_v1 result {};
    result.struct_size = sizeof(result);
    result.version = ACI_BATCHER_PROMPT_STATE_STATS_VERSION_1;
    result.prompt_cache_bytes = snapshot.prompt_cache.current_bytes;
    result.prompt_cache_limit_bytes = snapshot.prompt_cache.limit_bytes;
    if (batcher->laya) result.prompt_cache_limit_bytes = batcher->decision_cache_limit_bytes;
    result.live_checkpoint_bytes = snapshot.live_checkpoint_bytes;
    result.prompt_cache_entries = snapshot.prompt_cache.entries;
    result.prompt_cache_evictions = snapshot.prompt_cache.evictions;
    result.prompt_cache_oversized_rejections = snapshot.prompt_cache.oversized_rejections;
    result.prompt_cache_overflow_rejections = snapshot.prompt_cache.overflow_rejections;
    result.prompt_cache_allocation_failures = snapshot.prompt_cache.allocation_failures;
    result.kv_capacity_bytes = snapshot.kv_capacity_bytes;
    *stats = result;
    return true;
}

bool aci_batcher_write_kv_occupancy_stats_v1(const server_kv_occupancy_stats &   snapshot,
                                             aci_batcher_kv_occupancy_stats_v1 * stats) {
    if (stats == nullptr) {
        return false;
    }
    if (stats->struct_size < sizeof(aci_batcher_kv_occupancy_stats_v1) ||
        stats->version != ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1) {
        return false;
    }
    aci_batcher_kv_occupancy_stats_v1 result{};
    result.struct_size = sizeof(result);
    result.version     = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    switch (snapshot.availability) {
        case SERVER_KV_OCCUPANCY_UNAVAILABLE:
            result.availability = ACI_BATCHER_KV_OCCUPANCY_UNAVAILABLE;
            break;
        case SERVER_KV_OCCUPANCY_AVAILABLE:
            if (snapshot.capacity_cells == 0 || snapshot.occupied_cells > snapshot.capacity_cells) {
                result.availability = ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED;
                break;
            }
            result.availability   = ACI_BATCHER_KV_OCCUPANCY_AVAILABLE;
            result.occupied_cells = snapshot.occupied_cells;
            result.capacity_cells = snapshot.capacity_cells;
            break;
        case SERVER_KV_OCCUPANCY_UNSUPPORTED:
        default:
            result.availability = ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED;
            break;
    }
    *stats = result;
    return true;
}

bool aci_batcher_get_kv_occupancy_stats_v1(const aci_batcher * batcher, aci_batcher_kv_occupancy_stats_v1 * stats) {
    if (stats == nullptr || batcher == nullptr) {
        return false;
    }

    return aci_batcher_write_kv_occupancy_stats_v1(batcher->ctx_server->get_kv_occupancy_stats(), stats);
}

int32_t aci_batcher_count_text_tokens(aci_batcher * batcher, const char * text) {
    if (!batcher || !text) {
        return -1;
    }
    if (batcher->laya) {
        try {
            return static_cast<int32_t>(laya_tokenize(batcher->laya->model.get(), text).size());
        } catch (...) {
            return -1;
        }
    }
    llama_context * ctx = batcher->ctx_server->get_llama_context();
    if (ctx == nullptr) {
        return -1;
    }
    try {
        return static_cast<int32_t>(common_tokenize(ctx, text, true, false).size());
    } catch (...) {
        return -1;
    }
}

const char * aci_batcher_last_error(const aci_batcher * batcher) {
    if (!batcher) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(const_cast<aci_batcher *>(batcher)->error_mu);
    return batcher->last_error.empty() ? nullptr : batcher->last_error.c_str();
}

void aci_batcher_free(aci_batcher * batcher) {
    if (!batcher) {
        return;
    }
    // Signal in-flight chat calls to abort their generation ASAP. The should_stop
    // closure in aci_batcher_chat checks batcher->stopping every HTTP_POLLING_SECONDS
    // (1s), so this makes the drain below bounded rather than waiting for the full
    // generation to finish.
    batcher->stopping.store(true, std::memory_order_seq_cst);
    batcher->ctx_server->terminate();
    if (batcher->loop_thread.joinable()) {
        batcher->loop_thread.join();
    }
    // Drain in-flight aci_batcher_chat calls before destroying routes/ctx_server.
    // Set shutting_down so NEW chat calls reject themselves without touching the
    // internals, then wait until every already-running chat call has deregistered.
    // Without this, a chat thread still blocked in routes->post_chat_completions()
    // / rd.next() would touch freed routes/ctx_server once `delete batcher` runs.
    {
        std::unique_lock<std::mutex> lk(batcher->drain_mu);
        batcher->shutting_down = true;
        batcher->drain_cv.wait(lk, [&]() { return batcher->in_flight == 0; });
    }
    delete batcher;
}
