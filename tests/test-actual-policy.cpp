// Actual fork: unit tests for the actual-server engine policy module
// (tools/server/actual-policy.cpp, actual-engine.cpp): DSpark/DFlash qualification,
// speculative-mode reporting and the /metrics KV occupancy rule. Synthetic
// GGUFs, no model download.

#include "actual-engine.h"
#include "actual-policy.h"
#include "arg.h"

#include "gguf.h"
#include "llama.h"
#include "server-common.h"
#include "testing.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <string>
#include <vector>

struct temporary_gguf_file {
    std::filesystem::path path;

    temporary_gguf_file(
            const std::string & architecture,
            enum llama_ftype ftype,
            bool dspark_tensors,
            uint32_t block_size = 0,
            uint32_t embedding_length = 4,
            bool fc_tensor_only = false) {
        static std::atomic<uint64_t> sequence { 0 };
        path = std::filesystem::temp_directory_path() /
            ("aci-dspark-test-" + std::to_string(sequence.fetch_add(1)) + ".gguf");

        gguf_context * gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.architecture", architecture.c_str());
        gguf_set_val_u32(gguf, "general.file_type", static_cast<uint32_t>(ftype));
        const char * tokens[] = { "a", "b", "c", "d", "e", "f", "g", "h" };
        gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 8);
        if (architecture == "qwen3") {
            gguf_set_val_u32(gguf, "qwen3.embedding_length", embedding_length);
            gguf_set_val_u32(gguf, "qwen3.block_count", 4);
        } else if (architecture == "dflash") {
            const int32_t target_layers[] = { 1, 3 };
            gguf_set_val_u32(gguf, "dflash.embedding_length", embedding_length);
            gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 2);
        }
        if (block_size > 0) {
            gguf_set_val_u32(gguf, "dflash.block_size", block_size);
        }

        ggml_context * tensor_ctx = nullptr;
        if (fc_tensor_only) {
            ggml_init_params init_params {};
            init_params.mem_size = 8192;
            tensor_ctx = ggml_init(init_params);
            ggml_tensor * fc = ggml_new_tensor_2d(
                tensor_ctx, GGML_TYPE_F32, embedding_length * 2, embedding_length);
            ggml_set_name(fc, "fc.weight");
            gguf_add_tensor(gguf, fc);
        } else if (dspark_tensors) {
            ggml_init_params init_params {};
            init_params.mem_size = 8192;
            tensor_ctx = ggml_init(init_params);
            ggml_tensor * markov_w1 = ggml_new_tensor_2d(tensor_ctx, GGML_TYPE_F32, 2, 8);
            ggml_tensor * markov_w2 = ggml_new_tensor_2d(tensor_ctx, GGML_TYPE_F32, 2, 8);
            ggml_tensor * conf_proj = ggml_new_tensor_2d(
                tensor_ctx, GGML_TYPE_F32, embedding_length + 2, 1);
            ggml_tensor * fc = ggml_new_tensor_2d(
                tensor_ctx, GGML_TYPE_F32, embedding_length * 2, embedding_length);
            ggml_set_name(markov_w1, "markov_w1.weight");
            ggml_set_name(markov_w2, "markov_w2.weight");
            ggml_set_name(conf_proj, "conf_proj.weight");
            ggml_set_name(fc, "fc.weight");
            gguf_add_tensor(gguf, markov_w1);
            gguf_add_tensor(gguf, markov_w2);
            gguf_add_tensor(gguf, conf_proj);
            gguf_add_tensor(gguf, fc);
        }

        gguf_write_to_file(gguf, path.string().c_str(), false);
        if (tensor_ctx != nullptr) {
            ggml_free(tensor_ctx);
        }
        gguf_free(gguf);
    }

    ~temporary_gguf_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

static void test_aci_dspark_policy_is_fail_closed(testing & t) {
    temporary_gguf_file target("qwen3", LLAMA_FTYPE_MOSTLY_BF16, false);
    temporary_gguf_file draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);

    common_params params;
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;

    const std::string draft_path = draft.path.string();
    std::string status;

    t.assert_true("qualified CUDA target and DSpark draft enable DSpark",
                  aci_configure_dspark(params, draft_path, true, status));
    t.assert_equal("qualified DSpark status is enabled", std::string("enabled"), status);
    t.assert_equal("DSpark uses the trained seven-token block", 7, params.speculative.draft.n_max);
    t.assert_true("DSpark replaces the speculative type",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK });

    params = common_params {};
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("DSpark does not enable without local CUDA",
                  !aci_configure_dspark(params, draft_path, false, status));
    t.assert_equal("missing CUDA reports a stable reason", std::string("local_cuda_unavailable"), status);

    params.rpc_servers = "192.0.2.1:50052";
    t.assert_true("DSpark does not enable for distributed execution",
                  !aci_configure_dspark(params, draft_path, true, status));
    t.assert_equal("distributed execution reports a stable reason",
                   std::string("distributed_execution_unsupported"), status);
}

static void test_aci_dspark_metadata_is_qualified(testing & t) {
    temporary_gguf_file target("qwen3", LLAMA_FTYPE_MOSTLY_BF16, false);
    temporary_gguf_file quantized_target("qwen3", LLAMA_FTYPE_MOSTLY_Q4_K_M, false);
    temporary_gguf_file draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);
    temporary_gguf_file wrong_size_draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7, 2);
    temporary_gguf_file plain_dflash("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 7);

    const std::string draft_path = draft.path.string();
    const std::string plain_dflash_path = plain_dflash.path.string();

    common_params params;
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    std::string status;
    t.assert_true("unqualified target quantization keeps DSpark disabled",
                  !aci_configure_dspark(params, draft_path, true, status));
    t.assert_equal("unqualified quantization reports a stable reason",
                   std::string("target_quantization_unqualified"), status);

    params = common_params {};
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("plain DFlash metadata without its fc projection stays disabled",
                  !aci_configure_dspark(params, plain_dflash_path, true, status));
    t.assert_equal("an incomplete DFlash draft reports a stable reason",
                   std::string("target_draft_incompatible"), status);

    const std::string wrong_size_draft_path = wrong_size_draft.path.string();
    t.assert_true("a DSpark draft trained for a different target stays disabled",
                  !aci_configure_dspark(params, wrong_size_draft_path, true, status));
    t.assert_equal("target and draft mismatch reports a stable reason",
                   std::string("target_draft_incompatible"), status);
}

static void test_aci_plain_dflash_is_enabled_on_any_gpu(testing & t) {
    temporary_gguf_file quantized_target("qwen3", LLAMA_FTYPE_MOSTLY_Q4_K_M, false);
    temporary_gguf_file dflash("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 8, 4, true);
    temporary_gguf_file wrong_width("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 8, 2, true);
    temporary_gguf_file dspark("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);

    const std::string dflash_path = dflash.path.string();

    common_params params;
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    std::string status;
    t.assert_true("a DFlash draft enables on a quantized target without CUDA",
                  aci_configure_dspark(params, dflash_path, false, status));
    t.assert_equal("DFlash reports its own status", std::string("enabled_dflash"), status);
    t.assert_equal("DFlash drafts one less than its block", 7, params.speculative.draft.n_max);
    t.assert_true("DFlash replaces the speculative type",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH });

    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = 0;
    t.assert_true("DFlash needs GPU offload",
                  !aci_configure_dspark(params, dflash_path, true, status));
    t.assert_equal("CPU-only DFlash reports a stable reason", std::string("gpu_offload_disabled"), status);

    const std::string wrong_path = wrong_width.path.string();
    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("a DFlash draft for another target width stays disabled",
                  !aci_configure_dspark(params, wrong_path, false, status));
    t.assert_equal("width mismatch reports a stable reason", std::string("target_draft_incompatible"), status);

    const std::string dspark_path = dspark.path.string();
    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("a DSpark draft keeps the DSpark target rules",
                  !aci_configure_dspark(params, dspark_path, true, status));
    t.assert_equal("DSpark still rejects quantized targets",
                   std::string("target_quantization_unqualified"), status);
}

// the DSpark/DFlash load-failure retry must run without the block drafter
static void test_aci_dspark_fallback_drops_the_block_drafter(testing & t) {
    temporary_gguf_file target("qwen3", LLAMA_FTYPE_MOSTLY_Q4_K_M, false);
    temporary_gguf_file dflash("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 8, 4, true);

    common_params params;
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;
    params.aci_dspark_draft = dflash.path.string();
    std::string status;
    common_params fallback;
    t.assert_true("a qualified DFlash draft is configured",
                  aci_server_configure_speculative(params, status, fallback));
    t.assert_equal("the configured load uses DFlash", std::string("enabled_dflash"), status);
    t.assert_true("the configured load carries the block drafter",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH });
    t.assert_true("the fallback carries no block drafter",
                  std::find(fallback.speculative.types.begin(), fallback.speculative.types.end(),
                            COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) == fallback.speculative.types.end());
    t.assert_true("the fallback loads no draft model", !fallback.speculative.has_dft());
    t.assert_equal("the fallback reports no speculative mode", std::string("none"),
                   aci_speculative_mode(fallback, true, "load_failed_fallback"));
}

// the /props speculative_mode rule
static void test_aci_speculative_mode(testing & t) {
    common_params params;

    t.assert_equal("no speculative config reports none", std::string("none"),
                   aci_speculative_mode(params, false, "not_configured"));
    t.assert_equal("qualified DSpark reports dspark", std::string("dspark"),
                   aci_speculative_mode(params, true, "enabled"));
    t.assert_equal("qualified DFlash reports dflash", std::string("dflash"),
                   aci_speculative_mode(params, true, "enabled_dflash"));
    t.assert_equal("failed DSpark falls back to the remaining config", std::string("none"),
                   aci_speculative_mode(params, true, "load_failed_fallback"));

    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    t.assert_equal("an MTP configuration reports mtp", std::string("mtp"),
                   aci_speculative_mode(params, false, "not_configured"));
    t.assert_equal("a failed DSpark fallback keeps MTP visible", std::string("mtp"),
                   aci_speculative_mode(params, true, "load_failed_fallback"));
}

// the /metrics KV occupancy rule:
// 0 unavailable, 1 available, 2 unsupported (incl. capacity == 0 or
// occupied > capacity), with zeroed cells outside the available state
static void test_aci_metrics_kv_occupancy_rule(testing & t) {
    auto state_line = [](const std::string & metrics, const char * name) {
        // the metric line follows its # HELP / # TYPE lines; search after a newline
        const std::string prefix = std::string("\nllamacpp:") + name + " ";
        const auto begin = metrics.find(prefix);
        if (begin == std::string::npos) {
            return std::string("<missing>");
        }
        const auto end = metrics.find('\n', begin + 1);
        return metrics.substr(begin + prefix.size(), end - begin - prefix.size());
    };

    server_prompt_state_stats prompt;
    server_kv_occupancy_stats unavailable {};
    const std::string unavailable_metrics = aci_server_metrics_lines(prompt, unavailable);
    t.assert_equal("unavailable occupancy maps to state zero", std::string("0"),
                   state_line(unavailable_metrics, "kv_occupancy_state"));
    t.assert_equal("unavailable occupancy hides cells", std::string("0"),
                   state_line(unavailable_metrics, "kv_cells_occupied"));
    t.assert_equal("unavailable occupancy hides capacity", std::string("0"),
                   state_line(unavailable_metrics, "kv_cells_capacity"));

    server_kv_occupancy_stats unsupported { SERVER_KV_OCCUPANCY_UNSUPPORTED, 0, 0 };
    t.assert_equal("unsupported occupancy maps to state two", std::string("2"),
                   state_line(aci_server_metrics_lines(prompt, unsupported), "kv_occupancy_state"));

    server_kv_occupancy_stats malformed { SERVER_KV_OCCUPANCY_AVAILABLE, 9, 8 };
    const std::string malformed_metrics = aci_server_metrics_lines(prompt, malformed);
    t.assert_equal("malformed occupancy fails closed to state two", std::string("2"),
                   state_line(malformed_metrics, "kv_occupancy_state"));
    t.assert_equal("malformed occupancy hides cells", std::string("0"),
                   state_line(malformed_metrics, "kv_cells_occupied"));

    server_kv_occupancy_stats zero_capacity { SERVER_KV_OCCUPANCY_AVAILABLE, 0, 0 };
    t.assert_equal("zero capacity fails closed to state two", std::string("2"),
                   state_line(aci_server_metrics_lines(prompt, zero_capacity), "kv_occupancy_state"));

    server_kv_occupancy_stats available { SERVER_KV_OCCUPANCY_AVAILABLE, 9, 11 };
    const std::string available_metrics = aci_server_metrics_lines(prompt, available);
    t.assert_equal("available occupancy maps to state one", std::string("1"),
                   state_line(available_metrics, "kv_occupancy_state"));
    t.assert_equal("available occupancy reports cells", std::string("9"),
                   state_line(available_metrics, "kv_cells_occupied"));
    t.assert_equal("available occupancy reports capacity", std::string("11"),
                   state_line(available_metrics, "kv_cells_capacity"));
}

static void test_aci_metrics_prompt_cache_lines(testing & t) {
    server_prompt_state_stats prompt;
    prompt.prompt_cache.current_bytes = 111;
    prompt.prompt_cache.limit_bytes = 222;
    prompt.prompt_cache.entries = 3;
    prompt.prompt_cache.evictions = 4;
    prompt.prompt_cache.oversized_rejections = 5;
    prompt.prompt_cache.overflow_rejections = 6;
    prompt.prompt_cache.allocation_failures = 7;
    prompt.live_checkpoint_bytes = 8;
    prompt.kv_capacity_bytes = 9;

    const std::string metrics = aci_server_metrics_lines(prompt, server_kv_occupancy_stats {});
    const std::vector<std::pair<std::string, std::string>> expected = {
        { "llamacpp:prompt_cache_bytes", "111" },
        { "llamacpp:prompt_cache_limit_bytes", "222" },
        { "llamacpp:prompt_cache_entries", "3" },
        { "llamacpp:prompt_cache_evictions_total", "4" },
        { "llamacpp:prompt_cache_oversized_rejections_total", "5" },
        { "llamacpp:prompt_cache_overflow_rejections_total", "6" },
        { "llamacpp:prompt_cache_allocation_failures_total", "7" },
        { "llamacpp:live_checkpoint_bytes", "8" },
        { "llamacpp:kv_capacity_bytes", "9" },
    };
    for (const auto & [name, value] : expected) {
        const auto pos = metrics.find(name + " " + value + "\n");
        t.assert_true(name + " reports its value", pos != std::string::npos);
        const auto help = metrics.find("# HELP " + name + " ");
        t.assert_true(name + " carries a HELP line", help != std::string::npos);
    }
}

// the embedded-MTP-head auto rule and its --spec-auto off switch
static void test_aci_configure_mtp_auto(testing & t) {
    // a GGUF carrying an MTP head (any *.nextn_predict_layers key > 0)
    temporary_gguf_file with_head("llama", LLAMA_FTYPE_MOSTLY_F16, false);
    {
        gguf_context * gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.architecture", "llama");
        gguf_set_val_u32(gguf, "llama.nextn_predict_layers", 3);
        gguf_write_to_file(gguf, with_head.path.string().c_str(), false);
        gguf_free(gguf);
    }
    temporary_gguf_file plain("llama", LLAMA_FTYPE_MOSTLY_F16, false);

    common_params params;
    params.model.path = with_head.path.string();
    common_params_apply_mtp_defaults(params);
    t.assert_true("an MTP-headed model auto-enables draft-mtp",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
    t.assert_equal("the auto rule uses n_max 4", 4, params.speculative.draft.n_max);
    t.assert_equal("the auto rule uses n_min 0", 0, params.speculative.draft.n_min);

    // --spec-auto off disables the auto rule
    params = common_params {};
    params.model.path = with_head.path.string();
    params.aci_spec_auto = false;
    common_params_apply_mtp_defaults(params);
    t.assert_true("--spec-auto off keeps speculative decoding off",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_NONE });

    // an explicit block drafter suppresses the auto rule
    params = common_params {};
    params.model.path = with_head.path.string();
    params.aci_dspark_draft = "draft.gguf";
    common_params_apply_mtp_defaults(params);
    t.assert_true("--dspark-draft suppresses the MTP auto rule",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_NONE });

    // a plain model never auto-enables
    params = common_params {};
    params.model.path = plain.path.string();
    common_params_apply_mtp_defaults(params);
    t.assert_true("a model without an MTP head stays non-speculative",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_NONE });

    // an explicit config is never overwritten
    params = common_params {};
    params.model.path = with_head.path.string();
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    common_params_apply_mtp_defaults(params);
    t.assert_true("an explicit speculative config is left alone",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_NGRAM_MOD });

    // the explicit sidecar drafter (--mtp-draft), through the argument parser
    params = common_params {};
    {
        std::vector<std::string> args = { "test", "--mtp-draft", "sidecar-mtp.gguf" };
        std::vector<char *> argv;
        for (auto & arg : args) {
            argv.push_back(arg.data());
        }
        t.assert_true("--mtp-draft parses", common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
    }
    t.assert_true("--mtp-draft configures draft-mtp",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
    t.assert_equal("--mtp-draft sets the draft path", std::string("sidecar-mtp.gguf"),
                   params.speculative.draft.mparams.path);
    t.assert_equal("--mtp-draft uses n_max 4", 4, params.speculative.draft.n_max);
    t.assert_equal("--mtp-draft uses n_min 0", 0, params.speculative.draft.n_min);
}

static void test_aci_gpu_layers(testing & t) {
    const aci_gpu_layers all = aci_server_gpu_layers(42, -1);
    t.assert_equal("auto offload places every layer", 43, all.offloaded);
    t.assert_equal("total counts the output layer", 43, all.total);
    t.assert_equal("a fitted count is reported as is", 30, aci_server_gpu_layers(42, 30).offloaded);
    t.assert_equal("an oversized count is clamped", 43, aci_server_gpu_layers(42, 999).offloaded);
    t.assert_equal("cpu-only reports none", 0, aci_server_gpu_layers(42, 0).offloaded);
}

int main() {
    testing t;

    t.test("ACI DSpark policy fails closed", test_aci_dspark_policy_is_fail_closed);
    t.test("ACI DSpark metadata is qualified", test_aci_dspark_metadata_is_qualified);
    t.test("ACI enables plain DFlash on any GPU", test_aci_plain_dflash_is_enabled_on_any_gpu);
    t.test("ACI DSpark fallback drops the block drafter", test_aci_dspark_fallback_drops_the_block_drafter);
    t.test("ACI speculative mode mapping", test_aci_speculative_mode);
    t.test("ACI metrics KV occupancy rule", test_aci_metrics_kv_occupancy_rule);
    t.test("ACI metrics prompt cache lines", test_aci_metrics_prompt_cache_lines);
    t.test("ACI MTP auto rule", test_aci_configure_mtp_auto);
    t.test("ACI GPU layer report", test_aci_gpu_layers);

    if (t.failures > 0) {
        return 1;
    }
    return 0;
}
