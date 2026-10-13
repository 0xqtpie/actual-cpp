#include "../src/llama-memory.h"
#include "aci-batcher.h"
#include "fit.h"
#include "gguf.h"
#include "oaicompat.h"
#include "server-common.h"
#include "server-context.h"
#include "server-task.h"
#include "speculative.h"
#include "testing.h"

#include "../src/llama-memory.h"

#include <atomic>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static std::vector<std::string> event_names(const json & events) {
    std::vector<std::string> names;
    for (const auto & event : events) {
        names.push_back(event.at("event").get<std::string>());
    }
    return names;
}

static bool contains_event(const json & events, const std::string & name) {
    for (const auto & event : events) {
        if (event.at("event") == name) {
            return true;
        }
    }
    return false;
}

static server_prompt prompt_with_token(llama_token token) {
    server_prompt prompt;
    prompt.tokens.push_back(token);
    return prompt;
}

constexpr size_t prompt_cache_test_limit = 1024 * 1024;

struct prompt_cache_io_state {
    server_prompt_cache * cache;
    llama_context * ctx_tgt;
    llama_context * ctx_dft;
    int set_tgt = 0;
    int set_dft = 0;
    int clear_tgt = 0;
    int clear_dft = 0;
    bool target_present_during_draft = false;
};

static size_t prompt_cache_set_data(
        void * user_data,
        llama_context * ctx,
        const uint8_t *,
        size_t size,
        llama_seq_id,
        llama_state_seq_flags) {
    auto & state = *static_cast<prompt_cache_io_state *>(user_data);
    if (ctx == state.ctx_tgt) {
        state.set_tgt++;
        return size;
    }

    state.set_dft++;
    state.target_present_during_draft = !state.cache->states.front().data.main.empty();
    return size - 1;
}

static void prompt_cache_clear_seq(void * user_data, llama_context * ctx, llama_seq_id) {
    auto & state = *static_cast<prompt_cache_io_state *>(user_data);
    if (ctx == state.ctx_tgt) {
        state.clear_tgt++;
    } else if (ctx == state.ctx_dft) {
        state.clear_dft++;
    }
}

static void test_prompt_cache_evicts_before_allocating(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);

    server_prompt first = prompt_with_token(1);
    t.assert_true("first cache entry must allocate", cache.alloc(first, 700 * 1024, 0) != nullptr);

    server_prompt second = prompt_with_token(2);
    t.assert_true("second cache entry must allocate", cache.alloc(second, 700 * 1024, 0) != nullptr);

    t.assert_equal("cache must evict before returning the replacement", size_t(1), cache.states.size());
    t.assert_true("cache allocation must never return above its byte limit", cache.size() <= prompt_cache_test_limit);
    t.assert_equal("the replacement must be the retained cache entry", llama_token(2), cache.states.front().prompt.tokens[0]);
}

struct prompt_cache_reservation_observation {
    server_prompt_cache * cache = nullptr;
    bool called = false;
    size_t reserved_bytes = 0;
    size_t limit_bytes = 0;
    size_t retained_entries = 0;
};

static void prompt_cache_on_reserved(void * user_data, size_t reserved_bytes, size_t limit_bytes) {
    auto & observation = *static_cast<prompt_cache_reservation_observation *>(user_data);
    observation.called = true;
    observation.reserved_bytes = reserved_bytes;
    observation.limit_bytes = limit_bytes;
    observation.retained_entries = observation.cache->states.size();
}

static void test_prompt_cache_reserves_within_limit_before_allocation(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);
    t.assert_true("setup cache entry must allocate",
                  cache.alloc(prompt_with_token(1), 700 * 1024, 0) != nullptr);

    prompt_cache_reservation_observation observation { &cache };
    server_prompt_cache_alloc_io io { &observation, prompt_cache_on_reserved };
    t.assert_true("replacement cache entry must allocate",
                  cache.alloc(prompt_with_token(2), 700 * 1024, 0, &io) != nullptr);

    t.assert_true("allocation hook must observe the transient reservation", observation.called);
    t.assert_equal("allocation must observe the configured byte limit",
                   prompt_cache_test_limit, observation.limit_bytes);
    t.assert_true("transient reservation must never exceed the byte limit",
                  observation.reserved_bytes <= observation.limit_bytes);
    t.assert_equal("the previous entry must be evicted before the replacement allocation",
                   size_t(0), observation.retained_entries);
    t.assert_true("the transient reservation must include retained allocation overhead",
                  observation.reserved_bytes > 700 * 1024);
    t.assert_true("the final retained capacity must fit within its transient reservation",
                  cache.size() <= observation.reserved_bytes);
}

static void test_prompt_cache_rejects_size_overflow(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);
    server_prompt prompt = prompt_with_token(1);

    t.assert_true("overflowing target and draft sizes must be rejected",
                  cache.alloc(prompt, std::numeric_limits<size_t>::max(), 1) == nullptr);

    const server_prompt_cache_stats stats = cache.get_stats();
    t.assert_equal("overflow rejection must leave no retained bytes", uint64_t(0), stats.current_bytes);
    t.assert_equal("overflow rejection must leave no entries", uint64_t(0), stats.entries);
    t.assert_equal("overflow rejection must be observable", uint64_t(1), stats.overflow_rejections);
}

static void test_prompt_cache_catches_vector_length_failure(testing & t) {
    server_prompt_cache cache(0, 0);
    server_prompt prompt = prompt_with_token(1);
    const size_t impossible_size = std::vector<uint8_t>().max_size() / 2 + 1;

    t.assert_true("an impossible vector length must fail without escaping an exception",
                  cache.alloc(prompt, impossible_size, 0) == nullptr);

    const server_prompt_cache_stats stats = cache.get_stats();
    t.assert_equal("failed allocation must release its transient reservation", uint64_t(0), stats.current_bytes);
    t.assert_equal("failed allocation must leave no entries", uint64_t(0), stats.entries);
    t.assert_equal("length failure must be observable", uint64_t(1), stats.allocation_failures);
}

static void test_prompt_cache_stats_track_limits_and_evictions(testing & t) {
    constexpr size_t stats_limit = 512 * 1024;
    constexpr size_t state_size = 256 * 1024;
    server_prompt_cache cache(stats_limit, 0);
    t.assert_true("first stats entry must allocate",
                  cache.alloc(prompt_with_token(1), state_size, 0) != nullptr);
    t.assert_true("replacement stats entry must allocate",
                  cache.alloc(prompt_with_token(2), state_size, 0) != nullptr);
    t.assert_true("oversized stats entry must be rejected",
                  cache.alloc(prompt_with_token(3), stats_limit, 0) == nullptr);

    const server_prompt_cache_stats stats = cache.get_stats();
    t.assert_true("stats must include retained allocation capacity and overhead",
                  stats.current_bytes > state_size);
    t.assert_equal("stats must match the retained entry accounting",
                   uint64_t(cache.states.front().accounted_size), stats.current_bytes);
    t.assert_equal("stats must report the effective limit", uint64_t(stats_limit), stats.limit_bytes);
    t.assert_equal("stats must report retained entries", uint64_t(1), stats.entries);
    t.assert_equal("stats must count pre-allocation evictions", uint64_t(1), stats.evictions);
    t.assert_equal("stats must count oversized rejections", uint64_t(1), stats.oversized_rejections);
    t.assert_equal("stats must not invent overflow rejections", uint64_t(0), stats.overflow_rejections);
    t.assert_equal("stats must not invent allocation failures", uint64_t(0), stats.allocation_failures);
}

static void test_prompt_cache_accounts_all_retained_allocations(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);
    server_prompt prompt = prompt_with_token(1);
    for (llama_token token = 2; token < 130; ++token) {
        prompt.tokens.push_back(token);
    }

    common_prompt_checkpoint checkpoint {};
    checkpoint.data_tgt.resize(1024);
    checkpoint.data_dft.resize(2048);
    checkpoint.data_spec.resize(4096);
    prompt.checkpoints.push_back(std::move(checkpoint));

    t.assert_true("fully accounted cache entry must allocate",
                  cache.alloc(prompt, 8192, 4096) != nullptr);

    const server_prompt_cache_state & retained = cache.states.front();
    const common_prompt_checkpoint & retained_checkpoint = retained.prompt.checkpoints.front();
    const size_t retained_payload =
        retained.data.main.capacity() +
        retained.data.drft.capacity() +
        retained.prompt.tokens.capacity() * sizeof(llama_token) +
        retained_checkpoint.data_tgt.capacity() +
        retained_checkpoint.data_dft.capacity() +
        retained_checkpoint.data_spec.capacity();

    t.assert_true("cache accounting must include every retained vector capacity",
                  retained.accounted_size >= retained_payload);
    t.assert_true("cache accounting must include list nodes and allocator overhead",
                  retained.accounted_size > retained_payload);
    t.assert_equal("published bytes must equal retained capacity accounting",
                   retained.accounted_size, cache.size());
    t.assert_true("fully accounted entry must remain under the configured cap",
                  cache.size() <= prompt_cache_test_limit);
}

static void test_prompt_cache_rejects_unaccountable_media(testing & t) {
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    server_prompt prompt;
    prompt.tokens = server_tokens(chunks, true);
    t.assert_true("media test prompt must contain a cloned media payload",
                  prompt.tokens.has_media());

    server_prompt_cache cache(prompt_cache_test_limit, 0);
    prompt_cache_reservation_observation observation { &cache };
    server_prompt_cache_alloc_io io { &observation, prompt_cache_on_reserved };
    t.assert_true("media prompt must be rejected before an unbounded clone",
                  cache.alloc(prompt, 1024, 0, &io) == nullptr);
    t.assert_true("media rejection must happen before reserving or allocating cache bytes",
                  !observation.called);

    const server_prompt_cache_stats stats = cache.get_stats();
    t.assert_equal("media rejection must retain no cache bytes", uint64_t(0), stats.current_bytes);
    t.assert_equal("media rejection must retain no cache entries", uint64_t(0), stats.entries);
    t.assert_equal("media rejection must be observable", uint64_t(1), stats.oversized_rejections);
}

static void test_prompt_cache_rejects_oversized_entry(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);

    server_prompt retained = prompt_with_token(1);
    t.assert_true("baseline cache entry must allocate", cache.alloc(retained, 128 * 1024, 0) != nullptr);

    server_prompt oversized = prompt_with_token(2);
    t.assert_true("oversized cache entry must be rejected before allocation",
                  cache.alloc(oversized, prompt_cache_test_limit + 1, 0) == nullptr);
    t.assert_equal("oversized rejection must not disturb the existing entry", size_t(1), cache.states.size());
    t.assert_equal("existing entry must remain after oversized rejection", llama_token(1),
                   cache.states.front().prompt.tokens[0]);
    t.assert_true("oversized rejection must preserve the hard cache limit", cache.size() <= prompt_cache_test_limit);
}

static void test_prompt_cache_counts_checkpoints_toward_limit(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);
    server_prompt prompt = prompt_with_token(1);

    common_prompt_checkpoint checkpoint{};
    checkpoint.data_tgt.resize(400 * 1024);
    prompt.checkpoints.push_back(std::move(checkpoint));

    t.assert_true("entry with over-limit state and checkpoints must be rejected before allocation",
                  cache.alloc(prompt, 700 * 1024, 0) == nullptr);
    t.assert_true("rejected checkpoint state must not enter the cache", cache.states.empty());
}

static void test_prompt_cache_update_evicts_last_oversized_entry(testing & t) {
    server_prompt_cache cache(0, 0);
    server_prompt oversized = prompt_with_token(1);
    t.assert_true("unlimited cache must accept the setup entry",
                  cache.alloc(oversized, prompt_cache_test_limit + 1, 0) != nullptr);

    cache.limit_size.store(prompt_cache_test_limit, std::memory_order_release);

    cache.update();

    t.assert_true("cache update must not retain an oversized final entry", cache.states.empty());
    t.assert_equal("cache must be empty after oversized eviction", size_t(0), cache.size());
}

static void test_prompt_cache_draft_restore_failure_discards_state(testing & t) {
    server_prompt_cache cache(prompt_cache_test_limit, 0);
    server_prompt cached = prompt_with_token(1);
    cached.checkpoints.emplace_back().data_tgt.resize(16);
    t.assert_true("cache restore setup must allocate", cache.alloc(cached, 64, 32) != nullptr);

    server_prompt destination;
    server_tokens requested;
    requested.push_back(1);
    requested.push_back(2);

    int target_marker = 0;
    int draft_marker = 0;
    auto * ctx_tgt = reinterpret_cast<llama_context *>(&target_marker);
    auto * ctx_dft = reinterpret_cast<llama_context *>(&draft_marker);

    prompt_cache_io_state state { &cache, ctx_tgt, ctx_dft };
    server_prompt_cache_io io {
        &state,
        prompt_cache_set_data,
        prompt_cache_clear_seq,
    };

    t.assert_true("draft short write must fail the cache restore",
                  !cache.load(destination, requested, ctx_tgt, ctx_dft, 0, &io));
    t.assert_true("target bytes must remain owned until draft restore succeeds",
                  state.target_present_during_draft);
    t.assert_equal("target state must be restored once", 1, state.set_tgt);
    t.assert_equal("draft state must be restored once", 1, state.set_dft);
    t.assert_equal("failed restore must clear the target sequence", 1, state.clear_tgt);
    t.assert_equal("failed restore must clear the draft sequence", 1, state.clear_dft);
    t.assert_true("failed restore must evict the poisoned cache entry", cache.states.empty());
    t.assert_equal("failed restore must not publish cached tokens", 0, destination.n_tokens());

    const int set_calls = state.set_tgt + state.set_dft;
    t.assert_true("a lookup after eviction must safely fall back", cache.load(destination, requested, ctx_tgt, ctx_dft, 0, &io));
    t.assert_equal("a lookup after eviction must not retry poisoned bytes", set_calls, state.set_tgt + state.set_dft);
}

static void test_prompt_clear_releases_checkpoint_state(testing & t) {
    server_prompt prompt = prompt_with_token(1);

    common_prompt_checkpoint checkpoint{};
    checkpoint.data_tgt.resize(256);
    checkpoint.data_dft.resize(128);
    checkpoint.data_spec.resize(64);
    prompt.checkpoints.push_back(std::move(checkpoint));

    t.assert_true("prompt must own checkpoint state before clear", prompt.checkpoints.front().size() > 0);
    prompt.clear();

    t.assert_equal("prompt clear must release tokens", 0, prompt.n_tokens());
    t.assert_true("prompt clear must release checkpoint blobs", prompt.checkpoints.empty());
}

static void test_speculative_fit_uses_draft_load_params(testing & t) {
    common_params params;
    params.model.path                                  = "target.gguf";
    params.n_parallel                                  = 4;
    params.speculative.draft.mparams.path              = "draft.gguf";
    params.speculative.draft.n_gpu_layers              = 17;
    params.speculative.draft.cache_type_k              = GGML_TYPE_Q8_0;
    params.speculative.draft.cache_type_v              = GGML_TYPE_Q4_0;
    params.speculative.draft.cpuparams.n_threads       = 3;
    params.speculative.draft.cpuparams_batch.n_threads = 5;

    const common_params draft = common_base_params_to_speculative(params);

    t.assert_equal("draft fitting must use the draft model path", std::string("draft.gguf"), draft.model.path);
    t.assert_equal("draft fitting must use the draft GPU layer count", 17, draft.n_gpu_layers);
    t.assert_equal("draft fitting must use the draft K cache type", GGML_TYPE_Q8_0, draft.cache_type_k);
    t.assert_equal("draft fitting must use the draft V cache type", GGML_TYPE_Q4_0, draft.cache_type_v);
    t.assert_equal("draft fitting must use draft inference threads", 3, draft.cpuparams.n_threads);
    t.assert_equal("draft fitting must use draft batch threads", 5, draft.cpuparams_batch.n_threads);
    t.assert_equal("draft fitting must reserve target parallel outputs", 4, draft.n_outputs_max);
}

static void test_aci_batcher_embedded_state_is_disabled(testing & t) {
    static_assert(sizeof(void *) != 8 || sizeof(aci_batcher_params) == 96,
                  "aci_batcher_params is a frozen legacy ABI");
    static_assert(sizeof(aci_batcher_prompt_state_options_v1) == 24,
                  "prompt-state options v1 must have a fixed C layout");
    static_assert(sizeof(aci_batcher_prompt_state_stats_v1) == 80,
                  "prompt-state stats v1 must have a fixed C layout");
    static_assert(sizeof(aci_batcher_kv_occupancy_stats_v1) == 32,
                  "KV occupancy stats v1 must have a fixed C layout");
    static_assert(ACI_BATCHER_KV_OCCUPANCY_UNAVAILABLE == 0,
                  "zeroed KV occupancy snapshots must be unavailable");
    static_assert(ACI_BATCHER_KV_OCCUPANCY_AVAILABLE == 1 &&
                  ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED == 2,
                  "KV occupancy availability values must remain fixed");
    t.assert_equal("null batchers must expose stable empty reasoning capabilities",
                   std::string(R"({"efforts":[],"defaultEffort":null,"canDisable":false})"),
                   std::string(aci_batcher_reasoning_capabilities_json(nullptr)));

    aci_batcher_params input{};
    input.fit_params = true;
    input.memory_margin_bytes = 1234;
    const common_params params = aci_batcher_common_params(input);

    t.assert_true("embedded batcher must not cache idle slot state", !params.cache_idle_slots);
    t.assert_equal("embedded batcher must disable the host prompt cache", 0, params.cache_ram_mib);
    t.assert_equal("embedded batcher must not retain context checkpoints", 0, params.n_ctx_checkpoints);
    t.assert_true("embedded parameter fitting must fail closed", params.fit_params_strict);
    t.assert_equal("embedded fitting must allocate the complete tensor override buffer",
                   llama_max_tensor_buft_overrides(), params.tensor_buft_overrides.size());
    t.assert_equal("embedded fitting must reserve the configured independent host margin",
                   size_t(1234), params.fit_params_host_target);
    t.assert_true("embedded tensor overrides must start terminated",
                  params.tensor_buft_overrides.back().pattern == nullptr &&
                      params.tensor_buft_overrides.back().buft == nullptr);

    const aci_batcher_prompt_state_options_v1 options = aci_batcher_default_prompt_state_options_v1();
    t.assert_equal("legacy prompt-state options must report their complete size",
                   uint32_t(sizeof(options)), options.struct_size);
    t.assert_equal("legacy prompt-state options must use version one",
                   uint32_t(ACI_BATCHER_PROMPT_STATE_OPTIONS_VERSION_1), options.version);
    t.assert_equal("legacy batcher delegation must keep the prompt cache off",
                   uint64_t(0), options.prompt_cache_limit_bytes);
    t.assert_equal("legacy batcher delegation must keep idle-slot caching off",
                   uint32_t(0), options.cache_idle_slots);
    t.assert_equal("legacy batcher delegation must keep checkpoints off",
                   uint32_t(0), options.max_checkpoints_per_slot);
}

static void test_aci_batcher_prompt_state_options_are_bounded(testing & t) {
    aci_batcher_params input{};
    aci_batcher_prompt_state_options_v1 options = aci_batcher_default_prompt_state_options_v1();
    options.prompt_cache_limit_bytes = 4097;
    options.cache_idle_slots = 1;

    std::string error;
    t.assert_true("a byte-capped prompt cache must be accepted",
                  aci_batcher_validate_prompt_state_options(&options, error));

    const common_params params = aci_batcher_common_params(input, options);
    t.assert_equal("embedded cache must preserve the exact byte cap", size_t(4097), params.cache_ram_bytes);
    t.assert_equal("exact-byte cache options must not use the MiB compatibility field", 0, params.cache_ram_mib);
    t.assert_true("bounded options must enable idle-slot caching", params.cache_idle_slots);
    t.assert_equal("embedded checkpoints must remain disabled", 0, params.n_ctx_checkpoints);

    options.max_checkpoints_per_slot = 1;
    t.assert_true("nonzero embedded checkpoints must be rejected",
                  !aci_batcher_validate_prompt_state_options(&options, error));
    t.assert_true("checkpoint rejection must report a reason", !error.empty());

    options.max_checkpoints_per_slot = 0;
    options.prompt_cache_limit_bytes = 0;
    t.assert_true("idle-slot caching without a byte cap must be rejected",
                  !aci_batcher_validate_prompt_state_options(&options, error));

    options.cache_idle_slots = 0;
    options.prompt_cache_limit_bytes = 1;
    t.assert_true("a byte cap without idle-slot caching must be rejected",
                  !aci_batcher_validate_prompt_state_options(&options, error));

    options.prompt_cache_limit_bytes = 0;
    options.version++;
    t.assert_true("unknown prompt-state option versions must be rejected",
                  !aci_batcher_validate_prompt_state_options(&options, error));

    aci_batcher_prompt_state_stats_v1 stats {};
    stats.struct_size = sizeof(stats) - 1;
    stats.version = ACI_BATCHER_PROMPT_STATE_STATS_VERSION_1;
    stats.kv_capacity_bytes = 42;
    t.assert_true("undersized stats snapshots must be rejected before writing",
                  !aci_batcher_get_prompt_state_stats_v1(nullptr, &stats));
    t.assert_equal("rejected stats snapshots must remain untouched", uint64_t(42), stats.kv_capacity_bytes);

    stats.struct_size = sizeof(stats);
    stats.version++;
    stats.kv_capacity_bytes = 43;
    t.assert_true("unknown stats versions must be rejected before writing",
                  !aci_batcher_get_prompt_state_stats_v1(nullptr, &stats));
    t.assert_equal("version-rejected stats snapshots must remain untouched", uint64_t(43), stats.kv_capacity_bytes);

    aci_batcher_kv_occupancy_stats_v1 occupancy{};
    occupancy.struct_size    = sizeof(occupancy) - 1;
    occupancy.version        = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    occupancy.occupied_cells = 44;
    t.assert_true("undersized occupancy snapshots must be rejected before writing",
                  !aci_batcher_get_kv_occupancy_stats_v1(nullptr, &occupancy));
    t.assert_equal("rejected occupancy snapshots must remain untouched", uint64_t(44), occupancy.occupied_cells);

    occupancy.struct_size = sizeof(occupancy);
    occupancy.version++;
    occupancy.capacity_cells = 45;
    t.assert_true("unknown occupancy versions must be rejected before writing",
                  !aci_batcher_get_kv_occupancy_stats_v1(nullptr, &occupancy));
    t.assert_equal("version-rejected occupancy snapshots must remain untouched", uint64_t(45),
                   occupancy.capacity_cells);
}

static void test_kv_occupancy_abi_contract(testing & t) {
    t.assert_true("null occupancy output must be rejected", !aci_batcher_get_kv_occupancy_stats_v1(nullptr, nullptr));

    aci_batcher_kv_occupancy_stats_v1 occupancy{
        uint32_t(sizeof(occupancy)), ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1, 77, 88, 99, 100,
    };
    t.assert_true("null batcher must be rejected before writing",
                  !aci_batcher_get_kv_occupancy_stats_v1(nullptr, &occupancy));
    t.assert_equal("null batcher must preserve availability", uint32_t(77), occupancy.availability);
    t.assert_equal("null batcher must preserve reserved", uint32_t(88), occupancy.reserved);
    t.assert_equal("null batcher must preserve occupied cells", uint64_t(99), occupancy.occupied_cells);
    t.assert_equal("null batcher must preserve capacity cells", uint64_t(100), occupancy.capacity_cells);

    aci_batcher_params params                           = aci_batcher_default_params();
    params.model_path                                   = "unused.gguf";
    aci_batcher_prompt_state_options_v1 invalid_options = aci_batcher_default_prompt_state_options_v1();
    invalid_options.version++;
    aci_batcher * batcher = aci_batcher_init_with_options_v1(&params, &invalid_options);
    t.assert_true("invalid initialization options must still return a batcher error handle", batcher != nullptr);
    if (batcher == nullptr) {
        return;
    }

    occupancy             = {};
    occupancy.struct_size = sizeof(occupancy);
    occupancy.version     = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    t.assert_true("valid unavailable occupancy requests must succeed",
                  aci_batcher_get_kv_occupancy_stats_v1(batcher, &occupancy));
    t.assert_equal("uninitialized batchers must report unavailable occupancy",
                   uint32_t(ACI_BATCHER_KV_OCCUPANCY_UNAVAILABLE), occupancy.availability);
    t.assert_equal("unavailable occupancy must not expose occupied cells", uint64_t(0), occupancy.occupied_cells);
    t.assert_equal("unavailable occupancy must not expose capacity cells", uint64_t(0), occupancy.capacity_cells);
    t.assert_equal("the ABI reserved field must be cleared", uint32_t(0), occupancy.reserved);
    aci_batcher_free(batcher);

    occupancy             = {};
    occupancy.struct_size = sizeof(occupancy);
    occupancy.version     = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    const server_kv_occupancy_stats unsupported{ SERVER_KV_OCCUPANCY_UNSUPPORTED, 0, 0 };
    t.assert_true("valid unsupported occupancy snapshots must succeed",
                  aci_batcher_write_kv_occupancy_stats_v1(unsupported, &occupancy));
    t.assert_equal("unsupported occupancy must remain explicit in the ABI",
                   uint32_t(ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED), occupancy.availability);
    t.assert_equal("unsupported ABI snapshots must not expose occupied cells", uint64_t(0), occupancy.occupied_cells);
    t.assert_equal("unsupported ABI snapshots must not expose capacity cells", uint64_t(0), occupancy.capacity_cells);

    occupancy             = {};
    occupancy.struct_size = sizeof(occupancy);
    occupancy.version     = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    const server_kv_occupancy_stats malformed{ SERVER_KV_OCCUPANCY_AVAILABLE, 9, 8 };
    t.assert_true("malformed internal snapshots must be normalized",
                  aci_batcher_write_kv_occupancy_stats_v1(malformed, &occupancy));
    t.assert_equal("malformed internal snapshots must fail closed", uint32_t(ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED),
                   occupancy.availability);
    t.assert_equal("malformed ABI snapshots must not expose occupied cells", uint64_t(0), occupancy.occupied_cells);
    t.assert_equal("malformed ABI snapshots must not expose capacity cells", uint64_t(0), occupancy.capacity_cells);
}

static void test_kv_occupancy_context_aggregation(testing & t) {
    const llama_memory_kv_occupancy target = llama_memory_kv_occupancy::supported_cells(2, 8);
    const llama_memory_kv_occupancy draft  = llama_memory_kv_occupancy::supported_cells(3, 5);

    const server_kv_occupancy_stats target_only = server_kv_occupancy_from_contexts(target, nullptr);
    t.assert_equal("target-only occupancy must be available", uint32_t(SERVER_KV_OCCUPANCY_AVAILABLE),
                   target_only.availability);
    t.assert_equal("target-only occupancy must retain occupied cells", uint64_t(2), target_only.occupied_cells);
    t.assert_equal("target-only occupancy must retain capacity cells", uint64_t(8), target_only.capacity_cells);

    const server_kv_occupancy_stats target_and_draft = server_kv_occupancy_from_contexts(target, &draft);
    t.assert_equal("target and draft occupancy must be available", uint32_t(SERVER_KV_OCCUPANCY_AVAILABLE),
                   target_and_draft.availability);
    t.assert_equal("target and draft occupancy must sum occupied cells once", uint64_t(5),
                   target_and_draft.occupied_cells);
    t.assert_equal("target and draft occupancy must sum capacity cells once", uint64_t(13),
                   target_and_draft.capacity_cells);

    const llama_memory_kv_occupancy unsupported{};
    const server_kv_occupancy_stats rejected = server_kv_occupancy_from_contexts(target, &unsupported);
    t.assert_equal("unsupported draft occupancy must reject the aggregate", uint32_t(SERVER_KV_OCCUPANCY_UNSUPPORTED),
                   rejected.availability);
    t.assert_equal("unsupported aggregate must not expose occupied cells", uint64_t(0), rejected.occupied_cells);
    t.assert_equal("unsupported aggregate must not expose capacity cells", uint64_t(0), rejected.capacity_cells);

    const llama_memory_kv_occupancy empty          = llama_memory_kv_occupancy::supported_cells(0, 0);
    const server_kv_occupancy_stats empty_rejected = server_kv_occupancy_from_contexts(empty, nullptr);
    t.assert_equal("zero-capacity occupancy must fail closed", uint32_t(SERVER_KV_OCCUPANCY_UNSUPPORTED),
                   empty_rejected.availability);
}

static void test_kv_occupancy_store_publishes_coherent_pairs(testing & t) {
    const server_kv_occupancy_stats first{ SERVER_KV_OCCUPANCY_AVAILABLE, 3, 11 };
    const server_kv_occupancy_stats second{ SERVER_KV_OCCUPANCY_AVAILABLE, 7, 19 };
    server_kv_occupancy_stats_store store;
    std::atomic<bool>               start{ false };
    std::atomic<bool>               done{ false };
    std::atomic<bool>               coherent{ true };

    store.publish(first);
    const server_kv_occupancy_stats initialized = store.read();
    t.assert_equal("published occupancy must be readable", first.occupied_cells, initialized.occupied_cells);
    store.publish({});
    const server_kv_occupancy_stats reset = store.read();
    t.assert_equal("reset occupancy must become unavailable", uint32_t(SERVER_KV_OCCUPANCY_UNAVAILABLE),
                   reset.availability);
    t.assert_equal("reset occupancy must clear occupied cells", uint64_t(0), reset.occupied_cells);
    t.assert_equal("reset occupancy must clear capacity cells", uint64_t(0), reset.capacity_cells);

    std::thread publisher([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int i = 0; i < 10000; ++i) {
            store.publish((i & 1) == 0 ? first : second);
        }
        done.store(true, std::memory_order_release);
    });

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            start.store(true, std::memory_order_release);
            while (!done.load(std::memory_order_acquire)) {
                const server_kv_occupancy_stats snapshot   = store.read();
                const bool                      is_initial = snapshot.availability == SERVER_KV_OCCUPANCY_UNAVAILABLE &&
                                        snapshot.occupied_cells == 0 && snapshot.capacity_cells == 0;
                const bool is_first = snapshot.availability == first.availability &&
                                      snapshot.occupied_cells == first.occupied_cells &&
                                      snapshot.capacity_cells == first.capacity_cells;
                const bool is_second = snapshot.availability == second.availability &&
                                       snapshot.occupied_cells == second.occupied_cells &&
                                       snapshot.capacity_cells == second.capacity_cells;
                if (!is_initial && !is_first && !is_second) {
                    coherent.store(false, std::memory_order_release);
                    return;
                }
            }
        });
    }

    publisher.join();
    for (std::thread & reader : readers) {
        reader.join();
    }
    t.assert_true("concurrent readers must observe only complete occupancy pairs",
                  coherent.load(std::memory_order_acquire));
}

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

static void test_aci_batcher_dspark_options_are_versioned(testing & t) {
    static_assert(sizeof(void *) != 8 || sizeof(aci_batcher_speculative_options_v1) == 16,
                  "speculative options v1 must have a fixed C layout");

    aci_batcher_speculative_options_v1 options = aci_batcher_default_speculative_options_v1();
    std::string error;
    t.assert_equal("speculative options report their complete size",
                   uint32_t(sizeof(options)), options.struct_size);
    t.assert_equal("speculative options use version one",
                   uint32_t(ACI_BATCHER_SPECULATIVE_OPTIONS_VERSION_1), options.version);
    t.assert_true("default speculative options are accepted",
                  aci_batcher_validate_speculative_options(&options, error));

    options.struct_size--;
    t.assert_true("undersized speculative options are rejected",
                  !aci_batcher_validate_speculative_options(&options, error));
    options = aci_batcher_default_speculative_options_v1();
    options.version++;
    t.assert_true("unknown speculative option versions are rejected",
                  !aci_batcher_validate_speculative_options(&options, error));
}

static void test_aci_batcher_dspark_policy_is_fail_closed(testing & t) {
    temporary_gguf_file target("qwen3", LLAMA_FTYPE_MOSTLY_BF16, false);
    temporary_gguf_file draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);

    common_params params;
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;

    aci_batcher_speculative_options_v1 options = aci_batcher_default_speculative_options_v1();
    std::string status;

    const std::string draft_path = draft.path.string();
    options.dspark_draft_path = draft_path.c_str();
    t.assert_true("qualified CUDA target and DSpark draft enable DSpark",
                  aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("qualified DSpark status is enabled", std::string("enabled"), status);
    t.assert_equal("DSpark uses the trained seven-token block", 7, params.speculative.draft.n_max);
    t.assert_true("DSpark replaces the speculative type",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK });

    params = common_params {};
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("DSpark does not enable without local CUDA",
                  !aci_batcher_configure_dspark(params, options, false, status));
    t.assert_equal("missing CUDA reports a stable reason", std::string("local_cuda_unavailable"), status);

    params.rpc_servers = "192.0.2.1:50052";
    t.assert_true("DSpark does not enable for distributed execution",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("distributed execution reports a stable reason",
                   std::string("distributed_execution_unsupported"), status);
}

static void test_aci_batcher_dspark_metadata_is_qualified(testing & t) {
    temporary_gguf_file target("qwen3", LLAMA_FTYPE_MOSTLY_BF16, false);
    temporary_gguf_file quantized_target("qwen3", LLAMA_FTYPE_MOSTLY_Q4_K_M, false);
    temporary_gguf_file draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);
    temporary_gguf_file wrong_size_draft("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7, 2);
    temporary_gguf_file plain_dflash("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 7);

    const std::string draft_path = draft.path.string();
    const std::string plain_dflash_path = plain_dflash.path.string();
    aci_batcher_speculative_options_v1 options = aci_batcher_default_speculative_options_v1();
    options.dspark_draft_path = draft_path.c_str();

    common_params params;
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    std::string status;
    t.assert_true("unqualified target quantization keeps DSpark disabled",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("unqualified quantization reports a stable reason",
                   std::string("target_quantization_unqualified"), status);

    params = common_params {};
    params.model.path = target.path.string();
    params.n_gpu_layers = -1;
    options.dspark_draft_path = plain_dflash_path.c_str();
    t.assert_true("plain DFlash metadata without its fc projection stays disabled",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("an incomplete DFlash draft reports a stable reason",
                   std::string("target_draft_incompatible"), status);

    const std::string wrong_size_draft_path = wrong_size_draft.path.string();
    options.dspark_draft_path = wrong_size_draft_path.c_str();
    t.assert_true("a DSpark draft trained for a different target stays disabled",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("target and draft mismatch reports a stable reason",
                   std::string("target_draft_incompatible"), status);
}

static void test_aci_batcher_plain_dflash_is_enabled_on_any_gpu(testing & t) {
    temporary_gguf_file quantized_target("qwen3", LLAMA_FTYPE_MOSTLY_Q4_K_M, false);
    temporary_gguf_file dflash("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 8, 4, true);
    temporary_gguf_file wrong_width("dflash", LLAMA_FTYPE_MOSTLY_BF16, false, 8, 2, true);
    temporary_gguf_file dspark("dflash", LLAMA_FTYPE_MOSTLY_BF16, true, 7);

    aci_batcher_speculative_options_v1 options = aci_batcher_default_speculative_options_v1();
    const std::string dflash_path = dflash.path.string();
    options.dspark_draft_path = dflash_path.c_str();

    common_params params;
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    std::string status;
    t.assert_true("a DFlash draft enables on a quantized target without CUDA",
                  aci_batcher_configure_dspark(params, options, false, status));
    t.assert_equal("DFlash reports its own status", std::string("enabled_dflash"), status);
    t.assert_equal("DFlash drafts one less than its block", 7, params.speculative.draft.n_max);
    t.assert_true("DFlash replaces the speculative type",
                  params.speculative.types == std::vector<common_speculative_type> {
                      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH });

    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = 0;
    t.assert_true("DFlash needs GPU offload",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("CPU-only DFlash reports a stable reason", std::string("gpu_offload_disabled"), status);

    const std::string wrong_path = wrong_width.path.string();
    options.dspark_draft_path = wrong_path.c_str();
    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("a DFlash draft for another target width stays disabled",
                  !aci_batcher_configure_dspark(params, options, false, status));
    t.assert_equal("width mismatch reports a stable reason", std::string("target_draft_incompatible"), status);

    const std::string dspark_path = dspark.path.string();
    options.dspark_draft_path = dspark_path.c_str();
    params = common_params {};
    params.model.path = quantized_target.path.string();
    params.n_gpu_layers = -1;
    t.assert_true("a DSpark draft keeps the DSpark target rules",
                  !aci_batcher_configure_dspark(params, options, true, status));
    t.assert_equal("DSpark still rejects quantized targets",
                   std::string("target_quantization_unqualified"), status);
}

static void test_prompt_cache_limit_resolution_is_exact(testing & t) {
    common_params params;
    params.cache_ram_bytes = 4097;
    params.cache_ram_mib = 8192;

    bool enabled = false;
    size_t limit_bytes = 0;
    std::string error;
    t.assert_true("exact prompt-cache bytes must resolve",
                  server_prompt_cache_resolve_limit(params, enabled, limit_bytes, error));
    t.assert_true("an exact prompt-cache cap must enable the cache", enabled);
    t.assert_equal("an exact byte cap must override the MiB compatibility field",
                   size_t(4097), limit_bytes);

    params.cache_ram_bytes = 0;
    params.cache_ram_mib = 2;
    t.assert_true("legacy MiB prompt-cache limit must resolve",
                  server_prompt_cache_resolve_limit(params, enabled, limit_bytes, error));
    t.assert_true("a positive MiB cap must enable the cache", enabled);
    t.assert_equal("legacy MiB prompt-cache limit must convert exactly",
                   size_t(2 * 1024 * 1024), limit_bytes);

    params.cache_ram_mib = 0;
    t.assert_true("disabled prompt-cache limit must resolve",
                  server_prompt_cache_resolve_limit(params, enabled, limit_bytes, error));
    t.assert_true("zero prompt-cache limits must disable the cache", !enabled);
    t.assert_equal("disabled prompt cache must expose a zero limit", size_t(0), limit_bytes);

    params.cache_ram_mib = -1;
    t.assert_true("legacy unbounded prompt-cache setting must resolve",
                  server_prompt_cache_resolve_limit(params, enabled, limit_bytes, error));
    t.assert_true("legacy unbounded prompt-cache setting must remain enabled", enabled);
    t.assert_equal("legacy unbounded prompt-cache setting must expose a zero hard cap",
                   size_t(0), limit_bytes);
}

static void test_prompt_cache_fit_reservation_uses_host_memory_domain(testing & t) {
    int shared_marker = 0;
    int discrete_marker = 0;
    auto * shared = reinterpret_cast<ggml_backend_dev_t>(&shared_marker);
    auto * discrete = reinterpret_cast<ggml_backend_dev_t>(&discrete_marker);
    std::string error;

    std::vector<size_t> shared_margins = { 100 };
    size_t shared_host = 7;
    t.assert_true("shared-memory prompt-cache cap must reserve successfully",
                  server_fit_reserve_prompt_cache(
                      { shared }, 32, shared, false, shared_host, shared_margins, error));
    t.assert_equal("shared-memory prompt-cache cap must be added exactly once to the UMA margin",
                   size_t(132), shared_margins[0]);
    t.assert_equal("shared-memory prompt-cache cap must not be double-charged to independent host",
                   size_t(7), shared_host);

    std::vector<size_t> discrete_margins = { 100 };
    size_t discrete_host = 7;
    t.assert_true("discrete prompt-cache cap must reserve successfully",
                  server_fit_reserve_prompt_cache(
                      { discrete }, 32, nullptr, false,
                      discrete_host, discrete_margins, error));
    t.assert_equal("discrete prompt-cache cap must not consume accelerator margin",
                   size_t(100), discrete_margins[0]);
    t.assert_equal("discrete prompt-cache cap must be added exactly once to independent host",
                   size_t(39), discrete_host);

    const std::vector<size_t> before_ambiguous = shared_margins;
    const size_t before_ambiguous_host = shared_host;
    t.assert_true("ambiguous host topology must reject the prompt-cache reservation",
                  !server_fit_reserve_prompt_cache(
                      { shared }, 1, nullptr, true,
                      shared_host, shared_margins, error));
    t.assert_true("ambiguous host rejection must not change target margins",
                  shared_margins == before_ambiguous);
    t.assert_equal("ambiguous host rejection must not change independent host reservation",
                   before_ambiguous_host, shared_host);
    t.assert_true("ambiguous host rejection must report a reason", !error.empty());

    std::vector<size_t> overflow_margins = { 100 };
    size_t overflow_host = std::numeric_limits<size_t>::max();
    t.assert_true("independent host overflow must reject the prompt-cache reservation",
                  !server_fit_reserve_prompt_cache(
                      { discrete }, 1, nullptr, false,
                      overflow_host, overflow_margins, error));
    t.assert_equal("overflow rejection must preserve the independent host reservation",
                   std::numeric_limits<size_t>::max(), overflow_host);
    t.assert_equal("overflow rejection must preserve accelerator margins",
                   size_t(100), overflow_margins[0]);
}

static void test_sidecar_fit_reservations_follow_target_device_order(testing & t) {
    int local_marker = 0;
    int other_marker = 0;
    int rpc_marker   = 0;

    auto * local = reinterpret_cast<ggml_backend_dev_t>(&local_marker);
    auto * other = reinterpret_cast<ggml_backend_dev_t>(&other_marker);
    auto * rpc   = reinterpret_cast<ggml_backend_dev_t>(&rpc_marker);

    const std::vector<ggml_backend_dev_t> target_devices = { rpc, local };
    std::vector<size_t> target_margins = { 100, 200 };
    size_t host_reservation = 0;
    std::string error;

    t.assert_true("sidecar reservations must map by target model device identity",
                  server_fit_reserve_memory(
                      target_devices, {{ local, 5, false }, { rpc, 7, false }, { nullptr, 3, true }},
                      local, false, host_reservation, target_margins, error));
    t.assert_equal("RPC reservation must use target index zero", size_t(107), target_margins[0]);
    t.assert_equal("local and shared host reservations must use target index one", size_t(208), target_margins[1]);
    t.assert_equal("shared host memory must not enter the independent host domain", size_t(0), host_reservation);

    t.assert_true("host memory outside a unified target must enter the independent host domain",
                  server_fit_reserve_memory(
                      target_devices, {{ nullptr, 17, true }}, nullptr, false,
                      host_reservation, target_margins, error));
    t.assert_equal("separate host memory must not be charged to an accelerator", size_t(208), target_margins[1]);
    t.assert_equal("separate host memory must remain reserved", size_t(17), host_reservation);

    const std::vector<size_t> before_unmapped = target_margins;
    const size_t before_unmapped_host = host_reservation;
    t.assert_true("an unmapped nonzero accelerator reservation must fail",
                  !server_fit_reserve_memory(
                      target_devices, {{ local, 11, false }, { other, 13, false }},
                      local, false, host_reservation, target_margins, error));
    t.assert_true("a failed reservation must not partially change target margins",
                  target_margins == before_unmapped);
    t.assert_equal("a failed reservation must not partially change host memory",
                   before_unmapped_host, host_reservation);
    t.assert_true("an unmapped reservation must report a reason", !error.empty());

    const std::vector<ggml_backend_dev_t> multiple_shared_devices = { local, other };
    std::vector<size_t> multiple_shared_margins = { 100, 200 };
    size_t multiple_shared_host = 0;
    const std::vector<size_t> before_ambiguous = multiple_shared_margins;
    t.assert_true("multiple local shared-memory targets must fail closed",
                  !server_fit_reserve_memory(
                      multiple_shared_devices, {{ nullptr, 17, true }},
                      nullptr, true, multiple_shared_host, multiple_shared_margins, error));
    t.assert_true("ambiguous host mapping must not partially change target margins",
                  multiple_shared_margins == before_ambiguous);
    t.assert_true("ambiguous host mapping must report a reason", !error.empty());
}

static void test_sidecar_fit_local_shared_device_with_rpc(testing & t) {
    int local_marker = 0;
    int rpc_marker = 0;
    auto * local = reinterpret_cast<ggml_backend_dev_t>(&local_marker);
    auto * rpc = reinterpret_cast<ggml_backend_dev_t>(&rpc_marker);

    const std::vector<ggml_backend_dev_t> target_devices = { rpc, local };
    std::vector<size_t> target_margins = { 100, 200 };
    size_t host_reservation = 0;
    std::string error;

    t.assert_true("a unique local shared device must own local host bytes alongside RPC",
                  server_fit_reserve_memory(
                      target_devices, {{ rpc, 7, false }, { nullptr, 11, true }},
                      local, false, host_reservation, target_margins, error));
    t.assert_equal("RPC device bytes must remain attributed to RPC", size_t(107), target_margins[0]);
    t.assert_equal("local host bytes must be charged to the local shared device", size_t(211), target_margins[1]);
    t.assert_equal("unified host bytes must not also be reserved independently", size_t(0), host_reservation);
}

static void test_sidecar_fit_rpc_only_reserves_local_host(testing & t) {
    int rpc_marker = 0;
    auto * rpc = reinterpret_cast<ggml_backend_dev_t>(&rpc_marker);

    const std::vector<ggml_backend_dev_t> target_devices = { rpc };
    std::vector<size_t> target_margins = { 100 };
    size_t host_reservation = 0;
    std::string error;

    t.assert_true("an RPC-only target must remain loadable with local host bytes",
                  server_fit_reserve_memory(
                      target_devices, {{ rpc, 7, false }, { nullptr, 11, true }},
                      nullptr, false, host_reservation, target_margins, error));
    t.assert_equal("RPC-only fitting must reserve only RPC-attributed bytes", size_t(107), target_margins[0]);
    t.assert_equal("RPC-only fitting must retain local host bytes independently", size_t(11), host_reservation);
}

static void test_sidecar_fit_independent_host_overflow_fails_closed(testing & t) {
    int rpc_marker = 0;
    auto * rpc = reinterpret_cast<ggml_backend_dev_t>(&rpc_marker);

    const std::vector<ggml_backend_dev_t> target_devices = { rpc };
    std::vector<size_t> target_margins = { 100 };
    size_t host_reservation = std::numeric_limits<size_t>::max() - 4;
    std::string error;

    t.assert_true("adding to an overflowing independent host reservation must fail",
                  !server_fit_reserve_memory(
                      target_devices, {{ nullptr, 5, true }}, nullptr, false,
                      host_reservation, target_margins, error));
    t.assert_equal("host overflow must not change the existing reservation",
                   std::numeric_limits<size_t>::max() - 4, host_reservation);
    t.assert_equal("host overflow must not change device margins", size_t(100), target_margins[0]);
    t.assert_true("host overflow must report a reason", !error.empty());

    host_reservation = 0;
    t.assert_true("overflow within one host reservation batch must fail",
                  !server_fit_reserve_memory(
                      target_devices,
                      {{ nullptr, std::numeric_limits<size_t>::max(), true }, { nullptr, 1, true }},
                      nullptr, false, host_reservation, target_margins, error));
    t.assert_equal("batch overflow must leave host reservation unchanged", size_t(0), host_reservation);
    t.assert_equal("batch overflow must leave device margins unchanged", size_t(100), target_margins[0]);
}

static void test_fit_verifies_independent_host_memory(testing & t) {
    std::string error;

    t.assert_true("an exact independent host budget must fit",
                  server_fit_verify_host_memory(100, 10, 20, 5, 15, 50, error));
    t.assert_true("an insufficient independent host budget must fail closed",
                  !server_fit_verify_host_memory(99, 10, 20, 5, 15, 50, error));
    t.assert_true("an insufficient host budget must report a reason", !error.empty());
    t.assert_true("an unavailable host budget must fail closed",
                  !server_fit_verify_host_memory(-1, 0, 0, 0, 0, 0, error));
    t.assert_true("host requirement arithmetic overflow must fail closed",
                  !server_fit_verify_host_memory(
                      std::numeric_limits<int64_t>::max(),
                      std::numeric_limits<size_t>::max(), 1, 0, 0, 0, error));
}

static void test_server_resume_restores_requested_fit_params(testing & t) {
    server_load_params_state state;
    common_params requested;
    requested.fit_params = true;
    requested.n_ctx = 0;
    requested.fit_params_target[0] = 123;
    requested.fit_params_host_target = 456;

    common_params effective = state.prepare(requested, false);
    effective.fit_params = false;
    effective.n_ctx = 2048;
    effective.fit_params_target[0] = 999;
    effective.fit_params_host_target = 1000;

    const common_params resumed = state.prepare(effective, true);
    t.assert_true("resume must re-enable fitting from the original request", resumed.fit_params);
    t.assert_equal("resume must restore the requested automatic context", 0, resumed.n_ctx);
    t.assert_equal("resume must restore the original device margin", size_t(123), resumed.fit_params_target[0]);
    t.assert_equal("resume must restore the original host margin", size_t(456), resumed.fit_params_host_target);

    common_params replacement;
    replacement.fit_params = false;
    replacement.n_ctx = 4096;
    const common_params reloaded = state.prepare(replacement, false);
    t.assert_true("a non-resume load must replace the stored request", !reloaded.fit_params);
    t.assert_equal("a replacement request must become the new context source", 4096, reloaded.n_ctx);
}

static void test_sidecar_fit_classifies_host_memory(testing & t) {
    t.assert_equal("a CPU target must share host memory",
                   SERVER_FIT_HOST_MEMORY_SHARED,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_CPU, false, false));
    t.assert_equal("an explicit integrated GPU must share host memory",
                   SERVER_FIT_HOST_MEMORY_SHARED,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_IGPU, false, false));
    t.assert_equal("Metal GPU memory must be treated as Apple unified memory",
                   SERVER_FIT_HOST_MEMORY_SHARED,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_GPU, true, false));
    t.assert_equal("a local discrete GPU must keep host memory separate",
                   SERVER_FIT_HOST_MEMORY_SEPARATE,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_GPU, false, false));
    t.assert_equal("an RPC GPU without remote device type metadata must remain unknown",
                   SERVER_FIT_HOST_MEMORY_UNKNOWN,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_GPU, false, true));
    t.assert_equal("remote IGPU memory must remain unknown without an RPC memory-domain identity",
                   SERVER_FIT_HOST_MEMORY_UNKNOWN,
                   server_fit_classify_host_memory(GGML_BACKEND_DEVICE_TYPE_IGPU, false, true));
}

static void test_target_fit_accounts_shared_host_memory(testing & t) {
    int discrete_marker = 0;
    int shared_marker = 0;
    int absent_marker = 0;
    auto * discrete = reinterpret_cast<ggml_backend_dev_t>(&discrete_marker);
    auto * shared = reinterpret_cast<ggml_backend_dev_t>(&shared_marker);
    auto * absent = reinterpret_cast<ggml_backend_dev_t>(&absent_marker);

    const std::vector<ggml_backend_dev_t> devices = { discrete, shared };
    common_device_memory_data_vec memory(3);
    memory[0].model = 5;
    memory[1].model = 7;
    memory[1].context = 11;
    memory[1].compute = 13;
    memory[2].model = 17;
    memory[2].context = 19;
    memory[2].compute = 23;
    std::string error;

    t.assert_true("target fitting must fold host buffers into the selected shared-memory device",
                  common_fit_account_shared_host_memory(devices, shared, memory, error));
    t.assert_equal("discrete target memory must remain unchanged", size_t(5), memory[0].model);
    t.assert_equal("shared target model memory must include host model buffers", size_t(24), memory[1].model);
    t.assert_equal("shared target context memory must include host context buffers", size_t(30), memory[1].context);
    t.assert_equal("shared target compute memory must include host compute buffers", size_t(36), memory[1].compute);

    const size_t accounted_model = memory[1].model;
    t.assert_true("an absent shared-memory device must fail closed",
                  !common_fit_account_shared_host_memory(devices, absent, memory, error));
    t.assert_equal("failed shared-memory mapping must not change accounting", accounted_model, memory[1].model);
    t.assert_true("failed shared-memory mapping must report a reason", !error.empty());

    common_device_memory_data_vec duplicated_memory(3);
    duplicated_memory[2].model = 1;
    t.assert_true("a duplicated shared-memory device must fail closed",
                  !common_fit_account_shared_host_memory(
                      { shared, shared }, shared, duplicated_memory, error));
    t.assert_equal("failed duplicated mapping must not change accounting", size_t(0), duplicated_memory[0].model);
    t.assert_true("failed duplicated mapping must report a reason", !error.empty());

    common_device_memory_data_vec overflow(3);
    overflow[1].model = std::numeric_limits<size_t>::max();
    overflow[2].model = 1;
    t.assert_true("shared-memory accounting overflow must fail closed",
                  !common_fit_account_shared_host_memory(devices, shared, overflow, error));
    t.assert_equal("overflow failure must not partially update target memory",
                   std::numeric_limits<size_t>::max(), overflow[1].model);
}

static void test_sidecar_fit_reservations_grow_monotonically(testing & t) {
    int first_marker = 0;
    int second_marker = 0;
    int absent_marker = 0;
    auto * first = reinterpret_cast<ggml_backend_dev_t>(&first_marker);
    auto * second = reinterpret_cast<ggml_backend_dev_t>(&second_marker);
    auto * absent = reinterpret_cast<ggml_backend_dev_t>(&absent_marker);

    const std::vector<ggml_backend_dev_t> fit_devices = { first, second };
    std::vector<size_t> assumed = { 100, 200 };
    size_t assumed_host = 80;
    bool grew = false;
    std::string error;

    t.assert_true("smaller remeasurement must converge without shrinking reservations",
                  server_fit_update_reservations(
                      fit_devices, { second, first }, { 150, 90 }, 70,
                      assumed, assumed_host, grew, error));
    t.assert_true("smaller remeasurement must not request another fit", !grew);
    t.assert_equal("first reservation must remain monotonic", size_t(100), assumed[0]);
    t.assert_equal("second reservation must remain monotonic", size_t(200), assumed[1]);
    t.assert_equal("host reservation must remain monotonic", size_t(80), assumed_host);

    t.assert_true("larger remeasurement must increase the matching device reservation",
                  server_fit_update_reservations(
                      fit_devices, { second, first }, { 250, 80 }, 120,
                      assumed, assumed_host, grew, error));
    t.assert_true("larger remeasurement must request another fit", grew);
    t.assert_equal("only the measured device must grow", size_t(250), assumed[1]);
    t.assert_equal("a larger host measurement must grow independently", size_t(120), assumed_host);

    const std::vector<size_t> before_mismatch = assumed;
    const size_t before_mismatch_host = assumed_host;
    t.assert_true("a fitted sidecar device outside the fit topology must fail closed",
                  !server_fit_update_reservations(
                      fit_devices, { absent }, { 1 }, 130,
                      assumed, assumed_host, grew, error));
    t.assert_true("device mismatch must not partially update reservations", assumed == before_mismatch);
    t.assert_equal("device mismatch must not partially update host reservations",
                   before_mismatch_host, assumed_host);
    t.assert_true("device mismatch must report a reason", !error.empty());
}

static void test_mtp_fit_context_references_target_context(testing & t) {
    common_params params;
    int target_marker = 0;
    auto * ctx_tgt = reinterpret_cast<llama_context *>(&target_marker);

    const llama_context_params cparams = server_speculative_fit_context_params(params, true, ctx_tgt);

    t.assert_equal("MTP fitting must use an MTP context", LLAMA_CONTEXT_TYPE_MTP, cparams.ctx_type);
    t.assert_true("MTP fitting must expose target tensors and memory through ctx_other",
                  cparams.ctx_other == ctx_tgt);
    t.assert_equal("MTP fitting must not allocate recurrent speculative sequences", uint32_t(0), cparams.n_rs_seq);
}

struct expected_function_call_event {
    std::string item_id;
    std::string call_id;
    std::string name;
    std::string arguments;
};

static void assert_function_call_final_events(testing &                                         t,
                                              const std::vector<json> &                         events,
                                              const std::vector<expected_function_call_event> & expected) {
    size_t arguments_done_count   = 0;
    size_t output_item_done_count = 0;

    for (size_t i = 0; i < events.size(); ++i) {
        const json & event = events.at(i);
        if (event.at("event") == "response.output_item.done" &&
            event.at("data").at("item").at("type") == "function_call") {
            ++output_item_done_count;
        }
        if (event.at("event") != "response.function_call_arguments.done") {
            continue;
        }

        if (!t.assert_true("function-call argument completion must not exceed the expected tool-call count",
                           arguments_done_count < expected.size())) {
            continue;
        }

        const expected_function_call_event & expected_event = expected.at(arguments_done_count);
        const json &                         data           = event.at("data");
        t.assert_equal("argument completion must use the function-call item id", expected_event.item_id,
                       data.at("item_id").get<std::string>());
        t.assert_equal("argument completion must contain the canonical final arguments", expected_event.arguments,
                       data.at("arguments").get<std::string>());

        if (t.assert_true("argument completion must be followed by a matching output item completion",
                          i + 1 < events.size())) {
            const json & next_event = events.at(i + 1);
            if (!t.assert_equal("argument completion must immediately precede output item completion",
                                std::string("response.output_item.done"), next_event.at("event").get<std::string>())) {
                ++arguments_done_count;
                continue;
            }

            const json & item = next_event.at("data").at("item");
            t.assert_equal("output item completion must match the argument completion item id", expected_event.item_id,
                           item.at("id").get<std::string>());
            t.assert_equal("output item completion must preserve the function call id", expected_event.call_id,
                           item.at("call_id").get<std::string>());
            t.assert_equal("output item completion must preserve the function name", expected_event.name,
                           item.at("name").get<std::string>());
            t.assert_equal("output item completion must preserve the canonical final arguments",
                           expected_event.arguments, item.at("arguments").get<std::string>());
        }

        ++arguments_done_count;
    }

    t.assert_equal("each function call must emit exactly one argument completion event", expected.size(),
                   arguments_done_count);
    t.assert_equal("each function call must emit exactly one output item completion event", expected.size(),
                   output_item_done_count);
    t.assert_true("the response completion must follow all function-call events",
                  !events.empty() && events.back().at("event") == "response.completed");

    const json & output = events.back().at("data").at("response").at("output");
    t.assert_equal("completed response must contain every function call", expected.size(), output.size());
    for (size_t i = 0; i < expected.size() && i < output.size(); ++i) {
        const json & item = output.at(i);
        t.assert_equal("completed response must preserve the function-call item id", expected.at(i).item_id,
                       item.at("id").get<std::string>());
        t.assert_equal("completed response must preserve the function call id", expected.at(i).call_id,
                       item.at("call_id").get<std::string>());
        t.assert_equal("completed response must preserve the function name", expected.at(i).name,
                       item.at("name").get<std::string>());
        t.assert_equal("completed response must preserve canonical arguments", expected.at(i).arguments,
                       item.at("arguments").get<std::string>());
    }
}

static std::vector<json> build_function_call_final_events(const std::vector<common_chat_tool_call> & tool_calls) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";

    common_chat_msg msg;
    msg.role       = "assistant";
    msg.tool_calls = tool_calls;

    return common_oaicompat_build_response_final_events(state, msg, {});
}

static common_chat_tool_call make_tool_call(const std::string & id,
                                            const std::string & name,
                                            const std::string & arguments) {
    common_chat_tool_call tool_call;
    tool_call.id        = id;
    tool_call.name      = name;
    tool_call.arguments = arguments;
    return tool_call;
}

static void test_responses_stream_completes_single_function_call_arguments(testing & t) {
    const std::string       arguments = R"({"location":"NYC","units":"celsius"})";
    const std::vector<json> events    = build_function_call_final_events({
        make_tool_call("weather-1", "lookup_weather", arguments),
    });

    assert_function_call_final_events(t, events,
                                      {
                                          { "fc_weather-1", "call_weather-1", "lookup_weather", arguments }
    });
}

static void test_responses_stream_completes_parallel_function_call_arguments(testing & t) {
    const std::string       weather_arguments = R"({"location":"NYC"})";
    const std::string       time_arguments    = R"({"timezone":"America/New_York"})";
    const std::vector<json> events            = build_function_call_final_events({
        make_tool_call("weather-1", "lookup_weather", weather_arguments),
        make_tool_call("time-2", "lookup_time", time_arguments),
    });

    assert_function_call_final_events(t, events,
                                      {
                                          { "fc_weather-1", "call_weather-1", "lookup_weather", weather_arguments },
                                          { "fc_time-2",    "call_time-2",    "lookup_time",    time_arguments    },
    });
}

static void test_responses_stream_done_arguments_match_fragmented_deltas(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model              = "test-model";
    state.response_id        = "resp_test";
    state.tool_calls_enabled = true;

    std::vector<json> events;
    const std::vector<std::string> fragments = {
        R"({"location")",
        R"(:"NYC","units")",
        R"(:"celsius"})",
    };
    for (size_t i = 0; i < fragments.size(); ++i) {
        common_chat_msg_diff diff;
        diff.tool_call_index           = 0;
        diff.tool_call_delta.arguments = fragments.at(i);
        if (i == 0) {
            diff.tool_call_delta.id   = "weather-1";
            diff.tool_call_delta.name = "lookup_weather";
        }
        const std::vector<json> partial = common_oaicompat_build_response_partial_events(state, i + 1, { diff });
        events.insert(events.end(), partial.begin(), partial.end());
    }

    const std::string arguments = R"({"location":"NYC","units":"celsius"})";
    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", arguments));
    const std::vector<json> final = common_oaicompat_build_response_final_events(state, msg, {});
    events.insert(events.end(), final.begin(), final.end());

    std::string reconstructed;
    std::string completed_arguments;
    size_t done_count = 0;
    for (const json & event : events) {
        if (event.at("event") == "response.function_call_arguments.delta") {
            t.assert_equal("every argument fragment must retain its function-call item id", std::string("fc_weather-1"),
                           event.at("data").at("item_id").get<std::string>());
            reconstructed += event.at("data").at("delta").get<std::string>();
        } else if (event.at("event") == "response.function_call_arguments.done") {
            ++done_count;
            completed_arguments = event.at("data").at("arguments").get<std::string>();
        }
    }

    t.assert_equal("fragmented arguments must reconstruct the parser's canonical arguments", arguments, reconstructed);
    t.assert_equal("exactly one argument completion must follow fragmented deltas", size_t(1), done_count);
    t.assert_equal("argument completion must match reconstructed fragments", reconstructed, completed_arguments);
}

static void test_responses_stream_incomplete_tool_call_emits_no_done_events(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";
    state.limit_stop  = true;

    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", R"({"location":"NYC"})"));
    const std::vector<json> events = common_oaicompat_build_response_final_events(state, msg, {});

    t.assert_true("token-limited tool calls must not emit arguments done",
                  !contains_event(events, "response.function_call_arguments.done"));
    t.assert_true("token-limited tool calls must not emit output item done",
                  !contains_event(events, "response.output_item.done"));
    t.assert_equal("token-limited streams must terminate as incomplete", std::string("response.incomplete"),
                   events.back().at("event").get<std::string>());
    const json & response = events.back().at("data").at("response");
    t.assert_equal("token-limited response status must be incomplete", std::string("incomplete"),
                   response.at("status").get<std::string>());
    t.assert_equal("unfinished function-call output must remain incomplete", std::string("incomplete"),
                   response.at("output").at(0).at("status").get<std::string>());
}

static void test_responses_stream_malformed_tool_call_fails_without_done_events(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";

    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", R"({"location":)"));
    const std::vector<json> events = common_oaicompat_build_response_final_events(state, msg, {});

    t.assert_true("malformed tool calls must not emit arguments done",
                  !contains_event(events, "response.function_call_arguments.done"));
    t.assert_true("malformed tool calls must not emit output item done",
                  !contains_event(events, "response.output_item.done"));
    t.assert_equal("malformed tool-call streams must terminate as failed", std::string("response.failed"),
                   events.back().at("event").get<std::string>());
    const json & response = events.back().at("data").at("response");
    t.assert_equal("malformed tool-call response status must be failed", std::string("failed"),
                   response.at("status").get<std::string>());
    t.assert_equal("malformed tool-call failure must be explicit", std::string("invalid_tool_call"),
                   response.at("error").at("code").get<std::string>());
}

static void test_responses_nonstream_omits_message_output_for_tool_calls(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.content = "let me call a tool";
    result.oaicompat_msg.tool_calls.push_back(common_chat_tool_call{
        "tool-1",
        "lookup_weather",
        R"({"location":"NYC"})",
    });

    const json response = result.to_json_oaicompat_resp();
    const json & output = response.at("output");

    t.assert_equal("mixed responses output should canonicalize to a single function call item", size_t(1), output.size());
    t.assert_equal("tool-call item should be preserved", std::string("function_call"), output.at(0).at("type").get<std::string>());
}

static void test_responses_nonstream_preserves_reasoning_output(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.reasoning_content = "I should add the numbers.";
    result.oaicompat_msg.content = "4";

    const json response = result.to_json_oaicompat_resp();
    const json & output = response.at("output");

    t.assert_equal("reasoning plus final text should produce two output items", size_t(2), output.size());
    t.assert_equal("reasoning item should be first", std::string("reasoning"), output.at(0).at("type").get<std::string>());
    t.assert_equal("reasoning content should not be dropped",
            std::string("I should add the numbers."),
            output.at(0).at("content").at(0).at("text").get<std::string>());
    t.assert_equal("final text should remain a message", std::string("message"), output.at(1).at("type").get<std::string>());
}

static void test_responses_stream_preserves_reasoning_output(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.reasoning_content = "I should add the numbers.";
    result.oaicompat_msg.content = "4";

    const json events = result.to_json_oaicompat_resp_stream();

    bool saw_reasoning_done = false;
    bool saw_reasoning_in_completed_response = false;
    for (const auto & event : events) {
        if (event.at("event") == "response.output_item.done") {
            const auto & item = event.at("data").at("item");
            if (item.at("type") == "reasoning") {
                saw_reasoning_done = true;
                t.assert_equal("stream reasoning content should not be dropped",
                        std::string("I should add the numbers."),
                        item.at("content").at(0).at("text").get<std::string>());
            }
        }
        if (event.at("event") == "response.completed") {
            for (const auto & item : event.at("data").at("response").at("output")) {
                if (item.at("type") == "reasoning") {
                    saw_reasoning_in_completed_response = true;
                }
            }
        }
    }

    t.assert_true("responses stream should emit a completed reasoning item", saw_reasoning_done);
    t.assert_true("completed response should include reasoning item", saw_reasoning_in_completed_response);
}

static void test_responses_stream_partial_suppresses_text_deltas_when_tools_enabled(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = true;

    common_chat_msg_diff text_diff;
    text_diff.content_delta = "hello";

    common_chat_msg_diff tool_diff;
    tool_diff.tool_call_index = 0;
    tool_diff.tool_call_delta.id = "tool-1";
    tool_diff.tool_call_delta.name = "lookup_weather";

    result.oaicompat_msg_diffs = { text_diff, tool_diff };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("responses stream should still begin with response.created", !events.empty() && events.at(0).at("event") == "response.created");
    t.assert_true("tool-capable responses stream must not emit text deltas before a tool call", !contains_event(events, "response.output_text.delta"));

    bool saw_function_call_add = false;
    for (const auto & event : events) {
        if (event.at("event") != "response.output_item.added") {
            continue;
        }
        const auto & item = event.at("data").at("item");
        if (item.at("type") == "function_call") {
            saw_function_call_add = true;
        }
        if (item.at("type") == "message") {
            throw std::runtime_error("unexpected message output item in tool-capable responses stream");
        }
    }
    t.assert_true("tool-capable responses stream should still emit the function call item", saw_function_call_add);
}

// regression: chat_parser_params.parse_tool_calls defaults to true so the
// parser can always recognize tool syntax. update() must key the Responses
// text-delta deferral on the REQUEST having tools, never on the parser default —
// otherwise every tool-less /v1/responses stream ships with zero
// response.output_text.delta events and the visible answer only appears at done.
static void test_responses_stream_update_keys_deferral_on_request_tools(testing & t) {
    common_chat_parser_params parser_params; // parse_tool_calls defaults to true
    t.assert_true("precondition: parser default must be tool-parsing enabled", parser_params.parse_tool_calls);

    {
        task_result_state state(parser_params); // tools_in_request defaults to false
        server_task_result_cmpl_partial result;
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.content  = "hi";
        result.update(state);
        t.assert_true("tool-less request must not defer text deltas despite parser default",
                !result.oai_resp_tool_calls_enabled);
    }

    {
        task_result_state state(parser_params);
        state.tools_in_request = true;
        server_task_result_cmpl_partial result;
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.content  = "hi";
        result.update(state);
        t.assert_true("tools-in-request must keep the text-delta deferral",
                result.oai_resp_tool_calls_enabled);
    }
}

static void test_responses_stream_partial_emits_text_deltas_without_tools(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = false; // what update() derives for tool-less requests

    common_chat_msg_diff reasoning_diff;
    reasoning_diff.reasoning_content_delta = "let me think";

    common_chat_msg_diff text_diff_a;
    text_diff_a.content_delta = "hel";
    common_chat_msg_diff text_diff_b;
    text_diff_b.content_delta = "lo";

    result.oaicompat_msg_diffs = { reasoning_diff, text_diff_a, text_diff_b };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("tool-less responses stream should emit reasoning deltas",
            contains_event(events, "response.reasoning_text.delta"));

    std::string gathered;
    bool saw_message_item_added = false;
    bool saw_content_part_added = false;
    for (const auto & event : events) {
        if (event.at("event") == "response.output_text.delta") {
            gathered += event.at("data").at("delta").get<std::string>();
        }
        if (event.at("event") == "response.output_item.added" &&
                event.at("data").at("item").at("type") == "message") {
            saw_message_item_added = true;
        }
        if (event.at("event") == "response.content_part.added") {
            saw_content_part_added = true;
        }
    }
    t.assert_true("tool-less responses stream must open the message output item", saw_message_item_added);
    t.assert_true("tool-less responses stream must open the text content part", saw_content_part_added);
    t.assert_equal("accumulated text deltas must equal the generated content", std::string("hello"), gathered);
}

static void test_responses_stream_partial_reasoning_only_emits_no_text_deltas(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = false;

    common_chat_msg_diff reasoning_diff;
    reasoning_diff.reasoning_content_delta = "still thinking";
    result.oaicompat_msg_diffs = { reasoning_diff };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("reasoning-only chunk emits reasoning deltas",
            contains_event(events, "response.reasoning_text.delta"));
    t.assert_true("reasoning-only chunk emits no text deltas",
            !contains_event(events, "response.output_text.delta"));
}

static void test_responses_stream_backfills_message_start_when_text_was_deferred(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oai_resp_message_id = "msg_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.content = "hello";
    result.oai_resp_text_block_started = false;

    const json events = result.to_json_oaicompat_resp_stream();
    const auto names = event_names(events);

    t.assert_equal("deferred text responses should recreate the message item before completion", std::string("response.output_item.added"), names.at(0));
    t.assert_equal("deferred text responses should recreate the content part before completion", std::string("response.content_part.added"), names.at(1));
    t.assert_true("deferred text responses should still complete with text output", contains_event(events, "response.output_text.done"));
}

// Build chat parse options with image input enabled and remote media fetch
// DISABLED — the embedded ACI engine posture (data: URLs only).
static server_chat_params chat_params_remote_media_disabled() {
    server_chat_params opt;
    opt.use_jinja          = false;
    opt.prefill_assistant  = false;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_NONE;
    opt.tmpls              = common_chat_templates_init(nullptr, "chatml");
    opt.allow_image        = true;
    opt.allow_audio        = false;
    opt.allow_remote_media = false;
    return opt;
}

static json image_chat_body(const std::string & url) {
    return json{
        {"model", "test-model"},
        {"messages", json::array({
            json{
                {"role", "user"},
                {"content", json::array({
                    json{{"type", "text"}, {"text", "what is in this image?"}},
                    json{{"type", "image_url"}, {"image_url", json{{"url", url}}}},
                })},
            },
        })},
    };
}

static void test_remote_media_urls_rejected_when_fetch_disabled(testing & t) {
    const server_chat_params opt = chat_params_remote_media_disabled();

    json body = image_chat_body("http://example.com/cat.png");
    std::vector<raw_buffer> out_files;
    try {
        oaicompat_chat_params_parse(body, opt, out_files);
        t.assert_true("http(s) media URL must be rejected when remote fetch is disabled", false);
    } catch (const std::invalid_argument & e) {
        t.assert_true(
            "rejection must point at the data: URL remedy",
            std::string(e.what()).find("data: URL") != std::string::npos);
    }
    t.assert_equal("no media buffered on rejection", size_t(0), out_files.size());
}

static void test_data_urls_still_accepted_when_remote_fetch_disabled(testing & t) {
    const server_chat_params opt = chat_params_remote_media_disabled();

    json body = image_chat_body("data:image/png;base64,aGVsbG8=");
    std::vector<raw_buffer> out_files;
    oaicompat_chat_params_parse(body, opt, out_files);

    t.assert_equal("inline data: URL decodes into one media buffer", size_t(1), out_files.size());
}

static server_chat_params reasoning_effort_parse_options() {
    server_chat_params opt {};
    opt.use_jinja = true;
    opt.prefill_assistant = false;
    opt.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    opt.enable_thinking = true;
    opt.chat_template_kwargs["reasoning_effort"] = json("default").dump();
    opt.tmpls = common_chat_templates_init(nullptr,
        "{% set effort = reasoning_effort if reasoning_effort is defined else 'unset' %}{{ effort }}");
    return opt;
}

static std::string parse_reasoning_effort_prompt(const server_chat_params & opt, json body) {
    std::vector<raw_buffer> out_files;
    const json parsed = oaicompat_chat_params_parse(body, opt, out_files);
    return parsed.at("prompt").get<std::string>();
}

static void test_standard_reasoning_effort_fields_are_normalized(testing & t) {
    const server_chat_params opt = reasoning_effort_parse_options();
    const json messages = json::array({ json{{"role", "user"}, {"content", "test"}} });

    t.assert_equal("chat reasoning_effort should reach the template", std::string("low"),
                   parse_reasoning_effort_prompt(opt, json{{"messages", messages}, {"reasoning_effort", "low"}}));
    t.assert_equal("responses reasoning.effort should reach the template", std::string("high"),
                   parse_reasoning_effort_prompt(opt, json{{"messages", messages}, {"reasoning", json{{"effort", "high"}}}}));
    t.assert_equal("nested reasoning_effort should override standard fields", std::string("medium"),
                   parse_reasoning_effort_prompt(opt, json{
                       {"messages", messages},
                       {"reasoning_effort", "low"},
                       {"reasoning", json{{"effort", "high"}}},
                       {"chat_template_kwargs", json{{"reasoning_effort", "medium"}}},
                   }));
    t.assert_equal("standard fields should override server defaults", std::string("high"),
                   parse_reasoning_effort_prompt(opt, json{{"messages", messages}, {"reasoning", json{{"effort", "high"}}}}));
    t.assert_equal("server defaults should remain when no standard field is present", std::string("default"),
                   parse_reasoning_effort_prompt(opt, json{{"messages", messages}}));
}

int main() {
    testing t;

    t.test("prompt cache evicts before allocation", test_prompt_cache_evicts_before_allocating);
    t.test("prompt cache reserves within its transient byte cap", test_prompt_cache_reserves_within_limit_before_allocation);
    t.test("prompt cache rejects size overflow", test_prompt_cache_rejects_size_overflow);
    t.test("prompt cache catches impossible vector lengths", test_prompt_cache_catches_vector_length_failure);
    t.test("prompt cache stats track limits and evictions", test_prompt_cache_stats_track_limits_and_evictions);
    t.test("prompt cache accounts for all retained allocations", test_prompt_cache_accounts_all_retained_allocations);
    t.test("prompt cache rejects unaccountable media", test_prompt_cache_rejects_unaccountable_media);
    t.test("prompt cache rejects oversized entries", test_prompt_cache_rejects_oversized_entry);
    t.test("prompt cache accounts for checkpoint bytes", test_prompt_cache_counts_checkpoints_toward_limit);
    t.test("prompt cache evicts oversized final entry", test_prompt_cache_update_evicts_last_oversized_entry);
    t.test("prompt cache discards failed draft restore", test_prompt_cache_draft_restore_failure_discards_state);
    t.test("prompt clear releases checkpoints", test_prompt_clear_releases_checkpoint_state);
    t.test("speculative fit uses draft load params", test_speculative_fit_uses_draft_load_params);
    t.test("ACI batcher disables host prompt state", test_aci_batcher_embedded_state_is_disabled);
    t.test("ACI batcher prompt-state options stay bounded", test_aci_batcher_prompt_state_options_are_bounded);
    t.test("ACI batcher KV occupancy ABI stays versioned", test_kv_occupancy_abi_contract);
    t.test("KV occupancy aggregates target and draft contexts", test_kv_occupancy_context_aggregation);
    t.test("KV occupancy publication keeps pairs coherent", test_kv_occupancy_store_publishes_coherent_pairs);
    t.test("ACI batcher DSpark options stay versioned", test_aci_batcher_dspark_options_are_versioned);
    t.test("ACI batcher DSpark policy fails closed", test_aci_batcher_dspark_policy_is_fail_closed);
    t.test("ACI batcher DSpark metadata is qualified", test_aci_batcher_dspark_metadata_is_qualified);
    t.test("ACI batcher enables plain DFlash on any GPU", test_aci_batcher_plain_dflash_is_enabled_on_any_gpu);
    t.test("prompt cache resolves exact fit limits", test_prompt_cache_limit_resolution_is_exact);
    t.test("prompt cache fit reserve follows host memory domain", test_prompt_cache_fit_reservation_uses_host_memory_domain);
    t.test("sidecar fit reservations follow target device order", test_sidecar_fit_reservations_follow_target_device_order);
    t.test("sidecar fit maps local shared memory alongside RPC", test_sidecar_fit_local_shared_device_with_rpc);
    t.test("sidecar fit reserves RPC-only local host memory", test_sidecar_fit_rpc_only_reserves_local_host);
    t.test("sidecar fit rejects independent host overflow", test_sidecar_fit_independent_host_overflow_fails_closed);
    t.test("fit verifies independent host memory", test_fit_verifies_independent_host_memory);
    t.test("server resume restores requested fit params", test_server_resume_restores_requested_fit_params);
    t.test("sidecar fit classifies host memory", test_sidecar_fit_classifies_host_memory);
    t.test("target fit accounts for shared host memory", test_target_fit_accounts_shared_host_memory);
    t.test("sidecar fit reservations grow monotonically", test_sidecar_fit_reservations_grow_monotonically);
    t.test("MTP fit context references target context", test_mtp_fit_context_references_target_context);
    t.test("remote media URLs rejected when fetch disabled", test_remote_media_urls_rejected_when_fetch_disabled);
    t.test("data: URLs accepted when remote fetch disabled", test_data_urls_still_accepted_when_remote_fetch_disabled);
    t.test("standard reasoning effort fields are normalized", test_standard_reasoning_effort_fields_are_normalized);
    t.test("responses non-stream canonicalizes mixed tool turn", test_responses_nonstream_omits_message_output_for_tool_calls);
    t.test("responses non-stream preserves reasoning output", test_responses_nonstream_preserves_reasoning_output);
    t.test("responses stream preserves reasoning output", test_responses_stream_preserves_reasoning_output);
    t.test("responses stream suppresses text before tool calls", test_responses_stream_partial_suppresses_text_deltas_when_tools_enabled);
    t.test("responses stream keys text deferral on request tools", test_responses_stream_update_keys_deferral_on_request_tools);
    t.test("responses stream emits text deltas without tools", test_responses_stream_partial_emits_text_deltas_without_tools);
    t.test("responses stream reasoning-only emits no text deltas", test_responses_stream_partial_reasoning_only_emits_no_text_deltas);
    t.test("responses stream backfills deferred message start", test_responses_stream_backfills_message_start_when_text_was_deferred);
    t.test("responses stream completes single function call arguments",
           test_responses_stream_completes_single_function_call_arguments);
    t.test("responses stream completes parallel function call arguments",
           test_responses_stream_completes_parallel_function_call_arguments);
    t.test("responses stream reconstructs fragmented function call arguments",
           test_responses_stream_done_arguments_match_fragmented_deltas);
    t.test("responses stream leaves token-limited function calls incomplete",
           test_responses_stream_incomplete_tool_call_emits_no_done_events);
    t.test("responses stream fails malformed function call arguments",
           test_responses_stream_malformed_tool_call_fails_without_done_events);

    if (t.failures > 0) {
        return 1;
    }

    t.out << "\n[server-task] All tests passed!\n";
    return 0;
}
