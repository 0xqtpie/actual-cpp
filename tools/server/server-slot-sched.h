#pragma once

#include "server-common.h"
#include "server-task.h"

#include <atomic>
#include <filesystem>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

// Host storage for one cached sequence state. Storage is pageable; it may be filled in the background from a pinned
// staging copy (server_prompt_cache::fill_async), in which case data() waits for the fill and rethrows its error.
class server_prompt_buffer {
public:
    uint8_t * data() const {
        if (pending.valid()) {
            pending.get();
        }
        return buf.get();
    }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }

    // uninitialized storage; the state save overwrites every byte
    bool alloc(size_t size);

    // same as alloc(), throws std::bad_alloc on failure
    void resize(size_t size);

    // resize() and fill every byte
    void assign(size_t size, uint8_t value);

    bool operator==(const server_prompt_buffer & other) const;

private:
    friend struct server_prompt_cache;

    std::shared_ptr<uint8_t[]> buf;
    size_t sz = 0;
    std::shared_future<void> pending;
};

struct server_prompt_data {
    server_prompt_buffer main;
    server_prompt_buffer drft;

    size_t size() const {
        if (drft.size() > std::numeric_limits<size_t>::max() - main.size()) {
            return std::numeric_limits<size_t>::max();
        }
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    size_t accounted_size = 0;

    size_t size() const {
        return accounted_size;
    }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache_io {
    void * user_data = nullptr;

    size_t (*set_data)(
            void * user_data,
            llama_context * ctx,
            const uint8_t * src,
            size_t size,
            llama_seq_id seq_id,
            llama_state_seq_flags flags) = nullptr;

    void (*clear_seq)(void * user_data, llama_context * ctx, llama_seq_id seq_id) = nullptr;
};

struct server_prompt_cache_alloc_io {
    void * user_data = nullptr;
    void (*on_reserved)(void * user_data, size_t reserved_bytes, size_t limit_bytes) = nullptr;
};

// Reused page-locked staging buffer for state saves: the device state DMAs into it at link speed, then
// server_prompt_cache::fill_async copies it into the cache entry's pageable storage on a CPU thread, so first-touch
// page faults do not run on the request path.
struct server_state_staging;

uint8_t * server_state_staging_data(const server_state_staging & stg);

struct server_staging_pool;
struct server_copy_worker;

struct server_prompt_cache {
    server_prompt_cache(size_t limit_size_bytes, size_t limit_tokens);
    ~server_prompt_cache();

    // number of staging buffers and the size cap of each, for a cache byte limit (0 = no limit, no staging)
    static constexpr size_t n_staging = 2;
    static size_t staging_cap(size_t limit_bytes);

    // byte limit for the entries: the staging buffers are held inside limit_size
    size_t entry_limit() const;

    // false when alloc() would store nothing (media prompt, prompt already cached), so no staging is needed
    bool would_store(const server_prompt & prompt) const;

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    std::atomic<size_t> limit_size { 0 };

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_stats get_stats() const;

    server_prompt_cache_state * alloc(
            const server_prompt & prompt,
            size_t state_size_main,
            size_t state_size_drft,
            const server_prompt_cache_alloc_io * io = nullptr);

    // removes an entry returned by alloc() whose state could not be written
    void discard(const server_prompt_cache_state * state);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(
            server_prompt & prompt,
            const server_tokens & tokens_new,
            const std::vector<common_adapter_lora_info> & lora_new,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            int32_t id_slot,
            int32_t n_ctx_slot,
            const server_prompt_cache_io * io = nullptr);

    // same, for any lora config and any prompt length
    bool load(
            server_prompt & prompt,
            const server_tokens & tokens_new,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            int32_t id_slot,
            const server_prompt_cache_io * io = nullptr);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

    // null when the caller must save into the entry directly: no byte limit, size over the cap, or no pinned memory
    // staging for a state of `size` bytes whose cache entry will take entry_size bytes; nullptr = save directly
    std::shared_ptr<server_state_staging> staging_acquire(
            ggml_backend_buffer_type_t buft, size_t size, size_t entry_size = 0, const server_prompt * prompt = nullptr);

    // removes cached prompts fully contained in prompt
    void erase_contained(const server_prompt & prompt);

    // bytes alloc() accounts for this entry (state plus checkpoints), SIZE_MAX on overflow
    size_t entry_size(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const;

    // copies main then drft (contiguous in the staging buffer) into the entry storage from alloc() in the background
    bool fill_async(server_prompt_data & data, std::shared_ptr<server_state_staging> stg);

    // waits for pending copies and frees the staging buffers
    void drain();

    size_t staging_size() const;

private:
    size_t current_size = 0;
    std::atomic<size_t> reported_size { 0 };
    std::atomic<uint64_t> reported_entries { 0 };
    std::atomic<uint64_t> evictions { 0 };
    std::atomic<uint64_t> oversized_rejections { 0 };
    std::atomic<uint64_t> overflow_rejections { 0 };
    std::atomic<uint64_t> allocation_failures { 0 };

    using state_iterator = std::list<server_prompt_cache_state>::iterator;

    state_iterator erase_state(state_iterator it, bool count_eviction);

    void save_to_disk(const server_prompt_cache_state & state);

    // saves the oldest state to disk, then removes it
    void pop_oldest();
    void publish_size(size_t bytes);

    std::unique_ptr<server_staging_pool> staging;
    std::unique_ptr<server_copy_worker>  worker;
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
