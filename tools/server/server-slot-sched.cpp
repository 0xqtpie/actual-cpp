#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "ggml-cpp.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <regex>
#include <stdexcept>
#include <thread>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

namespace {

// The cache budget includes payload capacity plus a conservative allowance for
// allocator bookkeeping and allocation/page rounding on supported platforms.
// Media chunks are rejected below because mtmd does not expose their retained
// clone size, so they cannot be placed under the same hard byte bound.
constexpr size_t server_prompt_cache_allocation_slack = 64 * 1024;

bool server_prompt_cache_checked_add(size_t & total, size_t value) {
    if (value > std::numeric_limits<size_t>::max() - total) {
        return false;
    }
    total += value;
    return true;
}

bool server_prompt_cache_checked_mul(size_t lhs, size_t rhs, size_t & result) {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool server_prompt_cache_account_allocation(size_t & total, size_t payload_bytes) {
    return server_prompt_cache_checked_add(total, payload_bytes) &&
           server_prompt_cache_checked_add(total, server_prompt_cache_allocation_slack);
}

bool server_prompt_cache_account_vector(size_t & total, size_t capacity, size_t element_size) {
    if (capacity == 0) {
        return true;
    }

    size_t payload_bytes = 0;
    return server_prompt_cache_checked_mul(capacity, element_size, payload_bytes) &&
           server_prompt_cache_account_allocation(total, payload_bytes);
}

bool server_prompt_cache_account_state(
        const server_prompt & prompt,
        size_t state_capacity_tgt,
        size_t state_capacity_dft,
        size_t & result) {
    size_t total = 0;

    constexpr size_t list_links_size = 2 * sizeof(void *);
    if (!server_prompt_cache_account_allocation(
                total, sizeof(server_prompt_cache_state) + list_links_size) ||
            !server_prompt_cache_account_vector(total, state_capacity_tgt, sizeof(uint8_t)) ||
            !server_prompt_cache_account_vector(total, state_capacity_dft, sizeof(uint8_t)) ||
            !server_prompt_cache_account_vector(
                total, prompt.tokens.capacity(), sizeof(llama_token))) {
        return false;
    }

    for (const auto & checkpoint : prompt.checkpoints) {
        if (!server_prompt_cache_account_allocation(
                    total, sizeof(common_prompt_checkpoint) + list_links_size) ||
                !server_prompt_cache_account_vector(
                    total, checkpoint->data_tgt.capacity(), sizeof(uint8_t)) ||
                !server_prompt_cache_account_vector(
                    total, checkpoint->data_dft.capacity(), sizeof(uint8_t)) ||
                !server_prompt_cache_account_vector(
                    total, checkpoint->data_spec.capacity(), sizeof(uint8_t))) {
            return false;
        }
    }

    result = total;
    return true;
}

} // namespace

void server_prompt_cache::publish_size(size_t bytes) {
    reported_size.store(bytes, std::memory_order_release);
}

server_prompt_cache::state_iterator server_prompt_cache::erase_state(
        state_iterator it,
        bool count_eviction) {
    const size_t state_size = it->accounted_size;
    if (state_size > current_size) {
        current_size = 0;
        overflow_rejections.fetch_add(1, std::memory_order_relaxed);
    } else {
        current_size -= state_size;
    }

    // a queued copy-out still uses the buffers: let it end so their memory leaves with the accounting
    if (it->data.main.pending.valid()) {
        it->data.main.pending.wait();
    }
    auto next = states.erase(it);
    reported_entries.store(states.size(), std::memory_order_release);
    publish_size(current_size);
    if (count_eviction) {
        evictions.fetch_add(1, std::memory_order_relaxed);
    }
    return next;
}

size_t server_prompt_cache::size() const {
    return reported_size.load(std::memory_order_acquire);
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        const size_t state_tokens = state.prompt.tokens.size();
        if (state_tokens > std::numeric_limits<size_t>::max() - res) {
            return std::numeric_limits<size_t>::max();
        }
        res += state_tokens;
    }

    return res;
}

server_prompt_cache_stats server_prompt_cache::get_stats() const {
    return {
        static_cast<uint64_t>(reported_size.load(std::memory_order_acquire)),
        static_cast<uint64_t>(limit_size.load(std::memory_order_acquire)),
        reported_entries.load(std::memory_order_acquire),
        evictions.load(std::memory_order_relaxed),
        oversized_rejections.load(std::memory_order_relaxed),
        overflow_rejections.load(std::memory_order_relaxed),
        allocation_failures.load(std::memory_order_relaxed),
    };
}

bool server_prompt_buffer::alloc(size_t size) {
    pending = {};
    sz = 0;
    buf.reset();
    if (size == 0) {
        return true;
    }
    buf = std::shared_ptr<uint8_t[]>(new (std::nothrow) uint8_t[size]);
    if (!buf) {
        return false;
    }
    sz = size;
    return true;
}

void server_prompt_buffer::resize(size_t size) {
    if (!alloc(size)) {
        throw std::bad_alloc();
    }
}

void server_prompt_buffer::assign(size_t size, uint8_t value) {
    resize(size);
    if (size > 0) {
        memset(buf.get(), value, size);
    }
}

bool server_prompt_buffer::operator==(const server_prompt_buffer & other) const {
    return sz == other.sz && (sz == 0 || memcmp(data(), other.data(), sz) == 0);
}

struct server_state_staging {
    ggml_backend_buffer_ptr buf;
    std::shared_future<void> busy;
};

uint8_t * server_state_staging_data(const server_state_staging & stg) {
    return (uint8_t *) ggml_backend_buffer_get_base(stg.buf.get());
}

// Two staging buffers so a save can start while the previous one is still being copied out.
struct server_staging_pool {
    static constexpr size_t granularity = 16u * 1024 * 1024;

    explicit server_staging_pool(size_t cap) : cap(cap) {}

    const size_t cap;

    // smallest buffer size that failed to allocate; larger sizes are not tried again
    size_t failed = std::numeric_limits<size_t>::max();

    std::shared_ptr<server_state_staging> slots[server_prompt_cache::n_staging];
    size_t next = 0;

    // bytes acquire() would newly pin for this size: 0 when a free buffer already fits
    size_t growth(ggml_backend_buffer_type_t buft, size_t size) const {
        if (buft == nullptr || size == 0 || size > cap) {
            return 0;
        }
        for (const auto & s : slots) {
            ggml_backend_buffer_t b = s ? s->buf.get() : nullptr;
            const bool ready = !s || !s->busy.valid() || s->busy.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            if (ready && b != nullptr && ggml_backend_buffer_get_type(b) == buft && ggml_backend_buffer_get_size(b) >= size) {
                return 0;
            }
        }
        const size_t want = std::min(cap, (size + size / 4 + granularity - 1) / granularity * granularity);
        return want >= failed ? 0 : want;
    }

    // frees the buffers no copy is using
    void release_ready() {
        for (auto & s : slots) {
            if (s && (!s->busy.valid() || s->busy.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
                s.reset();
            }
        }
    }

    size_t held() const {
        size_t n = 0;
        for (const auto & s : slots) {
            n += s && s->buf ? ggml_backend_buffer_get_size(s->buf.get()) : 0;
        }
        return n;
    }

    std::shared_ptr<server_state_staging> acquire(ggml_backend_buffer_type_t buft, size_t size) {
        if (buft == nullptr || size == 0 || size > cap) {
            return nullptr;
        }
        auto ready = [](const std::shared_ptr<server_state_staging> & s) {
            return !s || !s->busy.valid() || s->busy.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        };
        auto fits = [&](const std::shared_ptr<server_state_staging> & s) {
            ggml_backend_buffer_t b = s ? s->buf.get() : nullptr;
            return b != nullptr && ggml_backend_buffer_get_type(b) == buft && ggml_backend_buffer_get_size(b) >= size;
        };
        // prefer a free buffer that is already big enough: growing one pins new memory on the request path
        const size_t n = server_prompt_cache::n_staging;
        size_t i = next;
        bool found = false;
        for (size_t k = 0; k < n && !found; ++k) {
            const size_t j = (next + k) % n;
            found = ready(slots[j]) && fits(slots[j]);
            i = found ? j : i;
        }
        for (size_t k = 0; k < n && !found; ++k) {
            const size_t j = (next + k) % n;
            found = ready(slots[j]);
            i = found ? j : i;
        }
        next = (i + 1) % n;
        auto & s = slots[i];
        if (s && s->busy.valid()) {
            s->busy.wait();
        }
        if (!fits(s)) {
            // a growth costs about 2x one direct save, once per size; the cap bounds it
            const size_t want = std::min(cap, (size + size / 4 + granularity - 1) / granularity * granularity);
            if (want >= failed) {
                return nullptr;
            }
            ggml_backend_buffer_t b = nullptr;
            try {
                b = ggml_backend_buft_alloc_buffer(buft, want);
            } catch (const std::exception &) {
                b = nullptr;
            }
            // a failed pinned allocation may come back as a plain CPU buffer; staging only pays off when pinned
            if (b == nullptr || ggml_backend_buffer_get_type(b) != buft) {
                if (b != nullptr) {
                    ggml_backend_buffer_free(b);
                }
                if (failed == std::numeric_limits<size_t>::max()) {
                    SRV_WRN("failed to allocate %.1f MiB of pinned staging, larger prompt states are saved directly\n",
                            want / (1024.0 * 1024.0));
                }
                failed = want;
                return nullptr;
            }
            if (!s) {
                s = std::make_shared<server_state_staging>();
            }
            // the old buffer is freed only now, after the new one exists
            s->buf.reset(b);
        }
        s->busy = {};
        return s;
    }

    void release() {
        for (auto & s : slots) {
            if (s && s->busy.valid()) {
                s->busy.wait();
            }
            s.reset();
        }
    }

    size_t size() const {
        size_t res = 0;
        for (const auto & s : slots) {
            if (s && s->buf) {
                res += ggml_backend_buffer_get_size(s->buf.get());
            }
        }
        return res;
    }
};

// CPU thread for staging -> entry copies. It runs all queued copies before it stops.
struct server_copy_worker {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::function<void()>> tasks;
    bool stop = false;
    std::thread thread; // last: starts after the members above exist

    server_copy_worker() : thread([this] { run(); }) {}

    ~server_copy_worker() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv.notify_one();
        thread.join();
    }

    void run() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&] { return stop || !tasks.empty(); });
                if (tasks.empty()) {
                    return;
                }
                task = std::move(tasks.front());
                tasks.pop_front();
            }
            task();
        }
    }

    void submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            tasks.push_back(std::move(task));
        }
        cv.notify_one();
    }
};

server_prompt_cache::server_prompt_cache(size_t limit_size_bytes, size_t limit_tokens) :
        limit_size(limit_size_bytes),
        limit_tokens(limit_tokens),
        staging(std::make_unique<server_staging_pool>(staging_cap(limit_size_bytes))) {
}

server_prompt_cache::~server_prompt_cache() {
    drain();
}

size_t server_prompt_cache::staging_cap(size_t limit_bytes) {
    if (limit_bytes == 0) {
        return 0;
    }
    // staging is held inside the byte limit, see entry_limit()
    constexpr size_t MiB = 1024u * 1024;
    const size_t cap = std::min<size_t>(limit_bytes / 8, 2048 * MiB);
    return cap < 128 * MiB ? 0 : cap;
}

size_t server_prompt_cache::entry_limit() const {
    const size_t limit = limit_size.load(std::memory_order_acquire);
    return limit - std::min(staging->held(), limit / 2);
}

std::shared_ptr<server_state_staging> server_prompt_cache::staging_acquire(
        ggml_backend_buffer_type_t buft, size_t size, size_t entry_size, const server_prompt * prompt) {
    // the entry, the staging held and a growth (the new buffer exists before the old one is freed) must fit the limit
    const size_t limit = limit_size.load(std::memory_order_acquire);
    if (limit == 0) {
        return staging->acquire(buft, size);
    }
    if (entry_size > limit) {
        return nullptr;
    }
    if (staging->held() + staging->growth(buft, size) + entry_size > limit) {
        // the staging cannot fit even in an empty cache: save directly, alloc() evicts only what that needs
        staging->release_ready();
        return nullptr;
    }
    if (prompt != nullptr) {
        erase_contained(*prompt);
    }
    auto need = [&]() { return current_size + staging->held() + staging->growth(buft, size) + entry_size; };
    while (!states.empty() && need() > limit) {
        pop_oldest();
    }
    if (need() > limit) {
        // the entry fits only without the staging: give idle buffers back and save directly
        staging->release_ready();
        return nullptr;
    }
    return staging->acquire(buft, size);
}

void server_prompt_cache::erase_contained(const server_prompt & prompt) {
    // cached prompts fully contained in the new prompt are obsolete
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = erase_state(it, true);
        } else {
            ++it;
        }
    }
}

size_t server_prompt_cache::entry_size(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const {
    size_t res = 0;
    if (!server_prompt_cache_account_state(prompt, state_size_tgt, state_size_dft, res)) {
        return std::numeric_limits<size_t>::max();
    }
    return res;
}

bool server_prompt_cache::would_store(const server_prompt & prompt) const {
    if (prompt.tokens.n_media() > 0) {
        return false;
    }
    for (const auto & s : states) {
        const int len = s.prompt.tokens.get_common_prefix(prompt.tokens);
        if (len == (int) prompt.tokens.size() && are_lora_equal(s.prompt.lora, prompt.lora)) {
            return false;
        }
    }
    return true;
}

void server_prompt_cache::drain() {
    worker.reset();
    staging->release();
}

size_t server_prompt_cache::staging_size() const {
    return staging->size();
}

bool server_prompt_cache::fill_async(server_prompt_data & data, std::shared_ptr<server_state_staging> stg) {
    const size_t n_main = data.main.size();
    const size_t n_drft = data.drft.size();
    if (!stg || n_main + n_drft > ggml_backend_buffer_get_size(stg->buf.get())) {
        return false;
    }
    auto done = std::make_shared<std::promise<void>>();
    std::shared_future<void> fut = done->get_future().share();
    auto copy = [main = data.main.buf, drft = data.drft.buf, n_main, n_drft, stg, done] {
        const uint8_t * src = server_state_staging_data(*stg);
        if (n_main > 0) {
            memcpy(main.get(), src, n_main);
        }
        if (n_drft > 0) {
            memcpy(drft.get(), src + n_main, n_drft);
        }
        done->set_value();
    };
    try {
        if (!worker) {
            worker = std::make_unique<server_copy_worker>();
        }
        worker->submit(copy);
    } catch (const std::exception & e) {
        SRV_WRN("background copy failed to start (%s), copying the prompt state here\n", e.what());
        copy();
    }
    data.main.pending = fut;
    data.drft.pending = fut;
    stg->busy = fut;
    return true;
}

server_prompt_cache_state * server_prompt_cache::alloc(
        const server_prompt & prompt,
        size_t state_size_tgt,
        size_t state_size_dft,
        const server_prompt_cache_alloc_io * io) {
    if (prompt.tokens.n_media() > 0) {
        oversized_rejections.fetch_add(1, std::memory_order_relaxed);
        SRV_WRN("%s", " - media prompt state cannot be byte-bounded, skipping\n");
        return nullptr;
    }

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    size_t state_size_new = 0;
    if (!server_prompt_cache_account_state(
                prompt, state_size_tgt, state_size_dft, state_size_new)) {
        overflow_rejections.fetch_add(1, std::memory_order_relaxed);
        SRV_WRN("%s", " - prompt cache accounting overflowed, skipping\n");
        return nullptr;
    }

    // skip over-limit entries to avoid disturbing the cache
    const size_t limit = limit_size.load(std::memory_order_acquire) > 0 ? entry_limit() : 0;
    if (limit > 0 && state_size_new > limit) {
        oversized_rejections.fetch_add(1, std::memory_order_relaxed);
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit / (1024.0 * 1024.0));
        return nullptr;
    }

    erase_contained(prompt);

    if (limit > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && current_size > limit - state_size_new) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    if (state_size_new > std::numeric_limits<size_t>::max() - current_size) {
        overflow_rejections.fetch_add(1, std::memory_order_relaxed);
        SRV_WRN("%s", " - prompt cache size overflowed, skipping\n");
        return nullptr;
    }
    const size_t reserved_size = current_size + state_size_new;
    publish_size(reserved_size);

    try {
        if (io && io->on_reserved) {
            io->on_reserved(io->user_data, reserved_size, limit);
        }

        server_prompt_cache_state state;
        if (!state.data.main.alloc(state_size_tgt) || !state.data.drft.alloc(state_size_dft)) {
            throw std::length_error("prompt cache state allocation failed");
        }
        state.prompt = prompt.clone();

        size_t retained_size = 0;
        if (!server_prompt_cache_account_state(
                    state.prompt,
                    state.data.main.size(),
                    state.data.drft.size(),
                    retained_size)) {
            throw std::length_error("retained prompt cache accounting overflowed");
        }
        if (retained_size > state_size_new) {
            throw std::length_error("retained prompt cache allocation exceeded its reservation");
        }

        state.accounted_size = retained_size;
        states.push_back(std::move(state));
    } catch (const std::exception & e) {
        allocation_failures.fetch_add(1, std::memory_order_relaxed);
        publish_size(current_size);
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        const size_t reduced_limit = std::max<size_t>(1, current_size / 2);
        limit_size.store(reduced_limit, std::memory_order_release);
        // under memory pressure: wait for running copies and free all staging (the caller's buffer has no copy yet)
        staging->release();

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", reduced_limit / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    current_size += states.back().accounted_size;
    reported_entries.store(states.size(), std::memory_order_release);
    publish_size(current_size);

    return &states.back();
}

void server_prompt_cache::discard(const server_prompt_cache_state * state) {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == state) {
            erase_state(it, false);
            return;
        }
    }
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    erase_state(states.begin(), true);
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (is_better_match(lcp_cur, f_keep_cur, lcp, f_keep_best)) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep) != states.cend()) {
        return true;
    }

    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

bool server_prompt_cache::load(
        server_prompt & prompt,
        const server_tokens & tokens_new,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        int32_t id_slot,
        const server_prompt_cache_io * io) {
    return load(prompt, tokens_new, {}, ctx_tgt, ctx_dft, id_slot, std::numeric_limits<int32_t>::max(), io);
}

bool server_prompt_cache::load(
        server_prompt & prompt,
        const server_tokens & tokens_new,
        const std::vector<common_adapter_lora_info> & lora_new,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        int32_t id_slot,
        int32_t n_ctx_slot,
        const server_prompt_cache_io * io) {
    int lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, f_keep_best);

    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        // a state read from the disk is not accounted: it leaves the cache again below
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp_best, n_ctx_slot, state, f_keep_best)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk->lora;
            lcp_best = state.prompt.tokens.get_common_prefix(tokens_new);
            states.push_back(std::move(state));
            it_found = std::prev(states.cend());
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        const bool has_draft_state = !it_best->data.drft.empty();
        if (has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            erase_state(it_best, true);
            return true;
        }

        auto set_data = [&](llama_context * ctx, const uint8_t * data, size_t size) {
            if (io && io->set_data) {
                return io->set_data(io->user_data, ctx, data, size, id_slot, 0);
            }
            return llama_state_seq_set_data_ext(ctx, data, size, id_slot, 0);
        };

        auto clear_seq = [&](llama_context * ctx) {
            if (ctx == nullptr) {
                return;
            }
            if (io && io->clear_seq) {
                io->clear_seq(io->user_data, ctx, id_slot);
            } else {
                common_memory mem;
                mem.init(ctx);
                mem.seq_rm(id_slot, -1, -1);
            }
        };

        // a state that failed to restore does not stay in the cache, and the sequence does not keep a partial state
        auto discard_failed_state = [&]() {
            clear_seq(ctx_tgt);
            clear_seq(ctx_dft);
            erase_state(it_best, true);
        };

        const auto & data_tgt = it_best->data.main;
        if (data_tgt.empty() || set_data(ctx_tgt, data_tgt.data(), data_tgt.size()) != data_tgt.size()) {
            SRV_ERR("failed to restore target state with size %zu\n", data_tgt.size());
            discard_failed_state();
            return false;
        }

        const auto & data_dft = it_best->data.drft;
        if (ctx_dft) {
            if (set_data(ctx_dft, data_dft.data(), data_dft.size()) != data_dft.size()) {
                SRV_WRN("failed to restore draft state with size %zu\n", data_dft.size());
                discard_failed_state();
                return false;
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        erase_state(it_best, false);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    const size_t limit = limit_size.load(std::memory_order_acquire) > 0 ? entry_limit() : 0;
    if (limit > 0) {
        while (!states.empty() && current_size > limit) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit > 0 ? std::max<size_t>(limit_tokens, limit/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}
