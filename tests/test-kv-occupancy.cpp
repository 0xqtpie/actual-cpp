#include "../src/llama-kv-cells.h"
#include "../src/llama-memory.h"
#include "testing.h"

#include <cstdint>
#include <limits>

static void test_cells_track_insert_remove_and_clear(testing & t) {
    llama_kv_cells cells;
    cells.resize(4);

    t.assert_equal("new cells must be empty", uint32_t(0), cells.get_used());
    cells.pos_set(0, 0);
    cells.pos_set(3, 3);
    t.assert_equal("inserts must update the maintained count", uint32_t(2), cells.get_used());

    cells.rm(0);
    t.assert_equal("removal must update the maintained count", uint32_t(1), cells.get_used());

    cells.seq_add(3, 0);
    t.assert_true("sequence removal must empty its last cell", cells.seq_rm(3, 0));
    t.assert_equal("sequence removal must update the maintained count", uint32_t(0), cells.get_used());

    cells.pos_set(2, 3);
    cells.seq_add(2, 0);
    t.assert_true("a context shift before position zero must remove the cell", cells.pos_add(2, -4));
    t.assert_equal("context shifts must update the maintained count", uint32_t(0), cells.get_used());

    cells.reset();
    t.assert_equal("clear must reset the maintained count", uint32_t(0), cells.get_used());
}

static void test_composite_occupancy_uses_each_cell_pool_once(testing & t) {
    const llama_memory_kv_occupancy base      = llama_memory_kv_occupancy::supported_cells(2, 10);
    const llama_memory_kv_occupancy swa       = llama_memory_kv_occupancy::supported_cells(3, 7);
    const llama_memory_kv_occupancy recurrent = llama_memory_kv_occupancy::supported_cells(1, 4);
    const llama_memory_kv_occupancy lid       = llama_memory_kv_occupancy::supported_cells(5, 9);

    const auto iswa = llama_memory_kv_occupancy_combine({ base, swa });
    t.assert_equal("iSWA must include base and SWA cells", uint64_t(5), iswa.occupied_cells);
    t.assert_equal("iSWA capacity must include base and SWA cells", uint64_t(17), iswa.capacity_cells);

    const auto hybrid = llama_memory_kv_occupancy_combine({ base, recurrent });
    t.assert_equal("hybrid must include attention and recurrent cells", uint64_t(3), hybrid.occupied_cells);
    t.assert_equal("hybrid capacity must include attention and recurrent cells", uint64_t(14), hybrid.capacity_cells);

    const auto hybrid_iswa = llama_memory_kv_occupancy_combine({ iswa, recurrent });
    t.assert_equal("hybrid iSWA must include attention and recurrent cells", uint64_t(6), hybrid_iswa.occupied_cells);
    t.assert_equal("hybrid iSWA capacity must include attention and recurrent cells", uint64_t(21),
                   hybrid_iswa.capacity_cells);

    const auto dsa = llama_memory_kv_occupancy_combine({ base, lid });
    t.assert_equal("DSA must include MLA and LID cells", uint64_t(7), dsa.occupied_cells);
    t.assert_equal("DSA capacity must include MLA and LID cells", uint64_t(19), dsa.capacity_cells);

    const auto msa = llama_memory_kv_occupancy_combine({ base, lid });
    t.assert_equal("MSA must include base and indexer cells", uint64_t(7), msa.occupied_cells);
    t.assert_equal("MSA capacity must include base and indexer cells", uint64_t(19), msa.capacity_cells);

    const llama_memory_kv_occupancy raw_swa = llama_memory_kv_occupancy::supported_cells(7, 11);
    const llama_memory_kv_occupancy csa     = llama_memory_kv_occupancy::supported_cells(13, 17);
    const llama_memory_kv_occupancy hca     = llama_memory_kv_occupancy::supported_cells(19, 23);
    const auto                      dsv4    = llama_memory_kv_occupancy_combine({ raw_swa, csa, hca, lid });
    t.assert_equal("DSV4 must include raw SWA, CSA, HCA, and LID cells", uint64_t(44), dsv4.occupied_cells);
    t.assert_equal("DSV4 must exclude non-cell state tensors", uint64_t(60), dsv4.capacity_cells);
}

static void test_occupancy_aggregation_fails_closed(testing & t) {
    const llama_memory_kv_occupancy invalid = llama_memory_kv_occupancy::supported_cells(9, 8);
    t.assert_true("occupied cells above capacity must be unsupported", !invalid.supported);
    t.assert_equal("invalid occupancy must not expose occupied cells", uint64_t(0), invalid.occupied_cells);
    t.assert_equal("invalid occupancy must not expose capacity cells", uint64_t(0), invalid.capacity_cells);

    llama_memory_kv_occupancy result = llama_memory_kv_occupancy::supported_cells(2, 8);
    result.add(llama_memory_kv_occupancy::supported_cells(3, 5));
    t.assert_true("supported children must remain supported", result.supported);
    t.assert_equal("children must sum occupied cells once", uint64_t(5), result.occupied_cells);
    t.assert_equal("children must sum capacity cells once", uint64_t(13), result.capacity_cells);

    result.add({});
    t.assert_true("an unsupported child must reject the aggregate", !result.supported);

    result = llama_memory_kv_occupancy::supported_cells(2, 8);
    result.add({ 9, 8, true });
    t.assert_true("a malformed supported child must reject the aggregate", !result.supported);
    t.assert_equal("malformed aggregates must not expose occupied cells", uint64_t(0), result.occupied_cells);
    t.assert_equal("malformed aggregates must not expose capacity cells", uint64_t(0), result.capacity_cells);

    result = llama_memory_kv_occupancy::supported_cells(std::numeric_limits<uint64_t>::max(),
                                                        std::numeric_limits<uint64_t>::max());
    result.add(llama_memory_kv_occupancy::supported_cells(1, 1));
    t.assert_true("overflow must reject the aggregate", !result.supported);
    t.assert_equal("unsupported aggregates must not expose occupied cells", uint64_t(0), result.occupied_cells);
    t.assert_equal("unsupported aggregates must not expose capacity cells", uint64_t(0), result.capacity_cells);
}

int main() {
    testing t;

    t.test("KV cells maintain occupancy", test_cells_track_insert_remove_and_clear);
    t.test("KV occupancy aggregation fails closed", test_occupancy_aggregation_fails_closed);
    t.test("KV occupancy composites use exact cell pools", test_composite_occupancy_uses_each_cell_pool_once);

    return t.summary();
}
