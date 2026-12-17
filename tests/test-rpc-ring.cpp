// Unit tests for RPC ring topology implementation
// Tests the layer assignment algorithms and struct layouts used for distributed inference

#include "ggml-rpc.h"
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstddef>

// =============================================================================
// Helper functions that mirror the internal implementation
// These are re-implemented here to test the algorithms without needing
// access to internal rpc_server state
// =============================================================================

// Compute layer windows for each rank in the ring
// This mirrors rpc_ring_compute_layer_windows() in ggml-rpc.cpp
static void compute_layer_windows(
    uint32_t n_layers,
    uint32_t n_world,
    uint32_t * layer_starts,
    uint32_t * layer_ends
) {
    // Simple equal distribution with remainder going to first nodes
    uint32_t layers_per_node = n_layers / n_world;
    uint32_t remainder = n_layers % n_world;

    uint32_t current = 0;
    for (uint32_t rank = 0; rank < n_world; rank++) {
        layer_starts[rank] = current;
        uint32_t this_count = layers_per_node + (rank < remainder ? 1 : 0);
        current += this_count;
        layer_ends[rank] = current;
    }
}

// Check if a layer belongs to a specific range
static bool layer_is_mine(uint32_t layer_id, uint32_t layer_start, uint32_t layer_end) {
    return (layer_id >= layer_start && layer_id < layer_end);
}

// Map global layer ID to local ID within a node's range
static int32_t map_to_local_id(uint32_t layer_id, uint32_t layer_start, uint32_t layer_end) {
    if (!layer_is_mine(layer_id, layer_start, layer_end)) {
        return -1;
    }
    return layer_id - layer_start;
}

// =============================================================================
// Test functions
// =============================================================================

static void test_ring_config_serialization() {
    printf("Testing ring config serialization...\n");

    // Test that rpc_ring_config has expected layout and size
    rpc_ring_config config = {};
    config.n_world = 4;
    config.rank = 2;
    config.n_layers = 32;
    config.layer_start = 16;
    config.layer_end = 24;

    // Set layer window array
    for (uint32_t i = 0; i < GGML_RPC_MAX_RING_NODES; i++) {
        config.n_layer_window[i] = (i < 4) ? 8 : 0;
    }

    // Set peer endpoints
    strncpy(config.next_peer, "192.168.1.2:5000", sizeof(config.next_peer) - 1);
    strncpy(config.prev_peer, "192.168.1.1:5000", sizeof(config.prev_peer) - 1);
    config.is_last = 0;

    // Verify fields are accessible and have correct values
    assert(config.n_world == 4);
    assert(config.rank == 2);
    assert(config.n_layers == 32);
    assert(config.layer_start == 16);
    assert(config.layer_end == 24);
    assert(config.n_layer_window[0] == 8);
    assert(config.n_layer_window[3] == 8);
    assert(config.n_layer_window[4] == 0);
    assert(strcmp(config.next_peer, "192.168.1.2:5000") == 0);
    assert(strcmp(config.prev_peer, "192.168.1.1:5000") == 0);
    assert(config.is_last == 0);

    // Test that struct can be zero-initialized
    {
        rpc_ring_config zc = {};
        (void)zc;  // suppress unused warning in release builds
        assert(zc.n_world == 0);
        assert(zc.rank == 0);
        assert(zc.n_layers == 0);
        assert(zc.is_last == 0);
    }

    // Test boundary values
    rpc_ring_config max_config = {};
    max_config.n_world = GGML_RPC_MAX_RING_NODES;
    max_config.rank = GGML_RPC_MAX_RING_NODES - 1;
    max_config.n_layers = UINT32_MAX;
    max_config.layer_start = 0;
    max_config.layer_end = UINT32_MAX;
    max_config.is_last = 1;

    assert(max_config.n_world == GGML_RPC_MAX_RING_NODES);
    assert(max_config.rank == GGML_RPC_MAX_RING_NODES - 1);
    assert(max_config.is_last == 1);
    (void)max_config;

    printf("  PASSED\n");
}

static void test_layer_assignment() {
    printf("Testing layer assignment algorithm...\n");

    // Test 1: 32 layers, 4 nodes -> each gets 8 layers
    {
        printf("  Case: 32 layers / 4 nodes (even)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(32, 4, layer_starts, layer_ends);

        // Node 0: layers 0-7
        assert(layer_starts[0] == 0);
        assert(layer_ends[0] == 8);

        // Node 1: layers 8-15
        assert(layer_starts[1] == 8);
        assert(layer_ends[1] == 16);

        // Node 2: layers 16-23
        assert(layer_starts[2] == 16);
        assert(layer_ends[2] == 24);

        // Node 3: layers 24-31
        assert(layer_starts[3] == 24);
        assert(layer_ends[3] == 32);

        // Verify layer counts
        for (uint32_t i = 0; i < 4; i++) {
            assert(layer_ends[i] - layer_starts[i] == 8);
        }

        printf("    PASSED\n");
    }

    // Test 2: 32 layers, 3 nodes -> uneven distribution (11, 11, 10)
    {
        printf("  Case: 32 layers / 3 nodes (uneven)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(32, 3, layer_starts, layer_ends);

        // Node 0: gets 10 + 1 = 11 layers (0-10)
        assert(layer_starts[0] == 0);
        assert(layer_ends[0] == 11);

        // Node 1: gets 10 + 1 = 11 layers (11-21)
        assert(layer_starts[1] == 11);
        assert(layer_ends[1] == 22);

        // Node 2: gets 10 layers (22-31)
        assert(layer_starts[2] == 22);
        assert(layer_ends[2] == 32);

        // Verify total coverage
        assert(layer_ends[2] == 32);

        // Verify counts (11 + 11 + 10 = 32)
        assert(layer_ends[0] - layer_starts[0] == 11);
        assert(layer_ends[1] - layer_starts[1] == 11);
        assert(layer_ends[2] - layer_starts[2] == 10);

        printf("    PASSED\n");
    }

    // Test 3: this_layer_is_mine() returns correct results
    {
        printf("  Case: this_layer_is_mine() correctness...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(32, 4, layer_starts, layer_ends);

        // Test node 2 (layers 16-23)
        // Layer 15 should not belong to node 2
        assert(!layer_is_mine(15, layer_starts[2], layer_ends[2]));

        // Layers 16-23 should belong to node 2
        assert(layer_is_mine(16, layer_starts[2], layer_ends[2]));
        assert(layer_is_mine(20, layer_starts[2], layer_ends[2]));
        assert(layer_is_mine(23, layer_starts[2], layer_ends[2]));

        // Layer 24 should not belong to node 2
        assert(!layer_is_mine(24, layer_starts[2], layer_ends[2]));

        // Edge cases
        assert(layer_is_mine(layer_starts[2], layer_starts[2], layer_ends[2]));        // First layer
        assert(layer_is_mine(layer_ends[2] - 1, layer_starts[2], layer_ends[2]));      // Last layer
        assert(!layer_is_mine(layer_ends[2], layer_starts[2], layer_ends[2]));         // One past end

        printf("    PASSED\n");
    }

    // Test 4: map_layer_to_local_id() returns correct local indices
    {
        printf("  Case: map_layer_to_local_id() correctness...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(32, 4, layer_starts, layer_ends);

        // Test node 2 (layers 16-23)
        // Layer 16 -> local 0
        assert(map_to_local_id(16, layer_starts[2], layer_ends[2]) == 0);

        // Layer 20 -> local 4
        assert(map_to_local_id(20, layer_starts[2], layer_ends[2]) == 4);

        // Layer 23 -> local 7
        assert(map_to_local_id(23, layer_starts[2], layer_ends[2]) == 7);

        // Layers not in range return -1
        assert(map_to_local_id(15, layer_starts[2], layer_ends[2]) == -1);
        assert(map_to_local_id(24, layer_starts[2], layer_ends[2]) == -1);
        assert(map_to_local_id(0, layer_starts[2], layer_ends[2]) == -1);

        printf("    PASSED\n");
    }

    // Test 5: Single node case (all layers)
    {
        printf("  Case: Single node (all layers)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(32, 1, layer_starts, layer_ends);

        assert(layer_starts[0] == 0);
        assert(layer_ends[0] == 32);

        // All layers belong to single node
        for (uint32_t i = 0; i < 32; i++) {
            assert(layer_is_mine(i, layer_starts[0], layer_ends[0]));
            assert(map_to_local_id(i, layer_starts[0], layer_ends[0]) == (int32_t)i);
        }

        printf("    PASSED\n");
    }

    // Test 6: More nodes than layers
    {
        printf("  Case: More nodes than layers (5 layers / 8 nodes)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(5, 8, layer_starts, layer_ends);

        // First 5 nodes get 1 layer each, remaining nodes get 0
        uint32_t total_layers = 0;
        for (uint32_t i = 0; i < 8; i++) {
            uint32_t count = layer_ends[i] - layer_starts[i];
            if (i < 5) {
                assert(count == 1);
            } else {
                assert(count == 0);
            }
            total_layers += count;
        }
        (void)total_layers;  // suppress unused warning in release builds
        assert(total_layers == 5);

        printf("    PASSED\n");
    }

    printf("  PASSED\n");
}

static void test_layer_window_computation() {
    printf("Testing layer window computation...\n");

    // Test 1: Equal distribution case
    {
        printf("  Case: Equal distribution (40 layers / 4 nodes)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(40, 4, layer_starts, layer_ends);

        // Each node gets exactly 10 layers
        assert(layer_starts[0] == 0 && layer_ends[0] == 10);
        assert(layer_starts[1] == 10 && layer_ends[1] == 20);
        assert(layer_starts[2] == 20 && layer_ends[2] == 30);
        assert(layer_starts[3] == 30 && layer_ends[3] == 40);

        // Verify no gaps and no overlaps
        for (uint32_t i = 0; i < 3; i++) {
            assert(layer_ends[i] == layer_starts[i + 1]);
        }

        printf("    PASSED\n");
    }

    // Test 2: Remainder distribution case
    {
        printf("  Case: Remainder distribution (43 layers / 4 nodes)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(43, 4, layer_starts, layer_ends);

        // 43 / 4 = 10 remainder 3
        // First 3 nodes get 11 layers, last node gets 10
        assert(layer_ends[0] - layer_starts[0] == 11);
        assert(layer_ends[1] - layer_starts[1] == 11);
        assert(layer_ends[2] - layer_starts[2] == 11);
        assert(layer_ends[3] - layer_starts[3] == 10);

        // Verify array correctness
        assert(layer_starts[0] == 0);
        assert(layer_ends[0] == 11);
        assert(layer_starts[1] == 11);
        assert(layer_ends[1] == 22);
        assert(layer_starts[2] == 22);
        assert(layer_ends[2] == 33);
        assert(layer_starts[3] == 33);
        assert(layer_ends[3] == 43);

        // Verify coverage
        assert(layer_ends[3] == 43);

        printf("    PASSED\n");
    }

    // Test 3: Large scale test
    {
        printf("  Case: Large scale (128 layers / 16 nodes)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(128, 16, layer_starts, layer_ends);

        // Each node should get exactly 8 layers
        for (uint32_t i = 0; i < 16; i++) {
            assert(layer_ends[i] - layer_starts[i] == 8);
        }

        // Verify no gaps
        for (uint32_t i = 0; i < 15; i++) {
            assert(layer_ends[i] == layer_starts[i + 1]);
        }

        // Verify total coverage
        assert(layer_starts[0] == 0);
        assert(layer_ends[15] == 128);

        printf("    PASSED\n");
    }

    // Test 4: Prime number of layers
    {
        printf("  Case: Prime layers (37 layers / 5 nodes)...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(37, 5, layer_starts, layer_ends);

        // 37 / 5 = 7 remainder 2
        // First 2 nodes get 8 layers, rest get 7
        uint32_t total_layers = 0;
        for (uint32_t i = 0; i < 5; i++) {
            uint32_t count = layer_ends[i] - layer_starts[i];
            if (i < 2) {
                assert(count == 8);
            } else {
                assert(count == 7);
            }
            total_layers += count;
        }
        (void)total_layers;  // suppress unused warning in release builds
        assert(total_layers == 37);
        assert(layer_ends[4] == 37);

        printf("    PASSED\n");
    }

    printf("  PASSED\n");
}

static void test_ring_forward_header() {
    printf("Testing ring forward header struct layout...\n");

    // Test 1: Struct is packed correctly
    {
        printf("  Case: Struct size and packing...\n");

        // The struct should be packed (no padding)
        // Expected size: 8 + 32 + 4 + 4 + 1 + 1 = 50 bytes
        size_t expected_size = sizeof(uint64_t) +    // tensor_size
                               4 * sizeof(int64_t) + // ne[4]
                               sizeof(uint32_t) +    // layer_idx
                               sizeof(uint32_t) +    // sequence_id
                               sizeof(uint8_t) +     // tensor_type
                               sizeof(uint8_t);      // flags

        assert(sizeof(rpc_msg_ring_forward_header) == expected_size);
        printf("    Header size: %zu bytes (expected %zu)\n",
               sizeof(rpc_msg_ring_forward_header), expected_size);

        printf("    PASSED\n");
    }

    // Test 2: Field offsets are correct
    {
        printf("  Case: Field offsets...\n");

        // Verify field positions using offsetof
        assert(offsetof(rpc_msg_ring_forward_header, tensor_size) == 0);
        assert(offsetof(rpc_msg_ring_forward_header, ne) == 8);
        assert(offsetof(rpc_msg_ring_forward_header, layer_idx) == 40);
        assert(offsetof(rpc_msg_ring_forward_header, sequence_id) == 44);
        assert(offsetof(rpc_msg_ring_forward_header, tensor_type) == 48);
        assert(offsetof(rpc_msg_ring_forward_header, flags) == 49);

        printf("    PASSED\n");
    }

    // Test 3: Can serialize and deserialize correctly
    {
        printf("  Case: Serialization roundtrip...\n");

        rpc_msg_ring_forward_header orig = {};
        orig.tensor_size = 0x123456789ABCDEF0ULL;
        orig.ne[0] = 128;
        orig.ne[1] = 256;
        orig.ne[2] = 32;
        orig.ne[3] = 1;
        orig.layer_idx = 15;
        orig.sequence_id = 42;
        orig.tensor_type = 1;  // GGML_TYPE_F16
        orig.flags = 0;

        // Serialize to bytes
        uint8_t buffer[sizeof(rpc_msg_ring_forward_header)];
        memcpy(buffer, &orig, sizeof(orig));

        // Deserialize back
        rpc_msg_ring_forward_header copy;
        memcpy(&copy, buffer, sizeof(copy));

        // Verify all fields match
        assert(copy.tensor_size == orig.tensor_size);
        assert(copy.ne[0] == orig.ne[0]);
        assert(copy.ne[1] == orig.ne[1]);
        assert(copy.ne[2] == orig.ne[2]);
        assert(copy.ne[3] == orig.ne[3]);
        assert(copy.layer_idx == orig.layer_idx);
        assert(copy.sequence_id == orig.sequence_id);
        assert(copy.tensor_type == orig.tensor_type);
        assert(copy.flags == orig.flags);

        printf("    PASSED\n");
    }

    // Test 4: Sync request/response structs
    {
        printf("  Case: Sync message structs...\n");

        // Verify sync request struct
        assert(sizeof(rpc_msg_ring_sync_req) == 8);  // 4 + 4 bytes
        assert(offsetof(rpc_msg_ring_sync_req, sync_id) == 0);
        assert(offsetof(rpc_msg_ring_sync_req, flags) == 4);

        // Verify sync response struct
        assert(sizeof(rpc_msg_ring_sync_rsp) == 5);  // 4 + 1 bytes
        assert(offsetof(rpc_msg_ring_sync_rsp, sync_id) == 0);
        assert(offsetof(rpc_msg_ring_sync_rsp, ready) == 4);

        printf("    PASSED\n");
    }

    printf("  PASSED\n");
}

static void test_ring_topology_constants() {
    printf("Testing ring topology constants...\n");

    // Verify constants are defined and reasonable
    assert(GGML_RPC_MAX_RING_NODES >= 2);
    assert(GGML_RPC_MAX_RING_NODES <= 256);  // Reasonable upper bound
    assert(GGML_RPC_RING_TIMEOUT_MS > 0);
    assert(GGML_RPC_RING_TIMEOUT_MS <= 120000);  // No more than 2 minutes

    // Verify topology modes
    assert(RPC_TOPOLOGY_HUB == 0);
    assert(RPC_TOPOLOGY_RING == 1);

    // Verify ring commands
    assert(RPC_CMD_RING_INIT == 120);
    assert(RPC_CMD_RING_FORWARD == 121);
    assert(RPC_CMD_RING_SYNC == 122);

    printf("  PASSED\n");
}

static void test_edge_cases() {
    printf("Testing edge cases...\n");

    // Test 1: Zero layers
    {
        printf("  Case: Zero layers...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(0, 4, layer_starts, layer_ends);

        // All nodes should have empty ranges
        for (uint32_t i = 0; i < 4; i++) {
            assert(layer_starts[i] == 0);
            assert(layer_ends[i] == 0);
        }

        printf("    PASSED\n");
    }

    // Test 2: Single layer, single node
    {
        printf("  Case: Single layer, single node...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(1, 1, layer_starts, layer_ends);

        assert(layer_starts[0] == 0);
        assert(layer_ends[0] == 1);
        assert(layer_is_mine(0, layer_starts[0], layer_ends[0]));
        assert(!layer_is_mine(1, layer_starts[0], layer_ends[0]));

        printf("    PASSED\n");
    }

    // Test 3: Max ring nodes
    {
        printf("  Case: Max ring nodes (%u nodes)...\n", GGML_RPC_MAX_RING_NODES);
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        // Use enough layers so each node gets at least 1
        uint32_t n_layers = GGML_RPC_MAX_RING_NODES * 4;
        compute_layer_windows(n_layers, GGML_RPC_MAX_RING_NODES, layer_starts, layer_ends);

        // Verify each node gets 4 layers
        for (uint32_t i = 0; i < GGML_RPC_MAX_RING_NODES; i++) {
            assert(layer_ends[i] - layer_starts[i] == 4);
        }

        // Verify total coverage
        assert(layer_starts[0] == 0);
        assert(layer_ends[GGML_RPC_MAX_RING_NODES - 1] == n_layers);

        printf("    PASSED\n");
    }

    // Test 4: Boundary layer ownership
    {
        printf("  Case: Boundary layer ownership...\n");
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

        compute_layer_windows(100, 4, layer_starts, layer_ends);

        // Test exact boundaries between nodes
        // With 100/4 = 25 each, boundaries are at 25, 50, 75

        // Layer 24 belongs to node 0, layer 25 belongs to node 1
        assert(layer_is_mine(24, layer_starts[0], layer_ends[0]));
        assert(!layer_is_mine(25, layer_starts[0], layer_ends[0]));
        assert(layer_is_mine(25, layer_starts[1], layer_ends[1]));

        // Layer 49 belongs to node 1, layer 50 belongs to node 2
        assert(layer_is_mine(49, layer_starts[1], layer_ends[1]));
        assert(!layer_is_mine(50, layer_starts[1], layer_ends[1]));
        assert(layer_is_mine(50, layer_starts[2], layer_ends[2]));

        printf("    PASSED\n");
    }

    printf("  PASSED\n");
}

// =============================================================================
// Main
// =============================================================================

int main() {
    printf("RPC Ring Topology Tests\n");
    printf("========================\n\n");

    test_ring_config_serialization();
    test_layer_assignment();
    test_layer_window_computation();
    test_ring_forward_header();
    test_ring_topology_constants();
    test_edge_cases();

    printf("\nAll tests passed!\n");
    return 0;
}
