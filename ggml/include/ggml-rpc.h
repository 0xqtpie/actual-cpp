#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    12
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

#ifdef  __cplusplus
static_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

#ifdef ACI_RPC_RING // ring topology constants, structs, and enums
// Ring topology configuration
#define GGML_RPC_MAX_RING_NODES    32
#define GGML_RPC_RING_TIMEOUT_MS   30000

// RPC topology mode
// (may also be defined in common.h - use guard to avoid redefinition)
#ifndef RPC_TOPOLOGY_MODE_DEFINED
#define RPC_TOPOLOGY_MODE_DEFINED
enum rpc_topology_mode {
    RPC_TOPOLOGY_HUB  = 0,  // Hub-and-spoke (default)
    RPC_TOPOLOGY_RING = 1,  // Pipeline ring
};
#endif

// Ring node configuration (sent during ring initialization)
struct rpc_ring_config {
    uint32_t n_world;           // total nodes in ring (including master as rank 0)
    uint32_t rank;              // this node's rank (0 = server/master, 1..N = workers)
    uint32_t n_layers;          // total model layers
    uint32_t layer_start;       // first layer this node processes
    uint32_t layer_end;         // last layer (exclusive)
    uint32_t base_port;         // base RPC port for calculating ring ports (port + 1000 + rank)
    uint32_t n_layer_window[GGML_RPC_MAX_RING_NODES];  // layers per node
    char     next_peer[256];    // next node endpoint (ip:port) - ring endpoint for last worker
    char     prev_peer[256];    // previous node endpoint (for info)
    uint8_t  is_first;          // true if first worker (rank 1, receives from master)
    uint8_t  is_last;           // true if last worker (connects back to master)
};

// New RPC commands for ring topology
// the values stay clear of the standard commands (enum rpc_cmd in ggml-rpc.cpp)
enum rpc_ring_cmd {
    RPC_CMD_RING_INIT    = 120,  // Server -> Worker: initialize ring mode
    RPC_CMD_RING_FORWARD = 121,  // Worker -> Worker: forward activations
    RPC_CMD_RING_SYNC    = 122,  // Barrier synchronization
    RPC_CMD_RING_COMPUTE = 123,  // Ring compute: compute graph with activation pipeline
};

// Ring forward message - for passing activations between nodes
#pragma pack(push, 1)
struct rpc_msg_ring_forward_header {
    uint64_t tensor_size;     // Size of tensor data in bytes
    int64_t  ne[4];           // Tensor dimensions
    uint32_t layer_idx;       // Which layer produced this
    uint32_t sequence_id;     // For ordering/debugging
    uint8_t  tensor_type;     // ggml_type of tensor data
    uint8_t  flags;           // Reserved flags (0 = normal, 1 = final output)
};

struct rpc_msg_ring_sync_req {
    uint32_t sync_id;         // Monotonic counter for sync points
    uint32_t flags;           // Reserved
};

struct rpc_msg_ring_sync_rsp {
    uint32_t sync_id;         // Echo back
    uint8_t  ready;           // 1 = all nodes reached this point
};

// Ring compute request - triggers activation pipeline
struct rpc_msg_ring_compute_req {
    uint32_t device;          // Device to compute on
    uint32_t sequence_id;     // For ordering/tracking
    uint8_t  flags;           // 0 = normal, 1 = first node with input, 2 = last node expecting output
};
#pragma pack(pop)
#endif // ACI_RPC_RING

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

#ifdef ACI_RPC_RING // ring server start function
GGML_BACKEND_API void ggml_backend_rpc_start_ring_server(
    const char * endpoint,
    const char * cache_dir,
    size_t n_threads,
    size_t n_devices,
    ggml_backend_dev_t * devices,
    const struct rpc_ring_config * ring_config
);
#endif // ACI_RPC_RING

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef ACI_RPC_RING // ring topology client-side API
// Ring topology client-side API

// Initialize ring topology across multiple RPC endpoints
// endpoints: comma-separated list of endpoints (e.g., "host1:50052,host2:50052")
// n_layers: total layers in model (for layer distribution)
// Returns true on success
GGML_BACKEND_API bool ggml_backend_rpc_init_ring(const char * endpoints, uint32_t n_layers);

// Check if ring mode is active
GGML_BACKEND_API bool ggml_backend_rpc_is_ring_mode(void);
#endif // ACI_RPC_RING

#ifdef  __cplusplus
}
#endif
