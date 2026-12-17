// Negative security test for SET_TENSOR offset-overflow in ggml-rpc.
//
// Validates that an attacker-controlled `offset` near UINT64_MAX cannot bypass
// validate_tensor_bounds() via integer wrap-around and trigger an OOB heap
// write.  The test spins up a real RPC server on 127.0.0.1, allocates a real
// buffer, then sends a crafted SET_TENSOR whose `data_ptr + offset + size`
// would wrap to a small value.  The server must REJECT the request (close the
// connection) without crashing, and must stay alive for new connections.
//
// This is a black-box test: it speaks the raw wire protocol over a TCP socket
// and mirrors the internal packed structs (rpc_tensor etc.) which are not
// exported in the public header.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <thread>
#include <chrono>

// ---------------------------------------------------------------------------
// Custom assertion that is NOT disabled by NDEBUG (the project builds in
// Release mode where standard assert() is a no-op).  A security test that
// silently passes because asserts are compiled away is worse than useless.
// Usage mirrors assert(): the message is embedded via && "description".
// ---------------------------------------------------------------------------
#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: assertion failed (%s:%d)\n", __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Platform socket abstraction
// ---------------------------------------------------------------------------
#ifdef _WIN32
#   define WIN32_LEAN_AND_MEAN
#   include <winsock2.h>
#   include <ws2tcpip.h>
#   pragma comment(lib, "ws2_32.lib")
    using socklen_t  = int;
    using recv_size  = int;
    using send_size  = int;
    static int sock_errno() { return WSAGetLastError(); }
    static void sock_close(SOCKET s) { closesocket(s); }
    static bool sock_init() {
        WSADATA wsa; return WSAStartup(MAKEWORD(2,2), &wsa) == 0;
    }
    using socket_t_native = SOCKET;
    static const socket_t_native INVALID_SOCK = INVALID_SOCKET;
#else
#   include <sys/socket.h>
#   include <netinet/in.h>
#   include <netinet/tcp.h>
#   include <arpa/inet.h>
#   include <unistd.h>
#   include <errno.h>
    using socket_t_native = int;
    static const socket_t_native INVALID_SOCK = -1;
    using recv_size = ssize_t;
    using send_size = ssize_t;
    static int sock_errno() { return errno; }
    static void sock_close(socket_t_native s) { close(s); }
    static bool sock_init() { return true; }
#endif

// ---------------------------------------------------------------------------
// Wire-protocol structs (must match ggml-rpc.cpp internals exactly)
// ---------------------------------------------------------------------------
#pragma pack(push, 1)

static constexpr int    RPC_MAX_DIMS      = 4;
static constexpr int    RPC_MAX_SRC       = 10;
static constexpr int    RPC_MAX_OP_PARAMS = 64;
static constexpr int    RPC_MAX_NAME      = 64;
static constexpr size_t RPC_CONN_CAPS_SZ  = 24;

struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[RPC_MAX_DIMS];
    uint32_t nb[RPC_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[RPC_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[RPC_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char     name[RPC_MAX_NAME];
    int32_t  use_count;
};
static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor must be 8-aligned");

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SZ];
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t padding;
    uint8_t conn_caps[RPC_CONN_CAPS_SZ];
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

#pragma pack(pop)

// Command IDs (must match enum rpc_cmd in ggml-rpc.cpp)
enum rpc_cmd_test : uint8_t {
    RPC_CMD_ALLOC_BUFFER    = 0,
    RPC_CMD_BUFFER_GET_BASE = 3,
    RPC_CMD_SET_TENSOR      = 6,
    RPC_CMD_HELLO           = 14,
};

// ---------------------------------------------------------------------------
// Socket helpers
// ---------------------------------------------------------------------------
static bool send_all(socket_t_native s, const void * buf, size_t len) {
    const char * p = (const char *)buf;
    while (len > 0) {
        send_size n = send(s, p, len, 0);
        if (n <= 0) {
            if (n < 0 && sock_errno() == 4 /*EINTR*/) continue; // interrupted
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

static bool recv_all(socket_t_native s, void * buf, size_t len) {
    char * p = (char *)buf;
    while (len > 0) {
        recv_size n = recv(s, p, len, 0);
        if (n == 0) return false;      // peer closed
        if (n < 0) {
            if (sock_errno() == 4 /*EINTR*/) continue;
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

// Send a framed message: u64 size prefix + payload (matches send_msg in ggml-rpc.cpp)
static bool send_framed(socket_t_native s, const void * msg, size_t msg_size) {
    uint64_t sz = (uint64_t)msg_size;
    if (!send_all(s, &sz, sizeof(sz))) return false;
    if (msg_size > 0 && !send_all(s, msg, msg_size)) return false;
    return true;
}

// Receive a framed message: read u64 size prefix + exactly msg_size bytes
static bool recv_framed(socket_t_native s, void * msg, size_t msg_size) {
    uint64_t sz = 0;
    if (!recv_all(s, &sz, sizeof(sz))) return false;
    if (sz != msg_size) return false;
    if (msg_size > 0 && !recv_all(s, msg, msg_size)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Connect to a host:port
// ---------------------------------------------------------------------------
static socket_t_native connect_to(const char * host, int port) {
    socket_t_native s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCK) return INVALID_SOCK;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) {
        sock_close(s);
        return INVALID_SOCK;
    }

    // Retry connect for up to 5s — server thread may still be binding
    for (int attempt = 0; attempt < 50; attempt++) {
        if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            return s;
        }
        if (sock_errno() == 4 /*EINTR*/) continue;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    sock_close(s);
    return INVALID_SOCK;
}

// ---------------------------------------------------------------------------
// RPC client helpers
// ---------------------------------------------------------------------------
static bool rpc_hello(socket_t_native s) {
    uint8_t cmd = RPC_CMD_HELLO;
    if (!send_all(s, &cmd, 1)) return false;

    rpc_msg_hello_req req;
    memset(&req, 0, sizeof(req));
    if (!send_framed(s, &req, sizeof(req))) return false;

    rpc_msg_hello_rsp rsp;
    if (!recv_framed(s, &rsp, sizeof(rsp))) return false;

    // We don't strictly validate the version here; we just need the handshake
    // to succeed so subsequent commands are accepted.
    return true;
}

static bool rpc_alloc_buffer(socket_t_native s, uint32_t device, uint64_t size,
                             rpc_msg_alloc_buffer_rsp & rsp) {
    uint8_t cmd = RPC_CMD_ALLOC_BUFFER;
    if (!send_all(s, &cmd, 1)) return false;

    rpc_msg_alloc_buffer_req req;
    req.device = device;
    req.size   = size;
    if (!send_framed(s, &req, sizeof(req))) return false;

    if (!recv_framed(s, &rsp, sizeof(rsp))) return false;
    return rsp.remote_ptr != 0; // 0 means allocation failed
}

static bool rpc_buffer_get_base(socket_t_native s, uint64_t remote_ptr,
                                uint64_t & base_ptr) {
    uint8_t cmd = RPC_CMD_BUFFER_GET_BASE;
    if (!send_all(s, &cmd, 1)) return false;

    rpc_msg_buffer_get_base_req req;
    req.remote_ptr = remote_ptr;
    if (!send_framed(s, &req, sizeof(req))) return false;

    rpc_msg_buffer_get_base_rsp rsp;
    if (!recv_framed(s, &rsp, sizeof(rsp))) return false;
    base_ptr = rsp.base_ptr;
    return true;
}

// Send a SET_TENSOR command with a crafted offset.
// The streaming SET_TENSOR wire format (from ggml-rpc.cpp):
//   [cmd:u8] [input_size:u64] [rpc_tensor] [cache_flag:u8] [offset:u64] [data: data_size bytes]
// where data_size = input_size - sizeof(rpc_tensor) - 1 - sizeof(uint64_t).
//
// On validation failure the server calls consume_remaining_data(data_size)
// then returns from rpc_serve_client, closing the connection.  We detect
// rejection by observing the socket close (recv returns 0) after sending all
// the data.
static bool send_set_tensor_oob(socket_t_native s,
                                const rpc_tensor & tensor,
                                uint64_t offset,
                                const void * data, size_t data_size) {
    uint8_t cmd = RPC_CMD_SET_TENSOR;
    if (!send_all(s, &cmd, 1)) return false;

    const uint8_t  cache_flag  = 0;
    const uint64_t header_size = sizeof(rpc_tensor) + sizeof(cache_flag) + sizeof(uint64_t);
    const uint64_t input_size  = header_size + (uint64_t)data_size;

    if (!send_all(s, &input_size, sizeof(input_size))) return false;
    if (!send_all(s, &tensor, sizeof(tensor)))         return false;
    if (!send_all(s, &cache_flag, sizeof(cache_flag))) return false;
    if (!send_all(s, &offset, sizeof(offset)))         return false;

    // Send the payload data.  Even though the server will reject the request,
    // it calls consume_remaining_data() which reads exactly data_size bytes
    // before closing — so we must send them all or the server blocks on recv.
    if (data_size > 0 && !send_all(s, data, data_size)) return false;

    return true;
}

// ---------------------------------------------------------------------------
// Build an rpc_tensor that points into a server-allocated buffer at base_ptr.
// We construct a simple 1-D F32 tensor of `ne0` elements.
// ---------------------------------------------------------------------------
static rpc_tensor make_tensor(uint64_t base_ptr, uint64_t buffer_ptr,
                               uint64_t ne0) {
    rpc_tensor t;
    memset(&t, 0, sizeof(t));
    t.id        = 1;
    t.type      = (uint32_t)GGML_TYPE_F32; // 0
    t.buffer    = buffer_ptr;              // server-side buffer handle
    t.ne[0]     = (uint32_t)ne0;
    t.ne[1]     = 1;
    t.ne[2]     = 1;
    t.ne[3]     = 1;
    t.nb[0]     = sizeof(float);
    t.nb[1]     = (uint32_t)(ne0 * sizeof(float));
    t.nb[2]     = (uint32_t)(ne0 * sizeof(float));
    t.nb[3]     = (uint32_t)(ne0 * sizeof(float));
    t.op        = 0; // GGML_OP_NONE
    t.flags     = 0;
    t.view_src  = 0;
    t.view_offs = 0;
    t.data      = base_ptr; // data pointer == buffer base (valid start)
    strncpy(t.name, "test", RPC_MAX_NAME - 1);
    return t;
}

// ---------------------------------------------------------------------------
// Pick a free TCP port for the test server.
// ---------------------------------------------------------------------------
static int pick_free_port() {
    socket_t_native s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCK) return 0;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;               // let OS choose
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        sock_close(s);
        return 0;
    }

    socklen_t alen = sizeof(addr);
    if (getsockname(s, (struct sockaddr *)&addr, &alen) != 0) {
        sock_close(s);
        return 0;
    }
    int port = ntohs(addr.sin_port);
    sock_close(s);
    return port;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// Test: near-UINT64_MAX offset causes data_ptr + offset + size to wrap.
// The old (vulnerable) validate_tensor_bounds would compute
//   data_ptr + offset + size  →  wraps to a small value < buffer_end  →  PASS
// and the streaming write would go OOB.
// The fixed version checks offset >= buffer_size first and rejects.
static void test_oob_offset_wrap(int port) {
    printf("Testing SET_TENSOR with near-UINT64_MAX offset (wrap attack)...\n");

    socket_t_native s = connect_to("127.0.0.1", port);
    TEST_CHECK(s != INVALID_SOCK && "failed to connect to RPC server");

    // Handshake
    TEST_CHECK(rpc_hello(s) && "HELLO handshake failed");

    // Allocate a small buffer (256 floats = 1KB)
    rpc_msg_alloc_buffer_rsp alloc_rsp;
    TEST_CHECK(rpc_alloc_buffer(s, 0, 256 * sizeof(float), alloc_rsp) && "ALLOC_BUFFER failed");

    // Get the base pointer of the allocated buffer
    uint64_t base_ptr = 0;
    TEST_CHECK(rpc_buffer_get_base(s, alloc_rsp.remote_ptr, base_ptr) && "BUFFER_GET_BASE failed");
    TEST_CHECK(base_ptr != 0 && "buffer base pointer is null");

    // Build a tensor pointing at the start of the buffer
    rpc_tensor tensor = make_tensor(base_ptr, alloc_rsp.remote_ptr, 256);

    // Craft the overflow: offset near UINT64_MAX so that
    //   data_ptr + offset + size  wraps to a small value.
    // data_ptr == base_ptr (a valid heap address, e.g. ~0x7f.... on 64-bit).
    // Choose offset = UINT64_MAX - base_ptr + buffer_end + 1 - data_size
    // so data_ptr + offset + data_size == buffer_end + 1 ... but simpler:
    // just use offset = 0xFFFFFFFFFFFFFFFF and a small data_size.
    // data_ptr + 0xFFFFFFFFFFFFFFFF wraps to data_ptr - 1, which is < base_ptr
    // (or wraps to something tiny).  The old check would compare
    //   (data_ptr + offset + size) > buffer_end  where the LHS wrapped small.
    const uint64_t evil_offset = 0xFFFFFFFFFFFFFFFFULL;
    const size_t   payload_size = 64; // small payload
    uint8_t payload[64];
    memset(payload, 0x41, sizeof(payload)); // 'A' fill — would corrupt heap if written

    bool sent = send_set_tensor_oob(s, tensor, evil_offset, payload, payload_size);
    TEST_CHECK(sent && "failed to send SET_TENSOR packet");
    (void)sent;

    // The server should reject the request and close the connection.
    // Detect closure: try to recv — should get 0 (EOF) or error, not data.
    char dummy;
    recv_size n = recv(s, &dummy, 1, 0);
    (void)n;
    TEST_CHECK(n <= 0 && "server did NOT close connection after OOB SET_TENSOR — possible OOB write!");
    sock_close(s);

    printf("  PASSED (server rejected OOB offset, connection closed)\n");
}

// Test: offset that is large but does NOT wrap — just past buffer end.
// Validates a straightforward out-of-bounds offset is also rejected.
static void test_oob_offset_large(int port) {
    printf("Testing SET_TENSOR with large (non-wrapping) OOB offset...\n");

    socket_t_native s = connect_to("127.0.0.1", port);
    TEST_CHECK(s != INVALID_SOCK && "failed to connect to RPC server");

    TEST_CHECK(rpc_hello(s) && "HELLO handshake failed");

    rpc_msg_alloc_buffer_rsp alloc_rsp;
    TEST_CHECK(rpc_alloc_buffer(s, 0, 256 * sizeof(float), alloc_rsp) && "ALLOC_BUFFER failed");

    uint64_t base_ptr = 0;
    TEST_CHECK(rpc_buffer_get_base(s, alloc_rsp.remote_ptr, base_ptr) && "BUFFER_GET_BASE failed");

    rpc_tensor tensor = make_tensor(base_ptr, alloc_rsp.remote_ptr, 256);

    // offset = buffer_size + 100 → clearly past the end, no wrap.
    // data_size is small.  This must be rejected.
    const uint64_t buffer_size = 256 * sizeof(float);
    const uint64_t evil_offset = buffer_size + 100;
    const size_t   payload_size = 32;
    uint8_t payload[32];
    memset(payload, 0x42, sizeof(payload));

    bool sent = send_set_tensor_oob(s, tensor, evil_offset, payload, payload_size);
    TEST_CHECK(sent && "failed to send SET_TENSOR packet");
    (void)sent;

    char dummy;
    recv_size n = recv(s, &dummy, 1, 0);
    (void)n;
    TEST_CHECK(n <= 0 && "server did NOT close connection after large OOB offset");
    sock_close(s);

    printf("  PASSED (server rejected large OOB offset)\n");
}

// Test: a VALID SET_TENSOR should succeed (write accepted, connection stays
// open for the next command).  This ensures the fix didn't break the happy path.
static void test_valid_set_tensor(int port) {
    printf("Testing valid SET_TENSOR (happy path regression)...\n");

    socket_t_native s = connect_to("127.0.0.1", port);
    TEST_CHECK(s != INVALID_SOCK && "failed to connect to RPC server");

    TEST_CHECK(rpc_hello(s) && "HELLO handshake failed");

    rpc_msg_alloc_buffer_rsp alloc_rsp;
    TEST_CHECK(rpc_alloc_buffer(s, 0, 256 * sizeof(float), alloc_rsp) && "ALLOC_BUFFER failed");

    uint64_t base_ptr = 0;
    TEST_CHECK(rpc_buffer_get_base(s, alloc_rsp.remote_ptr, base_ptr) && "BUFFER_GET_BASE failed");

    rpc_tensor tensor = make_tensor(base_ptr, alloc_rsp.remote_ptr, 256);

    // Valid: offset=0, data_size fits in buffer.  SET_TENSOR sends no response,
    // so the connection should remain open.  We verify by sending a second
    // command (DEVICE_COUNT is a simple no-arg command that returns a response).
    const uint64_t offset = 0;
    const size_t   payload_size = 64;
    uint8_t payload[64];
    memset(payload, 0x43, sizeof(payload));

    bool sent = send_set_tensor_oob(s, tensor, offset, payload, payload_size);
    TEST_CHECK(sent && "failed to send valid SET_TENSOR packet");
    (void)sent;

    // SET_TENSOR sends no response.  Send a follow-up ALLOC_BUFFER to prove
    // the connection survived (server is back in the command loop).
    rpc_msg_alloc_buffer_rsp alloc2;
    bool alive = rpc_alloc_buffer(s, 0, 128 * sizeof(float), alloc2);
    TEST_CHECK(alive && "follow-up ALLOC_BUFFER failed — connection died after valid SET_TENSOR");
    (void)alive; (void)alloc2;

    sock_close(s);
    printf("  PASSED (valid SET_TENSOR accepted, connection survived)\n");
}

// Test: server process is still alive after rejecting the OOB write.
// Connect a fresh socket and do a simple handshake.
static void test_server_alive_after_reject(int port) {
    printf("Testing server is still alive after OOB rejection...\n");

    socket_t_native s = connect_to("127.0.0.1", port);
    TEST_CHECK(s != INVALID_SOCK && "server process appears dead after OOB rejection");
    TEST_CHECK(rpc_hello(s) && "HELLO failed on fresh connection — server not accepting");
    sock_close(s);

    printf("  PASSED (server alive, accepting new connections)\n");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main() {
    if (!sock_init()) {
        fprintf(stderr, "Failed to initialize sockets\n");
        return 1;
    }

    int port = pick_free_port();
    if (port == 0) {
        fprintf(stderr, "Failed to pick a free port\n");
        return 1;
    }
    printf("Using port %d for test RPC server\n", port);

    // Find the CPU device for the server (device 0 may be BLAS/Accelerate on
    // macOS, which reports 0 MiB and cannot allocate buffers for RPC).
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        // fall back to first device if no CPU device found
        dev = ggml_backend_dev_get(0);
    }
    TEST_CHECK(dev != nullptr && "no backend device available");

    // Start the RPC server in a background thread.
    // ggml_backend_rpc_start_server runs an infinite accept loop, so it must
    // run on its own thread.  We don't join it — the process exits when main
    // returns and the test harness treats non-zero exit as failure.
    char endpoint[64];
    snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%d", port);

    // The server API takes a non-const ggml_backend_dev_t* (array of devices).
    ggml_backend_dev_t dev_arr[1] = { dev };

    std::thread server_thread([&dev_arr, &endpoint]() {
        ggml_backend_rpc_start_server(endpoint, /*cache_dir*/ nullptr, /*n_threads*/ 0, /*n_devices*/ 1, dev_arr);
    });
    server_thread.detach();

    // Give the server a moment to bind and start listening
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    // Run the tests
    test_oob_offset_wrap(port);
    test_oob_offset_large(port);
    test_server_alive_after_reject(port);
    test_valid_set_tensor(port);

    printf("\nAll SET_TENSOR bounds tests passed.\n");
    return 0;
}
