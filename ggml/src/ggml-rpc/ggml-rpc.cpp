#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"

#include <cinttypes>
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <netdb.h>
#  include <unistd.h>
#endif
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>

static const char * RPC_DEBUG = std::getenv("GGML_RPC_DEBUG");

#define LOG_DBG(...) \
    do { if (RPC_DEBUG) GGML_LOG_DEBUG(__VA_ARGS__); } while (0)


namespace fs = std::filesystem;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB

#ifdef _WIN32
typedef SOCKET sockfd_t;
using ssize_t = __int64;
#ifdef ACI_RPC_RING // ring platform helpers
static void ggml_rpc_usleep(unsigned int usec) {
    Sleep(usec / 1000);  // Windows Sleep takes milliseconds
}
static void close_socket(sockfd_t fd) {
    closesocket(fd);
}
#endif // ACI_RPC_RING
#else
typedef int sockfd_t;
#ifdef ACI_RPC_RING // ring platform helpers
static void ggml_rpc_usleep(unsigned int usec) {
    usleep(usec);
}
static void close_socket(sockfd_t fd) {
    close(fd);
}
#endif // ACI_RPC_RING
#endif

// Portable MSG_NOSIGNAL - prevents SIGPIPE when writing to closed sockets
#ifndef MSG_NOSIGNAL
#  define MSG_NOSIGNAL 0
#endif

// cross-platform socket
struct socket_t {
    sockfd_t fd;
    socket_t(sockfd_t fd) : fd(fd) {}
    ~socket_t() {
        LOG_DBG("[%s] closing socket %d\n", __func__, this->fd);
#ifdef _WIN32
        closesocket(this->fd);
#else
        close(this->fd);
#endif
    }
};

#ifdef ACI_RPC_RING // ring global state
// Global ring state for client-side coordination
// Master participates in ring as rank 0:
//   Master(0) → W1(1) → W2(2) → ... → WN(N) → Master(0)
static struct {
    std::atomic<bool> enabled{false};              // Ring topology is configured
    std::atomic<bool> compute_in_progress{false};  // Ring graph compute is currently executing
    std::vector<std::string> endpoints;
    uint32_t n_layers = 0;
    uint32_t n_world = 0;  // Total nodes including master (master + n_workers)
    std::atomic<uint32_t> sequence_counter{0};

    // Master's ring sockets (master is rank 0)
    sockfd_t ring_listen_fd = -1;              // Listen for connection from last worker
    std::shared_ptr<socket_t> ring_send_sock;  // Send to first worker (W1)
    std::shared_ptr<socket_t> ring_recv_sock;  // Receive from last worker (WN)
    int ring_listen_port = 0;                  // Port master listens on (base + 1000 + 0)
    std::atomic<bool> ring_connections_ready{false};  // Whether ring connections are established
} g_ring_state;
#endif // ACI_RPC_RING

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    char padding[4];
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");
static_assert(RPC_CMD_COUNT == 17, "RPC_CMD_COUNT must be 17 (standard commands 0-16)");
#ifdef ACI_RPC_RING // ring command enum assertions
static_assert(RPC_CMD_RING_INIT == 20, "RPC_CMD_RING_INIT must be 20");
static_assert(RPC_CMD_RING_FORWARD == 21, "RPC_CMD_RING_FORWARD must be 21");
static_assert(RPC_CMD_RING_SYNC == 22, "RPC_CMD_RING_SYNC must be 22");
static_assert(RPC_CMD_RING_COMPUTE == 23, "RPC_CMD_RING_COMPUTE must be 23");
#endif // ACI_RPC_RING

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

// Helper function to get size_t value from environment variable
static size_t getenv_size_t(const char *key, size_t default_value) {
    const char *value = std::getenv(key);
    if (value) {
        char *endptr = nullptr;
        unsigned long long parsed = strtoull(value, &endptr, 10);
        if (endptr && *endptr == '\0') {
            return static_cast<size_t>(parsed);
        }
        GGML_LOG_WARN("[RPC] Invalid value for %s: '%s', using default %" PRIu64 "\n",
                      key, value, static_cast<uint64_t>(default_value));
    }
    return default_value;
}

// Configurable thresholds (can be overridden via environment variables)
static size_t get_hash_threshold() {
    static size_t threshold = getenv_size_t("GGML_RPC_HASH_THRESHOLD", HASH_THRESHOLD);
    return threshold;
}

static size_t get_chunked_threshold() {
    static size_t threshold = getenv_size_t("GGML_RPC_CHUNKED_THRESHOLD", 256ull * 1024 * 1024);
    return threshold;
}

static size_t get_chunk_size() {
    static size_t chunk_size = getenv_size_t("GGML_RPC_CHUNK_SIZE", 128ull * 1024 * 1024);
    return chunk_size;
}

#ifdef ACI_RPC_RING // ring connect retry configuration
static int get_ring_connect_retries() {
    static int retries = (int)getenv_size_t("GGML_RPC_RING_CONNECT_RETRIES", 30);
    return retries;
}

static int get_ring_connect_delay_ms() {
    static int delay = (int)getenv_size_t("GGML_RPC_RING_CONNECT_DELAY_MS", 1000);
    return delay;
}
#endif // ACI_RPC_RING

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
};

#pragma pack(pop)

// RPC data structures

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_buffer_type_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    size_t      alignment;
    size_t      max_size;
};

struct graph_cache {

    bool is_cached(const ggml_cgraph * cgraph) {
        if ((int)last_graph.size() != cgraph->n_nodes) {
            return false;
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (memcmp(&last_graph[i], cgraph->nodes[i], sizeof(ggml_tensor)) != 0) {
                return false;
            }
        }
        return true;
    }

    void add(const ggml_cgraph * cgraph) {
        last_graph.resize(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            memcpy(&last_graph[i], cgraph->nodes[i], sizeof(ggml_tensor));
        }
    }

    std::vector<ggml_tensor> last_graph;
};

struct ggml_backend_rpc_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    graph_cache gc;
};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<socket_t> sock;
    void * base_ptr;
    uint64_t remote_ptr;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len) {
    const uint64_t fnv_prime = 0x100000001b3ULL;
    uint64_t hash = 0xcbf29ce484222325ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

static std::shared_ptr<socket_t> make_socket(sockfd_t fd) {
#ifdef _WIN32
    if (fd == INVALID_SOCKET) {
        return nullptr;
    }
#else
    if (fd < 0) {
        return nullptr;
    }
#endif
    return std::make_shared<socket_t>(fd);
}

static bool set_no_delay(sockfd_t sockfd) {
    int flag = 1;
    // set TCP_NODELAY to disable Nagle's algorithm
    int ret = setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(int));
    return ret == 0;
}

#ifdef ACI_RPC_RING // ring debugging helper
static void print_socket_info(sockfd_t sockfd, const char* label) {
    struct sockaddr_in local_addr, peer_addr;
    socklen_t addr_len = sizeof(local_addr);

    char local_ip[INET_ADDRSTRLEN] = "unknown";
    char peer_ip[INET_ADDRSTRLEN] = "unknown";
    int local_port = 0, peer_port = 0;

    if (getsockname(sockfd, (struct sockaddr*)&local_addr, &addr_len) == 0) {
        inet_ntop(AF_INET, &local_addr.sin_addr, local_ip, sizeof(local_ip));
        local_port = ntohs(local_addr.sin_port);
    }

    addr_len = sizeof(peer_addr);
    if (getpeername(sockfd, (struct sockaddr*)&peer_addr, &addr_len) == 0) {
        inet_ntop(AF_INET, &peer_addr.sin_addr, peer_ip, sizeof(peer_ip));
        peer_port = ntohs(peer_addr.sin_port);
    }

    LOG_DBG("[Socket] %s (fd=%d): local=%s:%d, peer=%s:%d\n",
           label, sockfd, local_ip, local_port, peer_ip, peer_port);
}
#endif // ACI_RPC_RING

static bool set_reuse_addr(sockfd_t sockfd) {
    int flag = 1;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, (char *)&flag, sizeof(int));
    return ret == 0;
}

#ifdef ACI_RPC_RING // ring recv timeout helper
static bool set_recv_timeout(sockfd_t sockfd, int timeout_sec) {
#ifdef _WIN32
    DWORD timeout_ms = timeout_sec * 1000;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout_ms, sizeof(timeout_ms));
#else
    struct timeval tv;
    tv.tv_sec = timeout_sec;
    tv.tv_usec = 0;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    return ret == 0;
}
#endif // ACI_RPC_RING

static std::shared_ptr<socket_t> socket_connect(const char * host, int port) {
    struct sockaddr_in addr;
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    auto sock_ptr = make_socket(sockfd);
    if (sock_ptr == nullptr) {
        return nullptr;
    }
    if (!set_no_delay(sockfd)) {
        GGML_LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    struct hostent * server = gethostbyname(host);
    if (server == NULL) {
        GGML_LOG_ERROR("Cannot resolve host '%s'\n", host);
        return nullptr;
    }
    memcpy(&addr.sin_addr.s_addr, server->h_addr, server->h_length);
    if (connect(sock_ptr->fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        return nullptr;
    }
    return sock_ptr;
}

static std::shared_ptr<socket_t> socket_accept(sockfd_t srv_sockfd
#ifdef ACI_RPC_RING
    , int timeout_sec = -1
#endif // ACI_RPC_RING
) {
#ifdef ACI_RPC_RING // ring accept timeout
    if (timeout_sec >= 0) {
        fd_set read_fds;
        FD_ZERO(&read_fds);
        FD_SET(srv_sockfd, &read_fds);
        struct timeval tv;
        tv.tv_sec = timeout_sec;
        tv.tv_usec = 0;
        int ret = select((int)srv_sockfd + 1, &read_fds, NULL, NULL, &tv);
        if (ret <= 0) {
            if (ret == 0) {
                GGML_LOG_ERROR("socket_accept: timeout after %d seconds\n", timeout_sec);
            } else {
                GGML_LOG_ERROR("socket_accept: select failed\n");
            }
            return nullptr;
        }
    }
#endif // ACI_RPC_RING
    auto client_socket_fd = accept(srv_sockfd, NULL, NULL);
    auto client_socket = make_socket(client_socket_fd);
    if (client_socket == nullptr) {
        return nullptr;
    }
    if (!set_no_delay(client_socket_fd)) {
        GGML_LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    return client_socket;
}

static std::shared_ptr<socket_t> create_server_socket(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    auto sock = make_socket(sockfd);
    if (sock == nullptr) {
        return nullptr;
    }
    if (!set_reuse_addr(sockfd)) {
        GGML_LOG_ERROR("Failed to set SO_REUSEADDR\n");
        return nullptr;
    }
    if (inet_addr(host) == INADDR_NONE) {
        GGML_LOG_ERROR("Invalid host address: %s\n", host);
        return nullptr;
    }
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = inet_addr(host);
    serv_addr.sin_port = htons(port);

    if (bind(sockfd, (struct sockaddr *) &serv_addr, sizeof(serv_addr)) < 0) {
        return nullptr;
    }
    if (listen(sockfd, 1) < 0) {
        return nullptr;
    }
    return sock;
}

static bool send_data(sockfd_t sockfd, const void * data, size_t size) {
    size_t bytes_sent = 0;
    while (bytes_sent < size) {
        size_t size_to_send = std::min(size - bytes_sent, MAX_CHUNK_SIZE);
        ssize_t n = send(sockfd, (const char *)data + bytes_sent, size_to_send, MSG_NOSIGNAL);
        if (n < 0) {
            GGML_LOG_ERROR("send failed (bytes_sent=%zu, size_to_send=%zu)\n",
                           bytes_sent, size_to_send);
            return false;
        }
        bytes_sent += (size_t)n;
    }
    return true;
}

static bool recv_data(sockfd_t sockfd, void * data, size_t size) {
    size_t bytes_recv = 0;
    while (bytes_recv < size) {
        size_t size_to_recv = std::min(size - bytes_recv, MAX_CHUNK_SIZE);
        ssize_t n = recv(sockfd, (char *)data + bytes_recv, size_to_recv, 0);
        if (n < 0) {
            GGML_LOG_ERROR("recv failed (fd=%d, bytes_recv=%zu, size_to_recv=%zu, errno=%d)\n",
                           sockfd, bytes_recv, size_to_recv, errno);
            return false;
        }
        if (n == 0) {
            if (bytes_recv == 0) {
                GGML_LOG_WARN("recv returned 0 (fd=%d, peer closed at message boundary)\n", sockfd);
            } else {
                GGML_LOG_ERROR("recv returned 0 (fd=%d, peer closed mid-transfer, bytes_recv=%zu/%zu)\n",
                               sockfd, bytes_recv, size);
            }
            return false;
        }
        bytes_recv += (size_t)n;
    }
    return true;
}

static bool send_msg(sockfd_t sockfd, const void * msg, size_t msg_size) {
    if (!send_data(sockfd, &msg_size, sizeof(msg_size))) {
        return false;
    }
    return send_data(sockfd, msg, msg_size);
}

static bool recv_msg(sockfd_t sockfd, void * msg, size_t msg_size) {
    uint64_t size;
    if (!recv_data(sockfd, &size, sizeof(size))) {
        GGML_LOG_ERROR("recv_msg: failed to recv size\n");
        return false;
    }
    if (size != msg_size) {
        GGML_LOG_ERROR("recv_msg: size mismatch: got %" PRIu64 ", expected %zu\n", size, msg_size);
        return false;
    }
    return recv_data(sockfd, msg, msg_size);
}

static bool recv_msg(sockfd_t sockfd, std::vector<uint8_t> & input) {
    uint64_t size;
    if (!recv_data(sockfd, &size, sizeof(size))) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::bad_alloc & e) {
        GGML_LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return recv_data(sockfd, input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    port = std::stoi(endpoint.substr(pos + 1));
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// No response
static bool send_rpc_cmd(const std::shared_ptr<socket_t> & sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    uint8_t cmd_byte = cmd;
    if (!send_data(sock->fd, &cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    if (!send_data(sock->fd, &input_size, sizeof(input_size))) {
        return false;
    }
    if (!send_data(sock->fd, input, input_size)) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(const std::shared_ptr<socket_t> & sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    // TODO: currently the output_size is always known, do we need support for commands with variable output size?
    // even if we do, we can skip sending output_size from the server for commands with known output size
    uint64_t out_size;
    if (!recv_data(sock->fd, &out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!recv_data(sock->fd, output, output_size)) {
        return false;
    }
    return true;
}

#ifdef ACI_RPC_RING // ring RPC command variants
static bool send_ring_cmd(const std::shared_ptr<socket_t> & sock, enum rpc_ring_cmd cmd, const void * input, size_t input_size) {
    uint8_t cmd_byte = cmd;
    if (!send_data(sock->fd, &cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    if (!send_data(sock->fd, &input_size, sizeof(input_size))) {
        return false;
    }
    if (!send_data(sock->fd, input, input_size)) {
        return false;
    }
    return true;
}

static bool send_ring_cmd(const std::shared_ptr<socket_t> & sock, enum rpc_ring_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_ring_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!recv_data(sock->fd, &out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!recv_data(sock->fd, output, output_size)) {
        return false;
    }
    return true;
}
#endif // ACI_RPC_RING

// RPC client-side implementation

#ifdef ACI_RPC_RING // socket liveness check for ring reconnection
// Check if socket is still connected (not closed by peer)
// Uses select with zero timeout to check for errors without blocking
static bool socket_is_alive(sockfd_t sockfd) {
    fd_set read_fds, error_fds;
    FD_ZERO(&read_fds);
    FD_ZERO(&error_fds);
    FD_SET(sockfd, &read_fds);
    FD_SET(sockfd, &error_fds);
    struct timeval tv = {0, 0};  // zero timeout = non-blocking check
    int ret = select((int)sockfd + 1, &read_fds, NULL, &error_fds, &tv);
    if (ret < 0) {
        return false;  // select error
    }
    if (FD_ISSET(sockfd, &error_fds)) {
        return false;  // socket has error
    }
    if (FD_ISSET(sockfd, &read_fds)) {
        // Socket is readable - check if it's a close notification (recv returns 0)
        char buf;
        ssize_t n = recv(sockfd, &buf, 1, MSG_PEEK);
        if (n == 0) {
            return false;  // peer closed connection
        }
        if (n < 0) {
#ifdef _WIN32
            int err = WSAGetLastError();
            if (err != WSAEWOULDBLOCK) {
                return false;
            }
#else
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                return false;
            }
#endif
        }
    }
    return true;
}
#endif // ACI_RPC_RING

static bool check_server_version(const std::shared_ptr<socket_t> & sock) {
    rpc_msg_hello_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, nullptr, 0, &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        GGML_LOG_ERROR("RPC server version mismatch: %d.%d.%d\n", response.major, response.minor, response.patch);
        return false;
    }
    if (response.minor != RPC_PROTO_MINOR_VERSION || response.patch != RPC_PROTO_PATCH_VERSION) {
        GGML_LOG_INFO("WARNING: RPC server version mismatch: %d.%d.%d\n", response.major, response.minor, response.patch);
    }
    return true;
}

static std::shared_ptr<socket_t> get_socket(const std::string & endpoint) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::unordered_map<std::string, std::weak_ptr<socket_t>> sockets;
    static bool initialized = false;

    auto it = sockets.find(endpoint);
    if (it != sockets.end()) {
        if (auto sock = it->second.lock()) {
#ifdef ACI_RPC_RING // ring socket liveness check + reconnection
            // Verify socket is still alive (not closed by server)
            if (socket_is_alive(sock->fd)) {
                return sock;
            }
            // Socket was closed, remove from cache and reconnect
            LOG_DBG("[%s] cached socket for %s is dead, reconnecting\n", __func__, endpoint.c_str());
            sockets.erase(it);
#else
            return sock;
#endif // ACI_RPC_RING
        }
    }
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        GGML_LOG_ERROR("Failed to parse endpoint: %s\n", endpoint.c_str());
        return nullptr;
    }
#ifdef _WIN32
    if (!initialized) {
        WSADATA wsaData;
        int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
        if (res != 0) {
            return nullptr;
        }
        initialized = true;
    }
#else
    GGML_UNUSED(initialized);
#endif
    auto sock = socket_connect(host.c_str(), port);
    if (sock == nullptr) {
        return nullptr;
    }
    if (!check_server_version(sock)) {
        return nullptr;
    }
    LOG_DBG("[%s] connected to %s, sockfd=%d\n", __func__, endpoint.c_str(), sock->fd);
    sockets[endpoint] = sock;
    return sock;
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_msg_free_buffer_req request = {ctx->remote_ptr};
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_FREE_BUFFER, &request, sizeof(request), nullptr, 0);
    RPC_STATUS_ASSERT(status);
    delete ctx;
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    rpc_msg_buffer_get_base_req request = {ctx->remote_ptr};
    rpc_msg_buffer_get_base_rsp response;
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_BUFFER_GET_BASE, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}

static rpc_tensor serialize_tensor(const ggml_tensor * tensor) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        result.buffer = ctx != nullptr ? ctx->remote_ptr : 0;
        result.data = reinterpret_cast<uint64_t>(tensor->data);
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    memset(result.padding, 0, sizeof(result.padding));

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        rpc_msg_init_tensor_req request;

        request.tensor = serialize_tensor(tensor);

        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_INIT_TENSOR, &request, sizeof(request), nullptr, 0);
        RPC_STATUS_ASSERT(status);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);

    // Check hash for deduplication if enabled
    const size_t hash_threshold = get_hash_threshold();
    if (size > hash_threshold) {
        rpc_msg_set_tensor_hash_req request;
        request.tensor = rpc_tensor;
        request.offset = offset;
        request.hash = fnv_hash((const uint8_t*)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_SET_TENSOR_HASH, &request, sizeof(request), &response, sizeof(response));
        RPC_STATUS_ASSERT(status);
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
    }
    
    // Threshold for switching to chunked sending
    const size_t chunked_threshold = get_chunked_threshold();

    if (size < chunked_threshold) {
        // Small tensors: use original implementation
        size_t input_size = sizeof(rpc_tensor) + sizeof(uint64_t) + size;
        std::vector<uint8_t> input(input_size, 0);
        memcpy(input.data(), &rpc_tensor, sizeof(rpc_tensor));
        memcpy(input.data() + sizeof(rpc_tensor), &offset, sizeof(offset));
        memcpy(input.data() + sizeof(rpc_tensor) + sizeof(offset), data, size);
        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_SET_TENSOR, input.data(), input.size());
        RPC_STATUS_ASSERT(status);
    } else {
        // Large tensors: send in chunks without allocating full size
        const size_t chunk_size = get_chunk_size();
        
        // First, send the command and total message size
        const size_t header_size = sizeof(rpc_tensor) + sizeof(uint64_t);
        const size_t total_size = header_size + size;
        
        // Send RPC command header
        uint8_t cmd = RPC_CMD_SET_TENSOR;
        bool status = send_data(ctx->sock->fd, &cmd, sizeof(cmd));
        RPC_STATUS_ASSERT(status);
        
        // Send total message size
        uint64_t msg_size = total_size;
        status = send_data(ctx->sock->fd, &msg_size, sizeof(msg_size));
        RPC_STATUS_ASSERT(status);
        
        // Send tensor header
        status = send_data(ctx->sock->fd, &rpc_tensor, sizeof(rpc_tensor));
        RPC_STATUS_ASSERT(status);
        
        // Send offset
        status = send_data(ctx->sock->fd, &offset, sizeof(offset));
        RPC_STATUS_ASSERT(status);
        
        // Send data in chunks directly from source buffer
        const uint8_t* src = (const uint8_t*)data;
        size_t bytes_sent = 0;

        while (bytes_sent < size) {
            size_t current_chunk = std::min(chunk_size, size - bytes_sent);

            status = send_data(ctx->sock->fd, src + bytes_sent, current_chunk);
            RPC_STATUS_ASSERT(status);

            bytes_sent += current_chunk;
            
            // Log progress for very large transfers
            if (size > 1024 * 1024 * 1024) { // > 1GB
                GGML_LOG_INFO("[%s] Send progress: %zu / %zu bytes (%.1f%%)\n",
                              __func__, bytes_sent, size,
                              100.0 * bytes_sent / size);
            }
        }
        
        // No result expected from server for SET_TENSOR command
    }
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
#ifdef ACI_RPC_RING // skip tensor fetch during ring compute
    // During ring compute, skip RPC tensor operations - the ring flow handles data movement
    if (g_ring_state.compute_in_progress) {
        LOG_DBG("[RPC] get_tensor skipped during ring compute: tensor=%s\n",
               tensor->name[0] ? tensor->name : "?");
        memset(data, 0, size);  // Zero-fill as a fallback
        return;
    }
#endif // ACI_RPC_RING
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_msg_get_tensor_req request;
    request.tensor = serialize_tensor(tensor);
    request.offset = offset;
    request.size = size;
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_GET_TENSOR, &request, sizeof(request), data, size);
    RPC_STATUS_ASSERT(status);
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->sock != dst_ctx->sock) {
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        rpc_msg_copy_tensor_req request;
        request.src = serialize_tensor(src);
        request.dst = serialize_tensor(dst);
        rpc_msg_copy_tensor_rsp response;
        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_COPY_TENSOR, &request, sizeof(request), &response, sizeof(response));
        RPC_STATUS_ASSERT(status);
        return response.result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_msg_buffer_clear_req request = {ctx->remote_ptr, value};
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_BUFFER_CLEAR, &request, sizeof(request), nullptr, 0);
    RPC_STATUS_ASSERT(status);
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    rpc_msg_alloc_buffer_req request = {buft_ctx->device, size};
    rpc_msg_alloc_buffer_rsp response;
    auto sock = get_socket(buft_ctx->endpoint);
    bool status = send_rpc_cmd(sock, RPC_CMD_ALLOC_BUFFER, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    if (response.remote_ptr != 0) {
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{sock, nullptr, response.remote_ptr},
            response.remote_size);
        return buffer;
    } else {
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<socket_t> & sock, uint32_t device) {
    rpc_msg_get_alignment_req request = {device};
    rpc_msg_get_alignment_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_ALIGNMENT, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<socket_t> & sock, uint32_t device) {
    rpc_msg_get_max_size_req request = {device};
    rpc_msg_get_max_size_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_MAX_SIZE, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // ops that require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= tensor->op == GGML_OP_FLASH_ATTN_EXT;
    rpc_get |= tensor->op == GGML_OP_MUL_MAT_ID;

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
        auto sock = get_socket(buft_ctx->endpoint);

        rpc_msg_get_alloc_size_req request = {
            /*.device =*/ buft_ctx->device,
            /*.tensor =*/ serialize_tensor(tensor),
            /*.srcs   =*/ {},
        };

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request.srcs[i] = serialize_tensor(tensor->src[i]);
        }

        // TODO: cache the alloc responses to avoid extra RPC calls?
        rpc_msg_get_alloc_size_rsp response;
        bool status = send_rpc_cmd(sock, RPC_CMD_GET_ALLOC_SIZE, &request, sizeof(request), &response, sizeof(response));
        RPC_STATUS_ASSERT(status);

        return response.alloc_size;
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    delete rpc_ctx;
    delete backend;
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    // this is no-op because we don't have any async operations
}

static void add_tensor(ggml_tensor * tensor, std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor*> & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], tensors, visited);
    }
    add_tensor(tensor->view_src, tensors, visited);
    tensors.push_back(serialize_tensor(tensor));
}

static void serialize_graph(uint32_t device, const ggml_cgraph * cgraph, std::vector<uint8_t> & output) {
    uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor*> visited;
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], tensors, visited);
    }
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    uint32_t n_tensors = tensors.size();
    int output_size = 2*sizeof(uint32_t) + n_nodes * sizeof(uint64_t) + sizeof(uint32_t) + n_tensors * sizeof(rpc_tensor);
    output.resize(output_size, 0);
    uint8_t * dest = output.data();
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &n_nodes, sizeof(n_nodes));
    dest += sizeof(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        memcpy(dest + i * sizeof(uint64_t), &cgraph->nodes[i], sizeof(uint64_t));
    }
    dest += n_nodes * sizeof(uint64_t);
    memcpy(dest, &n_tensors, sizeof(n_tensors));
    dest += sizeof(n_tensors);
    rpc_tensor * out_tensors = (rpc_tensor *)dest;
    memcpy(out_tensors, tensors.data(), n_tensors * sizeof(rpc_tensor));
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    GGML_ASSERT(cgraph->n_nodes > 0);

#ifdef ACI_RPC_RING // ring mode graph compute
    LOG_DBG("[RPC graph_compute] device=%u, n_nodes=%d, ring_enabled=%d, ring_ready=%d\n",
                  rpc_ctx->device, cgraph->n_nodes, g_ring_state.enabled.load(), g_ring_state.ring_connections_ready.load());

    // Ring mode: master participates in ring
    // Flow: Master → W1 → W2 → ... → WN → Master
    if (g_ring_state.enabled) {
        LOG_DBG("[RPC graph_compute] Using RING mode for device %u\n", rpc_ctx->device);
        if (!g_ring_state.ring_connections_ready) {
            GGML_LOG_ERROR("[RPC Ring] Ring connections not ready\n");
            return GGML_STATUS_FAILED;
        }

        // Mark ring compute as in progress to block normal tensor ops
        g_ring_state.compute_in_progress = true;

        // Get next sequence ID
        uint32_t sequence_id = g_ring_state.sequence_counter.fetch_add(1);

        // Serialize graph data
        std::vector<uint8_t> graph_data;
        serialize_graph(rpc_ctx->device, cgraph, graph_data);

        // Build ring compute request: sequence_id (4 bytes) + graph_data
        std::vector<uint8_t> input;
        input.resize(sizeof(uint32_t) + graph_data.size());
        memcpy(input.data(), &sequence_id, sizeof(sequence_id));
        memcpy(input.data() + sizeof(sequence_id), graph_data.data(), graph_data.size());

        // Step 1: Send RING_COMPUTE to ALL workers via RPC (they need the graph description)
        LOG_DBG("[RPC Ring] Step 1: Sending RING_COMPUTE to all %zu workers, seq=%u\n",
                g_ring_state.endpoints.size(), sequence_id);

        for (size_t i = 0; i < g_ring_state.endpoints.size(); i++) {
            auto sock = get_socket(g_ring_state.endpoints[i]);
            if (sock == nullptr) {
                GGML_LOG_ERROR("[RPC Ring] Failed to connect to worker %zu: %s\n",
                              i, g_ring_state.endpoints[i].c_str());
                g_ring_state.compute_in_progress = false;
                return GGML_STATUS_FAILED;
            }

            LOG_DBG("[RPC Ring] Step 1: Sending RING_COMPUTE to worker %zu (%s), size=%zu\n",
                          i, g_ring_state.endpoints[i].c_str(), input.size());
            bool status = send_ring_cmd(sock, RPC_CMD_RING_COMPUTE, input.data(), input.size());
            if (!status) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send RING_COMPUTE to worker %zu\n", i);
                g_ring_state.compute_in_progress = false;
                return GGML_STATUS_FAILED;
            }
            LOG_DBG("[RPC Ring] Step 1: RING_COMPUTE sent to worker %zu\n", i);
        }

        LOG_DBG("[RPC Ring] Step 1 COMPLETE: RING_COMPUTE sent to all workers\n");

        // Step 2: Send initial activation to W1 via ring socket
        LOG_DBG("[RPC Ring] Step 2: Finding LOCAL input tensor for activation...\n");
        // Find the first input tensor in the graph that's on a LOCAL backend (not RPC)
        // This avoids deadlock where we try to fetch data from RPC while worker is waiting
        ggml_tensor * input_tensor = nullptr;
        for (int i = 0; i < cgraph->n_nodes && input_tensor == nullptr; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (node != nullptr) {
                // Look for input/leaf tensors on LOCAL backends only
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    ggml_tensor * src = node->src[s];
                    if (src != nullptr && src->buffer != nullptr) {
                        const char* buf_name = ggml_backend_buffer_name(src->buffer);
                        // Skip RPC backends - they would cause deadlock
                        if (strncmp(buf_name, "RPC", 3) != 0) {
                            input_tensor = src;
                            break;
                        }
                    }
                }
            }
        }

        if (input_tensor != nullptr) {
            // Send input tensor to W1 via ring socket
            size_t tensor_size = ggml_nbytes(input_tensor);
            const char* backend_name = input_tensor->buffer ?
                ggml_backend_buffer_name(input_tensor->buffer) : "null";
            LOG_DBG("[RPC Ring] Step 2: Found LOCAL input tensor size=%zu, type=%d, backend=%s, sending to W1\n",
                          tensor_size, input_tensor->type, backend_name);
            std::vector<uint8_t> tensor_data(tensor_size);
            LOG_DBG("[RPC Ring] Step 2: Calling ggml_backend_tensor_get...\n");
            ggml_backend_tensor_get(input_tensor, tensor_data.data(), 0, tensor_size);
            LOG_DBG("[RPC Ring] Step 2: ggml_backend_tensor_get completed\n");

            // Send via ring using the forward protocol
            LOG_DBG("[RPC Ring] Step 2: Sending ring forward command to W1 (fd=%d)\n",
                          g_ring_state.ring_send_sock->fd);
            uint8_t cmd = RPC_CMD_RING_FORWARD;
            if (!send_data(g_ring_state.ring_send_sock->fd, &cmd, 1)) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send ring forward command\n");
                return GGML_STATUS_FAILED;
            }

            rpc_msg_ring_forward_header header;
            header.ne[0] = input_tensor->ne[0];
            header.ne[1] = input_tensor->ne[1];
            header.ne[2] = input_tensor->ne[2];
            header.ne[3] = input_tensor->ne[3];
            header.tensor_size = tensor_size;
            header.layer_idx = 0;
            header.sequence_id = sequence_id;
            header.tensor_type = input_tensor->type;
            header.flags = 1;  // flags=1 means first tensor in sequence

            LOG_DBG("[RPC Ring] Step 2: Sending header (ne=[%lld,%lld,%lld,%lld], size=%zu)\n",
                          (long long)header.ne[0], (long long)header.ne[1],
                          (long long)header.ne[2], (long long)header.ne[3], tensor_size);
            if (!send_data(g_ring_state.ring_send_sock->fd, &header, sizeof(header))) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send ring forward header\n");
                return GGML_STATUS_FAILED;
            }

            LOG_DBG("[RPC Ring] Step 2: Sending tensor data (%zu bytes)\n", tensor_size);
            if (!send_data(g_ring_state.ring_send_sock->fd, tensor_data.data(), tensor_size)) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send ring forward data\n");
                return GGML_STATUS_FAILED;
            }

            LOG_DBG("[RPC Ring] Step 2 COMPLETE: Sent initial activation to W1: %zu bytes\n", tensor_size);
        } else {
            // No local input tensor found - this means all tensors are on RPC backends
            // Send a "no activation" signal (flags=0, size=0) so worker doesn't wait forever
            GGML_LOG_WARN("[RPC Ring] Step 2: No LOCAL input tensor found (all on RPC), sending empty activation\n");

            uint8_t cmd = RPC_CMD_RING_FORWARD;
            if (!send_data(g_ring_state.ring_send_sock->fd, &cmd, 1)) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send empty ring forward command\n");
                return GGML_STATUS_FAILED;
            }

            rpc_msg_ring_forward_header header;
            memset(&header, 0, sizeof(header));
            header.sequence_id = sequence_id;
            header.flags = 0;  // flags=0 means no real activation data
            header.tensor_size = 0;

            if (!send_data(g_ring_state.ring_send_sock->fd, &header, sizeof(header))) {
                GGML_LOG_ERROR("[RPC Ring] Failed to send empty ring forward header\n");
                return GGML_STATUS_FAILED;
            }

            LOG_DBG("[RPC Ring] Step 2 COMPLETE: Sent empty activation signal\n");
        }

        // Step 3: Receive final output from WN via ring socket
        LOG_DBG("[RPC Ring] Step 3: Waiting for output from WN (fd=%d)...\n",
                      g_ring_state.ring_recv_sock->fd);
        print_socket_info(g_ring_state.ring_recv_sock->fd, "Master ring_recv before recv");

        uint8_t recv_cmd;
        if (!recv_data(g_ring_state.ring_recv_sock->fd, &recv_cmd, 1)) {
            GGML_LOG_ERROR("[RPC Ring] Failed to receive ring result command\n");
            return GGML_STATUS_FAILED;
        }
        LOG_DBG("[RPC Ring] Step 3: Received cmd byte = %d\n", recv_cmd);

        if (recv_cmd != RPC_CMD_RING_FORWARD) {
            GGML_LOG_ERROR("[RPC Ring] Unexpected command from ring: %d\n", recv_cmd);
            return GGML_STATUS_FAILED;
        }

        LOG_DBG("[RPC Ring] Step 3: Receiving header...\n");
        rpc_msg_ring_forward_header recv_header;
        if (!recv_data(g_ring_state.ring_recv_sock->fd, &recv_header, sizeof(recv_header))) {
            GGML_LOG_ERROR("[RPC Ring] Failed to receive ring result header\n");
            return GGML_STATUS_FAILED;
        }
        LOG_DBG("[RPC Ring] Step 3: Received header, tensor_size=%zu, seq=%u\n",
                      (size_t)recv_header.tensor_size, recv_header.sequence_id);

        std::vector<uint8_t> result_data(recv_header.tensor_size);
        LOG_DBG("[RPC Ring] Step 3: Receiving %zu bytes of tensor data...\n", (size_t)recv_header.tensor_size);
        if (!recv_data(g_ring_state.ring_recv_sock->fd, result_data.data(), recv_header.tensor_size)) {
            GGML_LOG_ERROR("[RPC Ring] Failed to receive ring result data\n");
            return GGML_STATUS_FAILED;
        }

        LOG_DBG("[RPC Ring] Step 3 COMPLETE: Received result from ring: %zu bytes, seq=%u\n",
                (size_t)recv_header.tensor_size, recv_header.sequence_id);

        // Step 4: Collect RPC acks from all workers (they send ack after forwarding)
        LOG_DBG("[RPC Ring] Step 4: Collecting acks from %zu workers...\n", g_ring_state.endpoints.size());
        for (size_t i = 0; i < g_ring_state.endpoints.size(); i++) {
            auto sock = get_socket(g_ring_state.endpoints[i]);
            uint8_t ack = 0;
            // Use recv_msg to match worker's send_msg (which includes size prefix)
            if (!recv_msg(sock->fd, &ack, sizeof(ack))) {
                GGML_LOG_ERROR("[RPC Ring] Failed to receive ack from worker %zu\n", i);
                return GGML_STATUS_FAILED;
            }
            LOG_DBG("[RPC Ring] Step 4: Received ack=%d from worker %zu\n", ack, i);
            if (ack != 1) {
                GGML_LOG_ERROR("[RPC Ring] Worker %zu reported failure (ack=%d)\n", i, ack);
                return GGML_STATUS_FAILED;
            }
        }

        LOG_DBG("[RPC Ring] Ring compute completed seq=%u\n", sequence_id);
        g_ring_state.compute_in_progress = false;
        return GGML_STATUS_SUCCESS;
    }
#endif // ACI_RPC_RING

    // Hub mode: use existing logic
    bool reuse = rpc_ctx->gc.is_cached(cgraph);
    if (reuse) {
        rpc_msg_graph_recompute_req request;
        request.device = rpc_ctx->device;
        auto sock = get_socket(rpc_ctx->endpoint);
        bool status = send_rpc_cmd(sock, RPC_CMD_GRAPH_RECOMPUTE, &request, sizeof(request));
        RPC_STATUS_ASSERT(status);
    } else {
        rpc_ctx->gc.add(cgraph);
        std::vector<uint8_t> input;
        serialize_graph(rpc_ctx->device, cgraph, input);
        auto sock = get_socket(rpc_ctx->endpoint);
        bool status = send_rpc_cmd(sock, RPC_CMD_GRAPH_COMPUTE, input.data(), input.size());
        RPC_STATUS_ASSERT(status);
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        GGML_LOG_ERROR("Failed to connect to %s\n", endpoint);
        return nullptr;
    }
    size_t alignment = get_alignment(sock, device);
    size_t max_size = get_max_size(sock, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint  = */ endpoint,
        /* .device    = */ device,
        /* .name      = */ buft_name,
        /* .alignment = */ alignment,
        /* .max_size  = */ max_size
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .endpoint = */ endpoint,
        /* .device   = */ device,
        /* .name     = */ dev_name,
        /* .gc       = */ {},
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

static void get_device_memory(const std::shared_ptr<socket_t> & sock, uint32_t device, size_t * free, size_t * total) {
    rpc_msg_get_device_memory_req request;
    request.device = device;
    rpc_msg_get_device_memory_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_DEVICE_MEMORY, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    *free = response.free_mem;
    *total = response.total_mem;
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        *free = 0;
        *total = 0;
        return;
    }
    get_device_memory(sock, device, free, total);
}

#ifdef ACI_RPC_RING // ring topology client-side implementation

// Helper to split comma-separated endpoints
static std::vector<std::string> split_endpoints(const std::string & str) {
    std::vector<std::string> result;
    std::string current;
    for (char c : str) {
        if (c == ',') {
            if (!current.empty()) {
                result.push_back(current);
                current.clear();
            }
        } else if (c != ' ') {  // skip whitespace
            current += c;
        }
    }
    if (!current.empty()) {
        result.push_back(current);
    }
    return result;
}

bool ggml_backend_rpc_init_ring(const char * endpoints, uint32_t n_layers) {
    if (endpoints == nullptr || n_layers == 0) {
        GGML_LOG_ERROR("[RPC Ring] Invalid parameters: endpoints=%s, n_layers=%u\n",
                      endpoints ? endpoints : "(null)", n_layers);
        return false;
    }

    auto endpoint_list = split_endpoints(endpoints);
    if (endpoint_list.empty()) {
        GGML_LOG_ERROR("[RPC Ring] No endpoints specified\n");
        return false;
    }

    if (endpoint_list.size() > GGML_RPC_MAX_RING_NODES - 1) {
        GGML_LOG_ERROR("[RPC Ring] Too many endpoints: %zu (max %d)\n", endpoint_list.size(), GGML_RPC_MAX_RING_NODES - 1);
        return false;
    }

    // n_world includes the server/master (rank 0) plus all workers
    uint32_t n_world = (uint32_t)endpoint_list.size() + 1;

    // Compute layer windows for all ranks
    // Note: Master (rank 0) doesn't process layers, only workers do
    // So we distribute layers among workers only (ranks 1..n_world-1)
    uint32_t layer_starts[GGML_RPC_MAX_RING_NODES];
    uint32_t layer_ends[GGML_RPC_MAX_RING_NODES];

    // Master (rank 0) has no layers
    layer_starts[0] = 0;
    layer_ends[0] = 0;

    // Distribute layers among workers
    uint32_t n_workers = n_world - 1;
    uint32_t layers_per_worker = n_layers / n_workers;
    uint32_t remainder = n_layers % n_workers;

    uint32_t current = 0;
    for (uint32_t rank = 1; rank < n_world; rank++) {
        layer_starts[rank] = current;
        uint32_t this_count = layers_per_worker + ((rank - 1) < remainder ? 1 : 0);
        current += this_count;
        layer_ends[rank] = current;
    }

    LOG_DBG("[RPC Ring] Initializing ring with %zu workers, %u layers, %u world size\n",
            endpoint_list.size(), n_layers, n_world);

    // === PHASE 1: Set up master's ring listen socket ===
    // Master listens on port base_port + 1000 + 0 = base_port + 1000
    // We use the first worker's base port as reference
    std::string first_host;
    int base_port;
    if (!parse_endpoint(endpoint_list[0], first_host, base_port)) {
        GGML_LOG_ERROR("[RPC Ring] Failed to parse first endpoint: %s\n", endpoint_list[0].c_str());
        return false;
    }
    g_ring_state.ring_listen_port = base_port + 1000;  // Master is rank 0, so port = base + 1000 + 0

    // Create master's ring listen socket
    auto listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        GGML_LOG_ERROR("[RPC Ring] Failed to create master ring listen socket\n");
        return false;
    }

    if (!set_reuse_addr(listen_fd)) {
        GGML_LOG_ERROR("[RPC Ring] Failed to set SO_REUSEADDR on master ring socket\n");
        close_socket(listen_fd);
        return false;
    }

    struct sockaddr_in listen_addr;
    listen_addr.sin_family = AF_INET;
    listen_addr.sin_addr.s_addr = INADDR_ANY;
    listen_addr.sin_port = htons(g_ring_state.ring_listen_port);

    if (bind(listen_fd, (struct sockaddr *)&listen_addr, sizeof(listen_addr)) < 0) {
        GGML_LOG_ERROR("[RPC Ring] Failed to bind master ring socket on port %d: %s\n",
                      g_ring_state.ring_listen_port, strerror(errno));
        close_socket(listen_fd);
        return false;
    }

    if (listen(listen_fd, 1) < 0) {
        GGML_LOG_ERROR("[RPC Ring] Failed to listen on master ring socket\n");
        close_socket(listen_fd);
        return false;
    }

    g_ring_state.ring_listen_fd = listen_fd;
    GGML_LOG_INFO("[RPC Ring] Master listening for ring connections on port %d\n",
                  g_ring_state.ring_listen_port);

    // === PHASE 2: Get master's IP address for workers to connect back ===
    // Connect to first worker and use getsockname to find our local IP
    auto first_sock = get_socket(endpoint_list[0]);
    if (first_sock == nullptr) {
        GGML_LOG_ERROR("[RPC Ring] Failed to connect to first endpoint: %s\n", endpoint_list[0].c_str());
        close_socket(listen_fd);
        return false;
    }

    struct sockaddr_in local_addr;
    socklen_t addr_len = sizeof(local_addr);
    if (getsockname(first_sock->fd, (struct sockaddr *)&local_addr, &addr_len) < 0) {
        GGML_LOG_ERROR("[RPC Ring] Failed to get local address\n");
        close_socket(listen_fd);
        return false;
    }

    char master_ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &local_addr.sin_addr, master_ip, sizeof(master_ip));
    char master_ring_endpoint[256];  // Match rpc_ring_config peer buffer size
    snprintf(master_ring_endpoint, sizeof(master_ring_endpoint), "%s:%d", master_ip, g_ring_state.ring_listen_port);

    GGML_LOG_INFO("[RPC Ring] Master ring endpoint: %s\n", master_ring_endpoint);

    // === PHASE 3: Send RING_INIT to each worker ===
    GGML_LOG_INFO("[RPC Ring] PHASE 3: Sending RING_INIT to %zu workers\n", endpoint_list.size());
    for (size_t i = 0; i < endpoint_list.size(); i++) {
        uint32_t rank = (uint32_t)(i + 1);  // Worker rank starts at 1 (master is rank 0)
        GGML_LOG_INFO("[RPC Ring] PHASE 3: worker %zu, rank=%u, endpoint=%s\n", i, rank, endpoint_list[i].c_str());

        auto sock = get_socket(endpoint_list[i]);
        GGML_LOG_INFO("[RPC Ring] PHASE 3: got socket for worker %zu: %p\n", i, (void*)sock.get());
        if (sock == nullptr) {
            GGML_LOG_ERROR("[RPC Ring] Failed to connect to endpoint: %s\n", endpoint_list[i].c_str());
            close_socket(listen_fd);
            return false;
        }

        // Build ring configuration for this worker
        rpc_ring_config config;
        memset(&config, 0, sizeof(config));
        config.n_world = n_world;
        config.rank = rank;
        config.n_layers = n_layers;
        config.layer_start = layer_starts[rank];
        config.layer_end = layer_ends[rank];
        config.base_port = base_port;  // Consistent base port for all ring port calculations

        // Copy all layer windows
        for (uint32_t r = 0; r < n_world; r++) {
            config.n_layer_window[r] = layer_ends[r] - layer_starts[r];
        }

        // Set first/last flags
        config.is_first = (i == 0) ? 1 : 0;
        config.is_last = (i == endpoint_list.size() - 1) ? 1 : 0;

        // Set next peer:
        // - For workers 1..N-1: next worker's RPC endpoint (we'll calculate ring port)
        // - For last worker (N): master's ring endpoint directly
        if (config.is_last) {
            snprintf(config.next_peer, sizeof(config.next_peer), "%s", master_ring_endpoint);
        } else {
            snprintf(config.next_peer, sizeof(config.next_peer), "%s", endpoint_list[i + 1].c_str());
        }

        // Set previous peer (for info/debugging)
        if (config.is_first) {
            snprintf(config.prev_peer, sizeof(config.prev_peer), "%s", master_ring_endpoint);
        } else {
            snprintf(config.prev_peer, sizeof(config.prev_peer), "%s", endpoint_list[i - 1].c_str());
        }

        LOG_DBG("[RPC Ring] Sending init to %s: rank=%u, layers=[%u,%u), next=%s, prev=%s, is_first=%d, is_last=%d\n",
                endpoint_list[i].c_str(), rank, config.layer_start, config.layer_end,
                config.next_peer, config.prev_peer, config.is_first, config.is_last);

        // Send ring init command and wait for acknowledgment
        uint8_t ack = 0;
        bool status = send_ring_cmd(sock, RPC_CMD_RING_INIT, &config, sizeof(config), &ack, sizeof(ack));
        if (!status || ack != 1) {
            GGML_LOG_ERROR("[RPC Ring] Failed to initialize ring on endpoint: %s (status=%d, ack=%d)\n",
                          endpoint_list[i].c_str(), status, ack);
            close_socket(listen_fd);
            return false;
        }

        LOG_DBG("[RPC Ring] Successfully initialized worker %zu at %s\n", i, endpoint_list[i].c_str());
    }

    // === PHASE 4: Establish ring connections sequentially ===
    // Order: Master connects to W1, then triggers each worker to accept-from-prev and connect-to-next
    // This sequential approach avoids deadlocks.
    //
    // Flow:
    // 1. Master connects to W1's ring port
    // 2. For each worker Wi (i=1..N):
    //    - Master sends RING_SYNC to Wi via RPC
    //    - Wi accepts from prev (already connected), connects to next, responds
    // 3. Master accepts from WN (already connected)

    int w1_ring_port = base_port + 1000 + 1;
    GGML_LOG_INFO("[RPC Ring] Master connecting to W1 ring port %s:%d\n", first_host.c_str(), w1_ring_port);

    const int max_retries = get_ring_connect_retries();
    const int retry_delay_ms = get_ring_connect_delay_ms();

    for (int retry = 0; retry < max_retries; retry++) {
        g_ring_state.ring_send_sock = socket_connect(first_host.c_str(), w1_ring_port);
        if (g_ring_state.ring_send_sock != nullptr) {
            GGML_LOG_INFO("[RPC Ring] Master connected to W1 after %d retries\n", retry);
            break;
        }
        if (retry < max_retries - 1) {
            LOG_DBG("[RPC Ring] Master retry %d/%d connecting to W1...\n", retry + 1, max_retries);
            ggml_rpc_usleep(retry_delay_ms * 1000);
        }
    }

    if (g_ring_state.ring_send_sock == nullptr) {
        GGML_LOG_ERROR("[RPC Ring] Master failed to connect to W1 after %d retries\n", max_retries);
        close_socket(listen_fd);
        return false;
    }

    // Trigger each worker to establish its ring connections (accept from prev, connect to next)
    GGML_LOG_INFO("[RPC Ring] Triggering worker ring connections...\n");
    for (size_t i = 0; i < endpoint_list.size(); i++) {
        auto sock = get_socket(endpoint_list[i]);
        if (sock == nullptr) {
            GGML_LOG_ERROR("[RPC Ring] Failed to connect to endpoint for RING_SYNC: %s\n", endpoint_list[i].c_str());
            close_socket(listen_fd);
            return false;
        }

        // Send RING_SYNC with sync_id = 1 to trigger connection establishment
        rpc_msg_ring_sync_req req = { 1, 0 };  // sync_id = 1 means "establish connections"
        rpc_msg_ring_sync_rsp rsp = { 0, 0 };
        bool status = send_ring_cmd(sock, RPC_CMD_RING_SYNC, &req, sizeof(req), &rsp, sizeof(rsp));
        if (!status || rsp.ready != 1) {
            GGML_LOG_ERROR("[RPC Ring] Failed to establish ring connections on worker %zu (status=%d, ready=%d)\n",
                          i, status, rsp.ready);
            close_socket(listen_fd);
            return false;
        }
        LOG_DBG("[RPC Ring] Worker %zu ring connections established\n", i);
    }

    // Master accepts connection from last worker (should already be connected from WN's connect-to-next)
    GGML_LOG_INFO("[RPC Ring] Master waiting for last worker to connect...\n");
    g_ring_state.ring_recv_sock = socket_accept(g_ring_state.ring_listen_fd, 60);
    if (g_ring_state.ring_recv_sock == nullptr) {
        GGML_LOG_ERROR("[RPC Ring] Master failed to accept connection from last worker (timeout or error)\n");
        close_socket(listen_fd);
        return false;
    }
    // Set receive timeout on ring socket to prevent blocking forever if worker dies
    if (!set_recv_timeout(g_ring_state.ring_recv_sock->fd, 60)) {
        GGML_LOG_WARN("[RPC Ring] Failed to set recv timeout on master ring socket\n");
    }

    GGML_LOG_INFO("[RPC Ring] Master ring connections established (send_fd=%d, recv_fd=%d)\n",
                  g_ring_state.ring_send_sock->fd, g_ring_state.ring_recv_sock->fd);
    print_socket_info(g_ring_state.ring_send_sock->fd, "Master ring_send (to W1)");
    print_socket_info(g_ring_state.ring_recv_sock->fd, "Master ring_recv (from WN)");
    g_ring_state.ring_connections_ready = true;

    // Store ring state globally
    g_ring_state.enabled = true;
    g_ring_state.endpoints = endpoint_list;
    g_ring_state.n_layers = n_layers;
    g_ring_state.n_world = n_world;
    g_ring_state.sequence_counter = 0;

    GGML_LOG_INFO("[RPC Ring] Ring topology initialized: %zu workers, %u layers, master in ring\n",
                  endpoint_list.size(), n_layers);

    return true;
}

bool ggml_backend_rpc_is_ring_mode(void) {
    return g_ring_state.enabled;
}
#endif // ACI_RPC_RING

// RPC server-side implementation

// Helper function to consume remaining data from socket to maintain protocol sync
static void consume_remaining_data(sockfd_t sockfd, size_t size) {
    const size_t buf_size = 1024 * 1024; // 1MB buffer
    std::vector<char> dummy(buf_size);
    size_t remaining = size;
    
    while (remaining > 0) {
        size_t chunk = std::min(remaining, buf_size);
        if (!recv_data(sockfd, dummy.data(), chunk)) {
            break;
        }
        remaining -= chunk;
    }
}

// Helper function to validate tensor bounds before writing
static bool validate_tensor_bounds(const ggml_tensor* tensor, 
                                  uint64_t data_ptr, 
                                  uint64_t offset, 
                                  size_t size) {
    const size_t buffer_base = (size_t)ggml_backend_buffer_get_base(tensor->buffer);
    const size_t buffer_size = ggml_backend_buffer_get_size(tensor->buffer);
    const size_t buffer_end = buffer_base + buffer_size;
    
    // Check if tensor data pointer is within buffer bounds
    if (data_ptr < buffer_base || data_ptr >= buffer_end) {
        return false;
    }
    
    // Check if write would exceed buffer bounds
    if (data_ptr + offset + size > buffer_end) {
        return false;
    }
    
    return true;
}


class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir)
        : backends(std::move(all_backends)), cache_dir(cache_dir) {
        stored_graphs.resize(backends.size());
    }
    ~rpc_server();

    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool set_tensor(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
#ifdef ACI_RPC_RING // ring graph compute declaration
    bool graph_compute_ring(const std::vector<uint8_t> & input, uint32_t sequence_id);
#endif // ACI_RPC_RING
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);

#ifdef ACI_RPC_RING // ring topology method declarations
    // Ring topology methods
    bool enable_ring_mode(const rpc_ring_config & config);
    bool init_ring_listen_socket();  // Set up listening socket early (during RING_INIT)
    bool init_ring_connections();
    bool ensure_ring_connections();  // Lazy init: returns true if connections are ready
    bool ring_forward(const void * data, size_t size);
    bool ring_receive(void * data, size_t size);

    // Ring tensor transfer methods
    bool ring_forward_tensor(const void * data, size_t size, const int64_t * ne, uint32_t layer_idx, uint32_t seq_id, uint8_t type, uint8_t flags);
    bool ring_receive_tensor(void * data, size_t max_size, int64_t * ne, uint32_t * layer_idx, uint32_t * seq_id, uint8_t * type, uint8_t * flags);
    bool ring_receive_tensor_with_size(void * data, size_t max_size, int64_t * ne, uint32_t * layer_idx, uint32_t * seq_id, uint8_t * type, uint8_t * flags, size_t * actual_size);
    bool ring_sync(uint32_t sync_id);

    // Layer ownership methods
    bool this_layer_is_mine(uint32_t layer_id) const;
    int32_t map_layer_to_local_id(uint32_t layer_id) const;
    uint32_t get_layer_start() const;
    uint32_t get_layer_end() const;
#endif // ACI_RPC_RING

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };

private:
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    bool save_tensor_to_cache(ggml_tensor* tensor, uint64_t offset, size_t size, uint64_t hash);
    ggml_tensor * create_node(uint64_t id,
                              struct ggml_context * ctx,
                              const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                              std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map);


    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    // store the last computed graph for each backend
    std::vector<stored_graph> stored_graphs;

#ifdef ACI_RPC_RING // ring member variables
    bool ring_mode_enabled = false;
    bool ring_listen_initialized = false;       // Whether the ring listen socket is set up
    bool ring_connections_initialized = false;  // Whether inter-worker ring connections are established
    rpc_ring_config ring_config;
    std::shared_ptr<socket_t> ring_send_socket;   // To next peer
    std::shared_ptr<socket_t> ring_recv_socket;   // From previous peer
    sockfd_t ring_recv_listen_fd = -1;            // Listening socket for prev peer
#endif // ACI_RPC_RING
};

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
        }
    }

    LOG_DBG("[%s] device: %d, buffer: %p, data: %p\n", __func__, dev_id, (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> remote_ptr: %" PRIx64 ", remote_size: %" PRIu64 "\n",
            __func__, dev_id, request.size, response.remote_ptr, response.remote_size);
        buffers.insert(buffer);
    } else {
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> failed\n", __func__, dev_id, request.size);
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG("[%s] device: %d, alignment: %lu\n", __func__, dev_id, alignment);
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG("[%s] device: %d, max_size: %lu\n", __func__, dev_id, max_size);
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    // Validate tensor type before using it
    if (tensor->type >= GGML_TYPE_COUNT) {
        GGML_LOG_ERROR("[%s] invalid tensor type received: %u\n", __func__, tensor->type);
        return nullptr;
    }

    // Fix: Prevent division by zero if blck_size is 0 (e.g., deprecated types)
    if (ggml_blck_size((enum ggml_type)tensor->type) == 0) {
        GGML_LOG_ERROR("[%s] invalid tensor type received (blck_size is 0): %u\n", __func__, tensor->type);
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, (ggml_type) tensor->type,
        tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);

    // ggml_new_tensor_4d might fail if dimensions are invalid, although less likely to crash than invalid type
    if (result == nullptr) {
        GGML_LOG_ERROR("[%s] ggml_new_tensor_4d failed for type %u\n", __func__, tensor->type);
        return nullptr;
    }

    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = reinterpret_cast<ggml_backend_buffer_t>(tensor->buffer);
    if (result->buffer && buffers.find(result->buffer) == buffers.end()) {
        result->buffer = nullptr;
    }

    if (result->buffer) {
        // require that the tensor data does not go beyond the buffer end
        uint64_t tensor_size = (uint64_t) ggml_nbytes(result);
        uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(result->buffer);
        uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(result->buffer);

        // Check for overflow and bounds violations from untrusted input
        if (tensor->data + tensor_size < tensor->data) {
            GGML_LOG_ERROR("[%s] tensor data overflow detected (data=0x%" PRIx64 ", size=%" PRIu64 ")\n",
                          __func__, tensor->data, tensor_size);
            return nullptr;
        }
        if (tensor->data < buffer_start || tensor->data + tensor_size > buffer_start + buffer_size) {
            GGML_LOG_ERROR("[%s] tensor outside buffer bounds (data=0x%" PRIx64 ", size=%" PRIu64 ", buffer=[0x%" PRIx64 ", 0x%" PRIx64 "))\n",
                          __func__, tensor->data, tensor_size, buffer_start, buffer_start + buffer_size);
            return nullptr;
        }
    }

    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}


bool rpc_server::set_tensor(const std::vector<uint8_t> & input) {
    // serialization format: | rpc_tensor | offset (8 bytes) | data (size bytes) |
    if (input.size() < sizeof(rpc_tensor) + sizeof(uint64_t)) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)input.data();
    uint64_t offset;
    memcpy(&offset, input.data() + sizeof(rpc_tensor), sizeof(offset));
    const size_t size = input.size() - sizeof(rpc_tensor) - sizeof(offset);

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu\n", __func__, (void*)tensor->buffer, tensor->data, offset, size);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (in_tensor->data + offset < p0 || in_tensor->data + offset >= p1 || size > (p1 - in_tensor->data - offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu) out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, in_tensor->data, offset, size, p0, p1);
            return false;
        }
    }

    const void * data = input.data() + sizeof(rpc_tensor) + sizeof(offset);
    const size_t hash_threshold = get_hash_threshold();
    if (cache_dir && size > hash_threshold) {
        uint64_t hash = fnv_hash((const uint8_t*)data, size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data, size);
        GGML_LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.c_str());
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    if (!ifs) {
        GGML_LOG_WARN("[%s] failed to open cache file: %s\n", __func__, cache_file.c_str());
        return false;
    }
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char *)data.data(), size);
    if (!ifs) {
        GGML_LOG_WARN("[%s] failed to read cache file: %s\n", __func__, cache_file.c_str());
        return false;
    }

    // Verify FNV-1a hash to detect corruption
    const uint64_t fnv_prime = 0x100000001b3ULL;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (auto b : data) {
        h ^= b;
        h *= fnv_prime;
    }
    if (h != hash) {
        GGML_LOG_WARN("[%s] cache hash mismatch for '%s' (expected %016" PRIx64 ", got %016" PRIx64 ") - file may be corrupted\n",
                      __func__, cache_file.c_str(), hash, h);
        return false;
    }

    return true;
}

bool rpc_server::save_tensor_to_cache(ggml_tensor* tensor, uint64_t offset, size_t size, uint64_t hash) {
    if (!cache_dir) {
        return false;
    }

    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;

    // Check if already cached (avoid redundant write)
    if (fs::exists(cache_file)) {
        LOG_DBG("[%s] tensor already cached: %s\n", __func__, cache_file.c_str());
        return true;
    }

    // Read tensor data from backend
    std::vector<uint8_t> temp_buffer(size);
    ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);

    // Write to temp file first for atomic publish
    fs::path tmp_file = cache_file;
    tmp_file += ".tmp";

    std::ofstream ofs(tmp_file, std::ios::binary);
    if (!ofs) {
        GGML_LOG_ERROR("[%s] failed to create temp cache file: %s\n", __func__, tmp_file.c_str());
        return false;
    }

    ofs.write((const char*)temp_buffer.data(), size);
    if (!ofs) {
        GGML_LOG_ERROR("[%s] failed to write temp cache file: %s\n", __func__, tmp_file.c_str());
        return false;
    }

    ofs.close();

    // Atomic rename to publish the cache file
    std::error_code ec;
    fs::rename(tmp_file, cache_file, ec);
    if (ec) {
        GGML_LOG_ERROR("[%s] failed to rename cache tmp: %s\n", __func__, ec.message().c_str());
        // Clean up temp file on failure
        fs::remove(tmp_file, ec);
        return false;
    }

    GGML_LOG_INFO("[%s] cached tensor to '%s' (size: %.2f MB, hash: 0x%016" PRIx64 ")\n",
                  __func__, cache_file.c_str(), size / (1024.0 * 1024.0), hash);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu, hash: %" PRIx64 "\n",
            __func__, (void*)tensor->buffer, tensor->data, request.offset, size, request.hash);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0
         || request.tensor.data + request.offset >= p1
         || size > (p1 - request.tensor.data - request.offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu, hash=0x%" PRIx64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, request.tensor.data, request.offset, size, request.hash, p0, p1);
            return false;
        }
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p\n", __func__, (void*)tensor->buffer, tensor->data);
    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            GGML_LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }

    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        GGML_LOG_ERROR("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 "\n", __func__, (void*)tensor->buffer, tensor->data, request.offset, request.size);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0 ||
            request.tensor.data + request.offset >= p1 ||
            request.size > (p1 - request.tensor.data - request.offset)) {
                GGML_LOG_ERROR("[%s] requested tensor region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%" PRIu64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                               __func__, request.tensor.data, request.offset, request.size, p0, p1);
                return false;
        }
    }

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || dst == nullptr || src->buffer == nullptr || dst->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensors\n", __func__);
        return false;
    }

    uint64_t src_size   = (uint64_t) ggml_nbytes(src);
    uint64_t dst_data   = (uint64_t) dst->data;
    uint64_t dst_base   = (uint64_t) ggml_backend_buffer_get_base(dst->buffer);
    uint64_t dst_buf_sz = (uint64_t) ggml_backend_buffer_get_size(dst->buffer);

    if (dst_data + src_size > dst_base + dst_buf_sz) {
        GGML_LOG_ERROR("[%s] out-of-bounds write in rpc_server::copy_tensor:\n"
                         "    write range : [0x%" PRIx64 ", 0x%" PRIx64 "]\n"
                         "    buffer base: [0x%" PRIx64 ", 0x%" PRIx64 "]\n",
                         __func__,
                         dst_data,
                         dst_data + src_size,
                         dst_base,
                         dst_base + dst_buf_sz);
        return false;
    }

    LOG_DBG("[%s] src->buffer: %p, dst->buffer: %p\n",
            __func__, (void*) src->buffer, (void*) dst->buffer);

    response.result = ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

ggml_tensor * rpc_server::create_node(uint64_t id,
                                      struct ggml_context * ctx,
                                      const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                                      std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map) {
    if (tensor_map.find(id) != tensor_map.end()) {
        return tensor_map[id];
    }
    // Safely find the tensor pointer
    auto it_ptr = tensor_ptrs.find(id);
    if (it_ptr == tensor_ptrs.end()) {
        return nullptr;
    }
    const rpc_tensor * tensor = it_ptr->second;

    struct ggml_tensor * result = deserialize_tensor(ctx, tensor);
    if (result == nullptr) {
        return nullptr;
    }
    if (result->buffer == nullptr && result->data != nullptr) {
        GGML_LOG_ERROR("[%s] invalid data ptr", __func__);
        return nullptr;
    }
    tensor_map[id] = result;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        // Check if the source ID is 0 before calling create_node recursively
        if (tensor->src[i] == 0) {
            result->src[i] = nullptr;
        } else {
            result->src[i] = create_node(tensor->src[i], ctx, tensor_ptrs, tensor_map);
            // If the recursive call failed for a non-zero ID, propagate the error
            if (result->src[i] == nullptr) {
                GGML_LOG_ERROR("[%s] failed to create source node %d (src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                               __func__, i, tensor->src[i], id);
                // Must return nullptr to signal failure up the call stack
                return nullptr;
            }
        }
    }

    // Handle view_src similarly
    if (tensor->view_src == 0) {
        result->view_src = nullptr;
    } else {
        result->view_src = create_node(tensor->view_src, ctx, tensor_ptrs, tensor_map);
        // If the recursive call failed for a non-zero ID, propagate the error
        if (result->view_src == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create view_src node (view_src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                           __func__, tensor->view_src, id);
            // Must return nullptr to signal failure up the call stack
            return nullptr;
        }
    }
    result->view_offs = tensor->view_offs;
    return result;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    if (input.size() < 2*sizeof(uint32_t)) {
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t)) {
        return false;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t) + n_tensors*sizeof(rpc_tensor)) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    LOG_DBG("[%s] device: %u, n_nodes: %u, n_tensors: %u\n", __func__, device, n_nodes, n_tensors);

    // Overflow check for buffer size calculation
    const size_t max_tensors = SIZE_MAX / ggml_tensor_overhead() - 1;
    if ((size_t)n_nodes + (size_t)n_tensors > max_tensors) {
        GGML_LOG_ERROR("[%s] buffer size overflow: n_nodes=%u, n_tensors=%u\n", __func__, n_nodes, n_tensors);
        return false;
    }
    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    if (stored_graphs[device].buffer.size() < buf_size) {
        stored_graphs[device].buffer.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ stored_graphs[device].buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        tensor_ptrs.emplace(tensors[i].id, &tensors[i]);
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        int64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);

        // Check if create_node failed for a *non-zero* ID.
        // If id was 0, create_node returning nullptr is expected.
        // If id was non-zero and create_node returned nullptr, it indicates a deserialization error.
        if (graph->nodes[i] == nullptr && id != 0) {
            GGML_LOG_ERROR("[%s] failed to create graph node %d (id=%" PRId64 ")\n", __func__, i, id);
            return false;
        }
    }
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    stored_graphs[device].graph = graph;
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    if (stored_graphs[device].graph == nullptr) {
        return false;
    }
    ggml_cgraph * graph = stored_graphs[device].graph;
    LOG_DBG("[%s] device: %u\n", __func__, device);
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    return true;
}

#ifdef ACI_RPC_RING // ring graph compute + ring server methods + static ring helpers
bool rpc_server::graph_compute_ring(const std::vector<uint8_t> & input, uint32_t sequence_id) {
    // Static counter for tracking ring compute sequences
    static uint32_t ring_sequence_counter = 0;

    LOG_DBG("[Ring] graph_compute_ring: seq_id=%u, rank=%u/%u, input_size=%zu\n",
           sequence_id, ring_config.rank, ring_config.n_world, input.size());

    // Deserialize graph (same format as graph_compute)
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    if (input.size() < 2*sizeof(uint32_t)) {
        GGML_LOG_ERROR("[Ring] Input too small for graph header\n");
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        GGML_LOG_ERROR("[Ring] Invalid device: %u\n", device);
        return false;
    }
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t)) {
        GGML_LOG_ERROR("[Ring] Input too small for nodes array\n");
        return false;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t) + n_tensors*sizeof(rpc_tensor)) {
        GGML_LOG_ERROR("[Ring] Input too small for tensors array\n");
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    LOG_DBG("[Ring] device: %u, n_nodes: %u, n_tensors: %u\n", device, n_nodes, n_tensors);

    // Overflow check for buffer size calculation
    const size_t max_tensors = SIZE_MAX / ggml_tensor_overhead() - 1;
    if ((size_t)n_nodes + (size_t)n_tensors > max_tensors) {
        GGML_LOG_ERROR("[Ring] buffer size overflow: n_nodes=%u, n_tensors=%u\n", n_nodes, n_tensors);
        return false;
    }

    // Create context and graph (use stored_graphs buffer so graph survives ctx_ptr scope)
    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    if (stored_graphs[device].buffer.size() < buf_size) {
        stored_graphs[device].buffer.resize(buf_size);
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ stored_graphs[device].buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;

    // Build tensor maps for deserialization
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        tensor_ptrs.emplace(tensors[i].id, &tensors[i]);
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        int64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);

        if (graph->nodes[i] == nullptr && id != 0) {
            GGML_LOG_ERROR("[Ring] Failed to create graph node %d (id=%" PRId64 ")\n", i, id);
            return false;
        }
    }

    // Clear invalid data/buffer pointers from deserialized tensors so they can be allocated
    // The deserialized tensors have buffer/data pointers from the client which are invalid here
    // For workers without pre-allocated buffers, we need to clear views too and allocate fresh
    int cleared_count = 0;
    int view_count = 0;
    int has_buffer_count = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->buffer != nullptr) {
            has_buffer_count++;
        } else {
            // Tensor doesn't have a valid buffer - clear everything so it can be allocated
            if (t->view_src != nullptr) {
                view_count++;
            }
            t->data = nullptr;
            t->view_src = nullptr;  // Clear view reference so tensor gets its own allocation
            t->view_offs = 0;
            cleared_count++;
        }
    }
    LOG_DBG("[Ring] Tensor stats: cleared=%d (was_views=%d), has_buffer=%d\n", cleared_count, view_count, has_buffer_count);

    // Allocate all tensors in the context to the backend
    // This is required before we can receive activation data or compute
    ggml_backend_buffer_t ring_buffer = ggml_backend_alloc_ctx_tensors(ctx, backends[device]);
    if (ring_buffer == nullptr && cleared_count > 0) {
        GGML_LOG_ERROR("[Ring] Failed to allocate context tensors (cleared=%d)\n", cleared_count);
        return false;
    }
    LOG_DBG("[Ring] Allocated context tensors for %u nodes (buffer=%p)\n", n_nodes, (void*)ring_buffer);

    // If rank > 0, receive activation input from previous peer
    if (ring_mode_enabled && ring_config.rank > 0) {
        LOG_DBG("[Ring] Rank %u waiting for activation from previous peer...\n", ring_config.rank);

        // Find the first input tensor (first source of first node, or first leaf tensor)
        ggml_tensor * input_tensor = nullptr;
        for (uint32_t i = 0; i < n_nodes && input_tensor == nullptr; i++) {
            if (graph->nodes[i] != nullptr) {
                // Look for a source tensor (leaf/input tensor) - now with allocated buffer
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    ggml_tensor * src_tensor = graph->nodes[i]->src[s];
                    if (src_tensor != nullptr && src_tensor->buffer != nullptr) {
                        input_tensor = src_tensor;
                        break;
                    }
                }
                // If no source found, check the node itself
                if (input_tensor == nullptr && graph->nodes[i]->buffer != nullptr) {
                    input_tensor = graph->nodes[i];
                }
            }
        }

        if (input_tensor == nullptr) {
            GGML_LOG_ERROR("[Ring] Could not find input tensor for activation receive\n");
            ggml_backend_buffer_free(ring_buffer);
            return false;
        }

        // Allocate buffer to receive activation data
        size_t tensor_size = ggml_nbytes(input_tensor);
        std::vector<uint8_t> recv_buffer(tensor_size);

        // Receive tensor metadata and data
        int64_t recv_ne[4];
        uint32_t recv_layer_idx, recv_seq_id;
        uint8_t recv_type, recv_flags;

        // Receive size from header so we know how much data to expect
        size_t recv_tensor_size = 0;
        if (!ring_receive_tensor_with_size(recv_buffer.data(), tensor_size, recv_ne, &recv_layer_idx, &recv_seq_id, &recv_type, &recv_flags, &recv_tensor_size)) {
            GGML_LOG_ERROR("[Ring] Failed to receive activation tensor\n");
            ggml_backend_buffer_free(ring_buffer);
            return false;
        }

        // Check if this is an empty activation (flags=0, size=0 means "no activation data")
        if (recv_flags == 0 && recv_tensor_size == 0) {
            LOG_DBG("[Ring] Received empty activation signal (no data from master), proceeding with local data\n");
        } else {
            LOG_DBG("[Ring] Received activation: size=%zu, layer=%u, seq=%u\n",
                   recv_tensor_size, recv_layer_idx, recv_seq_id);

            // Copy received data to input tensor
            if (recv_tensor_size > 0) {
                ggml_backend_tensor_set(input_tensor, recv_buffer.data(), 0, recv_tensor_size);
            }
        }
    }

    // Compute the graph
    LOG_DBG("[Ring] Computing graph on device %u...\n", device);
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    if (status != GGML_STATUS_SUCCESS) {
        GGML_LOG_ERROR("[Ring] Graph compute failed with status %d\n", status);
        ggml_backend_buffer_free(ring_buffer);
        return false;
    }
    LOG_DBG("[Ring] Graph compute completed\n");

    // Get output from the last graph node
    ggml_tensor * output_tensor = nullptr;
    for (int i = graph->n_nodes - 1; i >= 0; i--) {
        if (graph->nodes[i] != nullptr) {
            output_tensor = graph->nodes[i];
            break;
        }
    }

    if (output_tensor == nullptr) {
        GGML_LOG_ERROR("[Ring] No output tensor found in graph\n");
        ggml_backend_buffer_free(ring_buffer);
        return false;
    }

    // Forward output to next peer (ring topology means last node sends to rank 0)
    if (ring_mode_enabled) {
        // Check if output tensor has a valid buffer before trying to read from it
        if (output_tensor->buffer == nullptr) {
            GGML_LOG_ERROR("[Ring] Output tensor has no buffer, cannot forward\n");
            LOG_DBG("[Ring] Output tensor '%s' has no buffer (type=%d, ne=[%lld,%lld,%lld,%lld])\n",
                   output_tensor->name, output_tensor->type,
                   (long long)output_tensor->ne[0], (long long)output_tensor->ne[1],
                   (long long)output_tensor->ne[2], (long long)output_tensor->ne[3]);

            // Try to find a tensor with a valid buffer to forward
            output_tensor = nullptr;
            for (int i = graph->n_nodes - 1; i >= 0; i--) {
                if (graph->nodes[i] != nullptr && graph->nodes[i]->buffer != nullptr) {
                    output_tensor = graph->nodes[i];
                    LOG_DBG("[Ring] Found alternative output tensor at node %d\n", i);
                    break;
                }
            }
            if (output_tensor == nullptr) {
                GGML_LOG_ERROR("[Ring] No tensor with buffer found in graph, sending empty output\n");
                // Send empty output to avoid deadlock
                uint8_t flags = ring_config.is_last ? 2 : 0;
                int64_t ne[4] = {0, 0, 0, 0};
                if (!ring_forward_tensor(nullptr, 0, ne, 0, sequence_id, 0, flags)) {
                    GGML_LOG_ERROR("[Ring] Failed to forward empty output\n");
                    ggml_backend_buffer_free(ring_buffer);
                    return false;
                }
                ggml_backend_buffer_free(ring_buffer);
                return true;
            }
        }

        size_t output_size = ggml_nbytes(output_tensor);
        std::vector<uint8_t> output_buffer(output_size);

        // Copy output tensor data
        ggml_backend_tensor_get(output_tensor, output_buffer.data(), 0, output_size);

        // Prepare dimensions
        int64_t ne[4] = {
            output_tensor->ne[0],
            output_tensor->ne[1],
            output_tensor->ne[2],
            output_tensor->ne[3]
        };

        // Determine flags: 0 = normal, 1 = first node, 2 = last node
        uint8_t flags = 0;
        if (ring_config.is_last) {
            flags = 2;  // Last node - output goes back to rank 0
        }

        LOG_DBG("[Ring] Forwarding output: size=%zu, type=%d, flags=%u\n",
               output_size, output_tensor->type, flags);

        if (!ring_forward_tensor(output_buffer.data(), output_size, ne,
                                  ring_config.layer_end - 1, sequence_id,
                                  (uint8_t)output_tensor->type, flags)) {
            GGML_LOG_ERROR("[Ring] Failed to forward output tensor\n");
            ggml_backend_buffer_free(ring_buffer);
            return false;
        }

        LOG_DBG("[Ring] Output forwarded to next peer\n");
    }

    // Store graph for potential recompute
    stored_graphs[device].graph = graph;

    ring_sequence_counter++;
    LOG_DBG("[Ring] graph_compute_ring completed: seq=%u, ring_counter=%u\n",
           sequence_id, ring_sequence_counter);

    ggml_backend_buffer_free(ring_buffer);
    return true;
}
#endif // ACI_RPC_RING

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG("[%s] device: %u, free_mem: %" PRIu64 ", total_mem: %" PRIu64 "\n", __func__, dev_id, response.free_mem, response.total_mem);
    return true;
}

rpc_server::~rpc_server() {
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
#ifdef ACI_RPC_RING // ring listen socket cleanup
    if (ring_recv_listen_fd >= 0) {
#ifdef _WIN32
        closesocket(ring_recv_listen_fd);
#else
        close_socket(ring_recv_listen_fd);
#endif
    }
#endif // ACI_RPC_RING
}

#ifdef ACI_RPC_RING // ring topology server methods + static ring helpers

bool rpc_server::enable_ring_mode(const rpc_ring_config & config) {
    this->ring_config = config;
    this->ring_mode_enabled = true;

    // Set up the listening socket immediately during RING_INIT
    // This ensures all workers are listening before any try to connect during RING_COMPUTE
    if (!init_ring_listen_socket()) {
        GGML_LOG_ERROR("[Ring] Failed to initialize ring listen socket during enable_ring_mode\n");
        return false;
    }
    return true;
}

bool rpc_server::init_ring_listen_socket() {
    if (ring_listen_initialized) {
        return true;  // Already set up
    }

    // Calculate ring listen port using the consistent base_port
    // ring_listen_port = base_port + 1000 + rank
    // This ensures each node listens on a unique port for ring traffic
    int ring_listen_port = ring_config.base_port + 1000 + ring_config.rank;

    // Create listening socket for incoming ring connection (from previous peer)
    auto listen_fd = socket(AF_INET, SOCK_STREAM, 0);
#ifdef _WIN32
    if (listen_fd == INVALID_SOCKET) {
#else
    if (listen_fd < 0) {
#endif
        GGML_LOG_ERROR("[Ring] Failed to create ring listen socket\n");
        return false;
    }

    if (!set_reuse_addr(listen_fd)) {
        GGML_LOG_ERROR("[Ring] Failed to set SO_REUSEADDR on ring listen socket\n");
#ifdef _WIN32
        closesocket(listen_fd);
#else
        close_socket(listen_fd);
#endif
        return false;
    }

    struct sockaddr_in listen_addr;
    listen_addr.sin_family = AF_INET;
    listen_addr.sin_addr.s_addr = INADDR_ANY;
    listen_addr.sin_port = htons(ring_listen_port);

    if (bind(listen_fd, (struct sockaddr *)&listen_addr, sizeof(listen_addr)) < 0) {
        GGML_LOG_ERROR("[Ring] Failed to bind ring listen socket on port %d\n", ring_listen_port);
#ifdef _WIN32
        closesocket(listen_fd);
#else
        close_socket(listen_fd);
#endif
        return false;
    }

    if (listen(listen_fd, 1) < 0) {
        GGML_LOG_ERROR("[Ring] Failed to listen on ring socket\n");
#ifdef _WIN32
        closesocket(listen_fd);
#else
        close_socket(listen_fd);
#endif
        return false;
    }

    ring_recv_listen_fd = listen_fd;
    ring_listen_initialized = true;
    LOG_DBG("[Ring] Listening for ring connections on port %d (rank %u)\n", ring_listen_port, ring_config.rank);

    return true;
}

bool rpc_server::init_ring_connections() {
    if (!ring_mode_enabled) {
        GGML_LOG_ERROR("[Ring] Ring mode not enabled\n");
        return false;
    }

    if (ring_connections_initialized) {
        return true;  // Already done
    }

    LOG_DBG("[Ring] Initializing ring connections for rank %u/%u (is_first=%d, is_last=%d)\n",
           ring_config.rank, ring_config.n_world, ring_config.is_first, ring_config.is_last);

    // Ensure the listen socket is set up
    if (!init_ring_listen_socket()) {
        GGML_LOG_ERROR("[Ring] Failed to initialize ring listen socket\n");
        return false;
    }

    // With sequential triggering from master, the previous peer has already connected.
    // So we do: 1) Accept from prev, 2) Connect to next
    // This order prevents deadlocks.

    // Step 1: Accept connection from previous peer (they've already connected)
    LOG_DBG("[Ring] Accepting connection from previous peer...\n");
    ring_recv_socket = socket_accept(ring_recv_listen_fd, 60);
    if (ring_recv_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Failed to accept connection from previous peer (timeout or error)\n");
        return false;
    }
    // Set receive timeout to prevent blocking forever if previous peer dies
    if (!set_recv_timeout(ring_recv_socket->fd, 60)) {
        GGML_LOG_WARN("[Ring] Failed to set recv timeout on worker ring socket\n");
    }
    LOG_DBG("[Ring] Accepted connection from previous peer\n");

    // Step 2: Connect to next peer
    // Parse next_peer endpoint
    std::string next_host;
    int next_port;
    if (!parse_endpoint(ring_config.next_peer, next_host, next_port)) {
        GGML_LOG_ERROR("[Ring] Failed to parse next_peer endpoint: %s\n", ring_config.next_peer);
        return false;
    }

    // Calculate next peer's ring listen port
    int next_ring_port;
    if (ring_config.is_last) {
        // Last worker: next_peer is master's ring endpoint directly (already has correct port)
        next_ring_port = next_port;
    } else {
        // Normal worker: next_peer is an RPC endpoint, calculate ring port
        uint32_t next_rank = ring_config.rank + 1;
        next_ring_port = ring_config.base_port + 1000 + next_rank;
    }

    LOG_DBG("[Ring] Connecting to next peer %s:%d\n", next_host.c_str(), next_ring_port);

    const int max_retries = get_ring_connect_retries();
    const int retry_delay_ms = get_ring_connect_delay_ms();

    for (int retry = 0; retry < max_retries; retry++) {
        ring_send_socket = socket_connect(next_host.c_str(), next_ring_port);
        if (ring_send_socket != nullptr) {
            LOG_DBG("[Ring] Connected to next peer after %d retries (send_fd=%d)\n", retry, ring_send_socket->fd);
            break;
        }
        if (retry < max_retries - 1) {
            LOG_DBG("[Ring] Retry %d/%d connecting to next peer...\n", retry + 1, max_retries);
#ifdef _WIN32
            Sleep(retry_delay_ms);
#else
            ggml_rpc_usleep(retry_delay_ms * 1000);
#endif
        }
    }

    if (ring_send_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Failed to connect to next peer after %d retries\n", max_retries);
        return false;
    }

    LOG_DBG("[Ring] Ring connections established for rank %u\n", ring_config.rank);
    print_socket_info(ring_recv_socket->fd, "Worker ring_recv (from prev)");
    print_socket_info(ring_send_socket->fd, "Worker ring_send (to next)");
    ring_connections_initialized = true;
    return true;
}

bool rpc_server::ensure_ring_connections() {
    if (!ring_mode_enabled) {
        return false;  // Ring mode not enabled
    }
    if (ring_connections_initialized) {
        return true;  // Already initialized
    }
    // Lazy initialization
    LOG_DBG("[Ring] Lazy-initializing ring connections...\n");
    return init_ring_connections();
}

bool rpc_server::ring_forward(const void * data, size_t size) {
    if (!ring_mode_enabled || ring_send_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Cannot forward: ring not initialized\n");
        return false;
    }
    return send_data(ring_send_socket->fd, data, size);
}

bool rpc_server::ring_receive(void * data, size_t size) {
    if (!ring_mode_enabled || ring_recv_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Cannot receive: ring not initialized\n");
        return false;
    }
    return recv_data(ring_recv_socket->fd, data, size);
}

bool rpc_server::ring_forward_tensor(const void * data, size_t size, const int64_t * ne,
                                      uint32_t layer_idx, uint32_t seq_id, uint8_t type, uint8_t flags) {
    if (!ring_mode_enabled || ring_send_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Cannot forward tensor: ring not initialized\n");
        return false;
    }

    LOG_DBG("[Ring] ring_forward_tensor: using fd=%d to send %zu bytes\n",
           ring_send_socket->fd, size);
    print_socket_info(ring_send_socket->fd, "Worker ring_send before send");

    // Send command byte
    uint8_t cmd = RPC_CMD_RING_FORWARD;
    LOG_DBG("[Ring] Sending cmd byte %d...\n", cmd);
    if (!send_data(ring_send_socket->fd, &cmd, 1)) {
        GGML_LOG_ERROR("[Ring] Failed to send cmd byte\n");
        return false;
    }
    LOG_DBG("[Ring] Cmd byte sent successfully\n");

    // Send header
    rpc_msg_ring_forward_header header;
    header.tensor_size = size;
    memcpy(header.ne, ne, sizeof(header.ne));
    header.layer_idx = layer_idx;
    header.sequence_id = seq_id;
    header.tensor_type = type;
    header.flags = flags;

    if (!send_data(ring_send_socket->fd, &header, sizeof(header))) {
        return false;
    }

    // Send tensor data (skip if size is 0)
    if (size > 0) {
        if (!send_data(ring_send_socket->fd, data, size)) {
            return false;
        }
    }

    LOG_DBG("[Ring] Forwarded tensor: size=%zu, layer=%u, seq=%u, type=%u, flags=%u\n",
            size, layer_idx, seq_id, type, flags);
    return true;
}

bool rpc_server::ring_receive_tensor_with_size(void * data, size_t max_size, int64_t * ne,
                                      uint32_t * layer_idx, uint32_t * seq_id, uint8_t * type, uint8_t * flags, size_t * actual_size) {
    if (!ring_mode_enabled || ring_recv_socket == nullptr) {
        GGML_LOG_ERROR("[Ring] Cannot receive tensor: ring not initialized\n");
        return false;
    }

    // Receive command byte
    uint8_t cmd;
    if (!recv_data(ring_recv_socket->fd, &cmd, 1)) {
        return false;
    }

    if (cmd != RPC_CMD_RING_FORWARD) {
        GGML_LOG_ERROR("[Ring] Expected RING_FORWARD, got %d\n", cmd);
        return false;
    }

    // Receive header
    rpc_msg_ring_forward_header header;
    if (!recv_data(ring_recv_socket->fd, &header, sizeof(header))) {
        return false;
    }

    if (header.tensor_size > max_size) {
        GGML_LOG_ERROR("[Ring] Tensor too large: %zu > %zu\n", (size_t)header.tensor_size, max_size);
        return false;
    }

    // Copy metadata
    memcpy(ne, header.ne, sizeof(header.ne));
    *layer_idx = header.layer_idx;
    *seq_id = header.sequence_id;
    *type = header.tensor_type;
    *flags = header.flags;
    *actual_size = header.tensor_size;

    // Receive tensor data (may be 0 bytes for empty activation)
    if (header.tensor_size > 0 && !recv_data(ring_recv_socket->fd, data, header.tensor_size)) {
        return false;
    }

    LOG_DBG("[Ring] Received tensor: size=%zu, layer=%u, seq=%u, type=%u, flags=%u\n",
            (size_t)header.tensor_size, *layer_idx, *seq_id, *type, *flags);
    return true;
}

bool rpc_server::ring_receive_tensor(void * data, size_t max_size, int64_t * ne,
                                      uint32_t * layer_idx, uint32_t * seq_id, uint8_t * type, uint8_t * flags) {
    size_t actual_size;
    return ring_receive_tensor_with_size(data, max_size, ne, layer_idx, seq_id, type, flags, &actual_size);
}

bool rpc_server::ring_sync(uint32_t sync_id) {
    if (!ring_mode_enabled) {
        return false;
    }

    // Send sync to next peer
    if (ring_send_socket != nullptr) {
        uint8_t cmd = RPC_CMD_RING_SYNC;
        rpc_msg_ring_sync_req req = { sync_id, 0 };

        if (!send_data(ring_send_socket->fd, &cmd, 1)) {
            return false;
        }
        if (!send_data(ring_send_socket->fd, &req, sizeof(req))) {
            return false;
        }
    }

    // Wait for sync from previous peer (if not master)
    if (ring_recv_socket != nullptr && ring_config.rank != 0) {
        uint8_t cmd;
        rpc_msg_ring_sync_req req;

        if (!recv_data(ring_recv_socket->fd, &cmd, 1)) {
            return false;
        }
        if (cmd != RPC_CMD_RING_SYNC) {
            return false;
        }
        if (!recv_data(ring_recv_socket->fd, &req, sizeof(req))) {
            return false;
        }

        if (req.sync_id != sync_id) {
            GGML_LOG_ERROR("[Ring] Sync ID mismatch: expected %u, got %u\n", sync_id, req.sync_id);
            return false;
        }
    }

    LOG_DBG("[Ring] Sync complete: id=%u\n", sync_id);
    return true;
}

bool rpc_server::this_layer_is_mine(uint32_t layer_id) const {
    if (!ring_mode_enabled) {
        return true;  // Not in ring mode, all layers are mine
    }

    // Simple contiguous assignment: each node owns layer_start to layer_end
    return (layer_id >= ring_config.layer_start && layer_id < ring_config.layer_end);
}

int32_t rpc_server::map_layer_to_local_id(uint32_t layer_id) const {
    if (!ring_mode_enabled) {
        return layer_id;  // Not in ring mode, global = local
    }

    if (!this_layer_is_mine(layer_id)) {
        return -1;  // Not our layer
    }

    return layer_id - ring_config.layer_start;
}

uint32_t rpc_server::get_layer_start() const {
    return ring_config.layer_start;
}

uint32_t rpc_server::get_layer_end() const {
    return ring_config.layer_end;
}

// Static layer assignment helpers (can be used without rpc_server instance)
static bool rpc_ring_layer_is_mine(uint32_t layer_id, uint32_t layer_start, uint32_t layer_end) {
    return (layer_id >= layer_start && layer_id < layer_end);
}

static void rpc_ring_compute_layer_windows(
    uint32_t n_layers,
    uint32_t n_world,
    uint32_t * layer_starts,   // Output: start layer for each rank
    uint32_t * layer_ends      // Output: end layer for each rank (exclusive)
) {
    // Simple equal distribution with remainder going to last nodes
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
#endif // ACI_RPC_RING

static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             sockfd_t sockfd) {
    rpc_server server(backends, cache_dir);
    uint8_t cmd;
    if (!recv_data(sockfd, &cmd, 1)) {
        return;
    }
    // the first command sent by the client must be HELLO
    if (cmd != RPC_CMD_HELLO) {
        GGML_LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }
    if (!recv_msg(sockfd, nullptr, 0)) {
        return;
    }
    rpc_msg_hello_rsp response;
    server.hello(response);
    if (!send_msg(sockfd, &response, sizeof(response))) {
        return;
    }
    while (true) {
        if (!recv_data(sockfd, &cmd, 1)) {
            break;
        }
        // Check for valid command range
#ifdef ACI_RPC_RING // ring command validation
        // Standard commands or ring commands (20-23)
        bool is_valid_cmd = (cmd < RPC_CMD_COUNT) ||
                           (cmd >= RPC_CMD_RING_INIT && cmd <= RPC_CMD_RING_COMPUTE);
        if (!is_valid_cmd) {
            GGML_LOG_ERROR("[RPC] Invalid command (validation): %d (valid range: 0-%d or %d-%d)\n",
                          cmd, RPC_CMD_COUNT-1, RPC_CMD_RING_INIT, RPC_CMD_RING_COMPUTE);
            break;
        }
        // Debug: log ring commands for troubleshooting
        if (cmd >= RPC_CMD_RING_INIT) {
            GGML_LOG_INFO("[RPC] Received ring command: %d (RING_INIT=%d, RING_COMPUTE=%d)\n",
                         cmd, RPC_CMD_RING_INIT, RPC_CMD_RING_COMPUTE);
        }
#else
        if (cmd >= RPC_CMD_COUNT) {
            break;
        }
#endif // ACI_RPC_RING
        switch (cmd) {
            case RPC_CMD_HELLO: {
                // HELLO command is handled above
                return;
            }
            case RPC_CMD_DEVICE_COUNT: {
                if (!recv_msg(sockfd, nullptr, 0)) {
                    return;
                }
                rpc_msg_device_count_rsp response;
                response.device_count = backends.size();
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_alloc_buffer_rsp response;
                if (!server.alloc_buffer(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_SIZE: {
                rpc_msg_get_alloc_size_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alloc_size_rsp response;
                if (!server.get_alloc_size(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_get_alignment_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alignment_rsp response;
                if (!server.get_alignment(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_get_max_size_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_max_size_rsp response;
                if (!server.get_max_size(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_buffer_get_base_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_buffer_get_base_rsp response;
                if (!server.buffer_get_base(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_free_buffer_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                if (!server.free_buffer(request)) {
                    return;
                }
                if (!send_msg(sockfd, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_CLEAR: {
                rpc_msg_buffer_clear_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                if (!server.buffer_clear(request)) {
                    return;
                }
                if (!send_msg(sockfd, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR: {
                // Get configurable chunk size
                const size_t CHUNK_SIZE = get_chunk_size();
                
                // First, receive the message size
                uint64_t input_size;
                if (!recv_data(sockfd, &input_size, sizeof(input_size))) {
                    return;
                }
                
                // Minimum size check for header
                const size_t header_size = sizeof(rpc_tensor) + sizeof(uint64_t);
                
                if (input_size < header_size) {
                    GGML_LOG_ERROR("[%s] Input size too small for header: %" PRIu64 "\n", 
                                   __func__, input_size);
                    // Consume any remaining data to keep sync
                    consume_remaining_data(sockfd, input_size);
                    return;
                }
                
                // Receive header (rpc_tensor + offset)
                rpc_tensor in_tensor;
                if (!recv_data(sockfd, &in_tensor, sizeof(in_tensor))) {
                    return;
                }
                
                uint64_t offset;
                if (!recv_data(sockfd, &offset, sizeof(offset))) {
                    return;
                }
                
                // Calculate data size
                size_t data_size = input_size - header_size;
                
                // Create temporary context for tensor deserialization
                struct ggml_init_params params {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx_ptr { ggml_init(params) };
                GGML_ASSERT(ctx_ptr != nullptr);
                ggml_context * ctx = ctx_ptr.get();
                
                // Deserialize tensor metadata
                ggml_tensor * tensor = server.deserialize_tensor(ctx, &in_tensor);
                if (tensor == nullptr || tensor->buffer == nullptr) {
                    GGML_LOG_ERROR("[%s] Failed to deserialize tensor or buffer not found\n", __func__);
                    // Consume remaining data to maintain protocol sync
                    consume_remaining_data(sockfd, data_size);
                    return;
                }
                
                // Validate tensor bounds
                if (!validate_tensor_bounds(tensor, in_tensor.data, offset, data_size)) {
                    GGML_LOG_ERROR("[%s] Tensor bounds validation failed\n", __func__);
                    consume_remaining_data(sockfd, data_size);
                    return;
                }
                
                GGML_PRINT_DEBUG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu\n", 
                                __func__, (void*)tensor->buffer, tensor->data, offset, data_size);
                
                // Determine if we can write directly to tensor memory
                const bool is_host_buffer = ggml_backend_buffer_is_host(tensor->buffer);
                
                // Allocate chunk buffer only if needed (not for host buffers)
                std::vector<uint8_t> chunk_buffer;
                if (!is_host_buffer) {
                    chunk_buffer.resize(std::min(CHUNK_SIZE, data_size));
                }

                // Initialize streaming hash for caching
                uint64_t streaming_hash = 0;
                const uint64_t fnv_prime = 0x100000001b3ULL;
                const size_t hash_threshold = get_hash_threshold();
                const bool should_cache = (cache_dir != nullptr && data_size > hash_threshold);

                // Prepare cache file for streaming write (avoids GPU readback)
                std::ofstream cache_stream;
                fs::path cache_tmp_file;
                fs::path cache_final_file;

                if (should_cache) {
                    streaming_hash = 0xcbf29ce484222325ULL; // FNV-1a init value

                    // Use unique temp filename (we don't know final hash until streaming completes)
                    // Format: <pid>_<thread_id>_<timestamp>.tmp
                    char tmp_name[64];
#ifdef _WIN32
                    int pid = (int)GetCurrentProcessId();
#else
                    int pid = (int)getpid();
#endif
                    snprintf(tmp_name, sizeof(tmp_name), "%d_%lx_%lx.tmp",
                             pid,
                             (unsigned long)std::hash<std::thread::id>{}(std::this_thread::get_id()),
                             (unsigned long)std::chrono::steady_clock::now().time_since_epoch().count());
                    cache_tmp_file = fs::path(cache_dir) / tmp_name;

                    cache_stream.open(cache_tmp_file, std::ios::binary);
                    if (!cache_stream) {
                        GGML_LOG_WARN("[%s] Failed to open temp cache file, caching disabled for this transfer\n", __func__);
                    }
                }

                // Receive data in chunks
                size_t bytes_received = 0;
                bool success = true;

                while (bytes_received < data_size && success) {
                    size_t chunk_size = std::min(CHUNK_SIZE, data_size - bytes_received);
                    void* recv_buffer = nullptr;

                    if (is_host_buffer) {
                        // Direct receive into tensor memory
                        recv_buffer = (char*)tensor->data + offset + bytes_received;
                    } else {
                        // Receive into temporary buffer
                        recv_buffer = chunk_buffer.data();
                    }

                    if (!recv_data(sockfd, recv_buffer, chunk_size)) {
                        GGML_LOG_ERROR("[%s] Failed to receive chunk at offset %zu\n",
                                       __func__, bytes_received);
                        success = false;
                        break;
                    }

                    // For non-host buffers, copy to device
                    if (!is_host_buffer) {
                        ggml_backend_tensor_set(tensor, chunk_buffer.data(),
                                               offset + bytes_received, chunk_size);
                    }

                    // Stream to cache file and update hash simultaneously
                    if (should_cache) {
                        const uint8_t* chunk_data = is_host_buffer ?
                            (uint8_t*)((char*)tensor->data + offset + bytes_received) :
                            chunk_buffer.data();

                        // Write chunk to cache file
                        if (cache_stream.is_open()) {
                            cache_stream.write((const char*)chunk_data, chunk_size);
                            if (!cache_stream) {
                                GGML_LOG_WARN("[%s] Failed to write chunk to cache, disabling cache for this transfer\n", __func__);
                                cache_stream.close();
                                std::error_code ec;
                                fs::remove(cache_tmp_file, ec);
                            }
                        }

                        // Update streaming hash
                        for (size_t i = 0; i < chunk_size; i++) {
                            streaming_hash ^= chunk_data[i];
                            streaming_hash *= fnv_prime;
                        }
                    }

                    bytes_received += chunk_size;

                    // Log progress for large transfers
                    if (data_size > 1024 * 1024 * 1024) { // > 1GB
                        GGML_LOG_INFO("[%s] Progress: %zu / %zu bytes (%.1f%%)\n",
                                      __func__, bytes_received, data_size,
                                      100.0 * bytes_received / data_size);
                    }
                }

                // Handle failed transfer - consume remaining data to maintain protocol sync
                if (!success) {
                    size_t remaining = data_size - bytes_received;
                    GGML_LOG_ERROR("[%s] Transfer failed after %zu of %zu bytes, consuming remaining %zu bytes\n",
                                   __func__, bytes_received, data_size, remaining);
                    consume_remaining_data(sockfd, remaining);
                    // Clean up partial cache file
                    if (cache_stream.is_open()) {
                        cache_stream.close();
                        std::error_code ec;
                        fs::remove(cache_tmp_file, ec);
                    }
                    return;
                }

                // Finalize cache file if streaming write succeeded
                if (should_cache && success && cache_stream.is_open()) {
                    cache_stream.close();

                    // Compute final filename from actual content hash
                    char final_hash_str[17];
                    snprintf(final_hash_str, sizeof(final_hash_str), "%016" PRIx64, streaming_hash);
                    cache_final_file = fs::path(cache_dir) / final_hash_str;

                    std::error_code ec;
                    if (fs::exists(cache_final_file)) {
                        // Cache already exists (race or duplicate transfer), discard temp
                        fs::remove(cache_tmp_file, ec);
                        GGML_LOG_DEBUG("[%s] Cache file already exists: %s\n", __func__, cache_final_file.c_str());
                    } else {
                        // Atomic rename to publish the cache file
                        fs::rename(cache_tmp_file, cache_final_file, ec);
                        if (ec) {
                            GGML_LOG_WARN("[%s] Failed to rename cache file: %s\n", __func__, ec.message().c_str());
                            fs::remove(cache_tmp_file, ec);
                        } else {
                            GGML_LOG_INFO("[%s] Cached tensor to '%s' (size: %.2f MB, hash: 0x%016" PRIx64 ")\n",
                                          __func__, cache_final_file.c_str(), data_size / (1024.0 * 1024.0), streaming_hash);
                        }
                    }
                }

                // No result is sent for SET_TENSOR command per original protocol
                break;
            }
            case RPC_CMD_SET_TENSOR_HASH: {
                rpc_msg_set_tensor_hash_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_set_tensor_hash_rsp response;
                if (!server.set_tensor_hash(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_INIT_TENSOR: {
                rpc_msg_init_tensor_req request;
                if (!recv_msg(sockfd, &request,sizeof(request))) {
                    return;
                }
                if (!server.init_tensor(request)) {
                    return;
                }
                if (!send_msg(sockfd, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR: {
                rpc_msg_get_tensor_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                if (!server.get_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_COPY_TENSOR: {
                rpc_msg_copy_tensor_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_copy_tensor_rsp response;
                if (!server.copy_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sockfd, input)) {
                    return;
                }
                if (!server.graph_compute(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_RECOMPUTE: {
                rpc_msg_graph_recompute_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                if (!server.graph_recompute(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_get_device_memory_req request;
                if (!recv_msg(sockfd, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_device_memory_rsp response;
                if (!server.get_device_memory(request, response)) {
                    return;
                }
                if (!send_msg(sockfd, &response, sizeof(response))) {
                    return;
                }
                break;
            }
#ifdef ACI_RPC_RING // ring command case blocks
            case RPC_CMD_RING_INIT: {
                rpc_ring_config ring_config;
                LOG_DBG("[Ring] RING_INIT: expecting %zu bytes for ring_config\n", sizeof(ring_config));
                if (!recv_msg(sockfd, &ring_config, sizeof(ring_config))) {
                    GGML_LOG_ERROR("[Ring] RING_INIT: recv_msg FAILED\n");
                    return;
                }
                LOG_DBG("[Ring] RING_INIT: rank=%u, n_world=%u, next_peer=%s\n",
                       ring_config.rank, ring_config.n_world, ring_config.next_peer);

                server.enable_ring_mode(ring_config);

                uint8_t ack = 1;
                if (!send_msg(sockfd, &ack, sizeof(ack))) {
                    return;
                }
                // Note: ring connections will be established after all workers receive their config
                break;
            }
            case RPC_CMD_RING_FORWARD: {
                // This is handled directly in ring_receive_tensor(), not here
                // But we need to handle it if it comes through the main command loop
                GGML_LOG_ERROR("[Ring] RING_FORWARD should be received via ring socket, not control socket\n");
                break;
            }
            case RPC_CMD_RING_SYNC: {
                // Handle sync request - sync_id=1 means establish ring connections
                rpc_msg_ring_sync_req req;
                if (!recv_msg(sockfd, &req, sizeof(req))) {
                    return;
                }

                LOG_DBG("[Ring] RING_SYNC: id=%u\n", req.sync_id);

                rpc_msg_ring_sync_rsp rsp = { req.sync_id, 0 };

                if (req.sync_id == 1) {
                    // Establish ring connections (accept from prev, connect to next)
                    if (server.init_ring_connections()) {
                        rsp.ready = 1;
                        LOG_DBG("[Ring] Ring connections established via RING_SYNC\n");
                    } else {
                        GGML_LOG_ERROR("[Ring] Failed to establish ring connections via RING_SYNC\n");
                        rsp.ready = 0;
                    }
                } else {
                    // Generic sync - just acknowledge
                    rsp.ready = 1;
                }

                if (!send_msg(sockfd, &rsp, sizeof(rsp))) {
                    return;
                }
                break;
            }
            case RPC_CMD_RING_COMPUTE: {
                // Ring compute: receive graph payload and execute with activation pipeline
                std::vector<uint8_t> input;
                if (!recv_msg(sockfd, input)) {
                    return;
                }

                // Lazy initialization of ring connections on first RING_COMPUTE
                // This ensures all workers have received their config before connections are established
                if (!server.ensure_ring_connections()) {
                    GGML_LOG_ERROR("[Ring] Failed to ensure ring connections are ready\n");
                    return;
                }

                // Parse sequence_id from the first bytes of input
                if (input.size() < sizeof(uint32_t)) {
                    GGML_LOG_ERROR("[Ring] RING_COMPUTE: input too small for sequence_id\n");
                    return;
                }
                uint32_t sequence_id;
                memcpy(&sequence_id, input.data(), sizeof(sequence_id));

                LOG_DBG("[Ring] RING_COMPUTE: seq_id=%u, payload_size=%zu\n",
                       sequence_id, input.size() - sizeof(uint32_t));

                // Rest of input is the graph_compute payload
                std::vector<uint8_t> graph_input(input.begin() + sizeof(uint32_t), input.end());

                if (!server.graph_compute_ring(graph_input, sequence_id)) {
                    GGML_LOG_ERROR("[Ring] RING_COMPUTE failed\n");
                    return;
                }

                // Send acknowledgment
                uint8_t ack = 1;
                if (!send_msg(sockfd, &ack, sizeof(ack))) {
                    return;
                }
                break;
            }
#endif // ACI_RPC_RING
            default: {
                // This should never happen if validation is correct
                GGML_LOG_ERROR("[RPC] Unhandled command in switch: %d (passed validation but no case matched)\n", cmd);
                return;
            }
        }
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    std::vector<ggml_backend_t> backends;
    printf("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }
#ifdef _WIN32
    {
        WSADATA wsaData;
        int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
        if (res != 0) {
            fprintf(stderr, "WSAStartup failed: %d\n", res);
            return;
        }
    }
#endif
    auto server_socket = create_server_socket(host.c_str(), port);
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        return;
    }
    while (true) {
        auto client_socket = socket_accept(server_socket->fd);
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            return;
        }
        printf("Accepted client connection\n");
        fflush(stdout);
        rpc_serve_client(backends, cache_dir, client_socket->fd);
        printf("Client connection closed\n");
        fflush(stdout);
    }
#ifdef _WIN32
    WSACleanup();
#endif
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

#ifdef ACI_RPC_RING // ring server entry point
void ggml_backend_rpc_start_ring_server(
    const char * endpoint,
    const char * cache_dir,
    size_t n_threads,
    size_t n_devices,
    ggml_backend_dev_t * devices,
    const struct rpc_ring_config * ring_config
) {
    if (n_devices == 0 || devices == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_ring_server\n");
        return;
    }
    if (ring_config == nullptr) {
        fprintf(stderr, "Ring config is required for ring server\n");
        return;
    }

    std::vector<ggml_backend_t> backends;
    printf("Starting RPC Ring Server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("  ring rank      : %u/%u\n", ring_config->rank, ring_config->n_world);
    printf("  next peer      : %s\n", ring_config->next_peer);
    printf("  layer range    : %u-%u\n", ring_config->layer_start, ring_config->layer_end);
    printf("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }
#ifdef _WIN32
    {
        WSADATA wsaData;
        int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
        if (res != 0) {
            fprintf(stderr, "WSAStartup failed: %d\n", res);
            return;
        }
    }
#endif

    // Create server and enable ring mode
    rpc_server server(backends, cache_dir);

    // Compute layer windows if not set (for simple equal distribution)
    if (ring_config->n_layers > 0 && ring_config->layer_start == 0 && ring_config->layer_end == 0) {
        uint32_t layer_starts[GGML_RPC_MAX_RING_NODES] = {0};
        uint32_t layer_ends[GGML_RPC_MAX_RING_NODES] = {0};
        rpc_ring_compute_layer_windows(ring_config->n_layers, ring_config->n_world, layer_starts, layer_ends);

        // Update our config with computed values
        rpc_ring_config updated_config = *ring_config;
        updated_config.layer_start = layer_starts[ring_config->rank];
        updated_config.layer_end = layer_ends[ring_config->rank];

        // Also populate n_layer_window array
        for (uint32_t i = 0; i < ring_config->n_world; i++) {
            updated_config.n_layer_window[i] = layer_ends[i] - layer_starts[i];
        }

        server.enable_ring_mode(updated_config);
        printf("  layer range    : %u-%u (computed)\n", updated_config.layer_start, updated_config.layer_end);
    } else {
        server.enable_ring_mode(*ring_config);
    }

    // Initialize ring connections before accepting client connections
    printf("[Ring] Initializing ring connections...\n");
    if (!server.init_ring_connections()) {
        fprintf(stderr, "[Ring] Failed to initialize ring connections\n");
        for (auto backend : backends) {
            ggml_backend_free(backend);
        }
#ifdef _WIN32
        WSACleanup();
#endif
        return;
    }
    printf("[Ring] Ring connections ready\n");

    // Now start the regular RPC server
    auto server_socket = create_server_socket(host.c_str(), port);
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        for (auto backend : backends) {
            ggml_backend_free(backend);
        }
#ifdef _WIN32
        WSACleanup();
#endif
        return;
    }

    printf("[Ring] Ring server ready, waiting for client connections on %s\n", endpoint);
    fflush(stdout);

    while (true) {
        auto client_socket = socket_accept(server_socket->fd);
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            break;
        }
        printf("Accepted client connection\n");
        fflush(stdout);
        rpc_serve_client(backends, cache_dir, client_socket->fd);
        printf("Client connection closed\n");
        fflush(stdout);
    }

#ifdef _WIN32
    WSACleanup();
#endif
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}
#endif // ACI_RPC_RING

// device interface

struct ggml_backend_rpc_device_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    std::string description;
};

static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    //TODO: call the remote backend and cache the results
    return true;
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
#ifdef ACI_RPC_RING // ring function pointer lookups
    if (std::strcmp(name, "ggml_backend_rpc_init_ring") == 0) {
        return (void *)ggml_backend_rpc_init_ring;
    }
    if (std::strcmp(name, "ggml_backend_rpc_is_ring_mode") == 0) {
        return (void *)ggml_backend_rpc_is_ring_mode;
    }
#endif // ACI_RPC_RING
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        GGML_LOG_ERROR("Failed to connect to %s\n", endpoint);
        return 0;
    }
    rpc_msg_device_count_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_DEVICE_COUNT, nullptr, 0, &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint    = */ endpoint,
            /* .device      = */ ind,
            /* .name        = */ dev_name,
            /* .description = */ dev_desc
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)
