// The RPC server refuses a message whose length prefix is above its cap (256 MiB). The cap is
// GGML_RPC_MAX_MSG_SIZE in ggml-rpc.cpp. Tensor data is sent in chunks and in groups of rows, so the cap does not
// limit it.
//
// The test runs a real RPC server on 127.0.0.1 with the CPU device and speaks the wire protocol over a TCP socket:
//   [cmd: u8] [size: u64] [size bytes]
// For each command that is received into one buffer it sends a prefix one byte above the cap and no data. A server
// with the cap closes the connection at once. If the connection stays open instead, the test fails on its
// receive timeout.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define TEST_CHECK(cond, what) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", what, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// must match ggml-rpc.cpp
static constexpr uint64_t RPC_MAX_MSG_SIZE          = 256ull * 1024ull * 1024ull;
static constexpr uint8_t  RPC_CMD_GRAPH_COMPUTE     = 10;
static constexpr uint8_t  RPC_CMD_HELLO             = 14;
static constexpr uint8_t  RPC_CMD_SET_TENSOR_2D     = 18;
static constexpr uint8_t  RPC_CMD_SUPPORTS_OP_BATCH = 23;
static constexpr size_t   RPC_CONN_CAPS_SIZE        = 24;

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t flags;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

static bool send_all(int s, const void * buf, size_t len) {
    const char * p = (const char *) buf;
    while (len > 0) {
        const ssize_t n = send(s, p, len, 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p   += n;
        len -= (size_t) n;
    }
    return true;
}

static bool recv_all(int s, void * buf, size_t len) {
    char * p = (char *) buf;
    while (len > 0) {
        const ssize_t n = recv(s, p, len, 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p   += n;
        len -= (size_t) n;
    }
    return true;
}

static int pick_free_port() {
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) {
        return 0;
    }
    sockaddr_in addr = {};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    int port = 0;
    if (bind(s, (sockaddr *) &addr, sizeof(addr)) == 0 && getsockname(s, (sockaddr *) &addr, &len) == 0) {
        port = ntohs(addr.sin_port);
    }
    close(s);
    return port;
}

// connects and completes the handshake; the server may still be binding, so retry for a few seconds
static int connect_hello(int port) {
    sockaddr_in addr = {};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons((uint16_t) port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int s = -1;
    for (int attempt = 0; attempt < 100; attempt++) {
        s = socket(AF_INET, SOCK_STREAM, 0);
        TEST_CHECK(s >= 0, "socket");
        if (connect(s, (sockaddr *) &addr, sizeof(addr)) == 0) {
            break;
        }
        close(s);
        s = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    TEST_CHECK(s >= 0, "connect to the RPC server");

    const uint8_t  cmd  = RPC_CMD_HELLO;
    const uint8_t  caps[RPC_CONN_CAPS_SIZE] = {};
    const uint64_t size = sizeof(caps);
    TEST_CHECK(send_all(s, &cmd, 1) && send_all(s, &size, sizeof(size)) && send_all(s, caps, sizeof(caps)), "send HELLO");

    uint64_t          rsp_size = 0;
    rpc_msg_hello_rsp rsp;
    TEST_CHECK(recv_all(s, &rsp_size, sizeof(rsp_size)) && rsp_size == sizeof(rsp) && recv_all(s, &rsp, sizeof(rsp)),
               "receive the HELLO response");
    TEST_CHECK(rsp.major == RPC_PROTO_MAJOR_VERSION, "protocol version");
    return s;
}

enum class outcome { closed, open };

// sends a command and a length prefix with no data, then reports whether the server closed the connection
static outcome send_prefix(int port, uint8_t cmd, uint64_t size, int wait_ms) {
    const int s = connect_hello(port);
    TEST_CHECK(send_all(s, &cmd, 1) && send_all(s, &size, sizeof(size)), "send the length prefix");

    timeval tv;
    tv.tv_sec  = wait_ms / 1000;
    tv.tv_usec = (wait_ms % 1000) * 1000;
    TEST_CHECK(setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0, "set the receive timeout");

    char    byte;
    ssize_t n;
    do {
        n = recv(s, &byte, 1, 0);
    } while (n < 0 && errno == EINTR);
    const bool timed_out = n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
    TEST_CHECK(n <= 0, "the server must not answer a message it has not received");
    close(s);
    // n == 0 is an orderly close; a reset is a close too
    return timed_out ? outcome::open : outcome::closed;
}

int main() {
    const int port = pick_free_port();
    TEST_CHECK(port != 0, "pick a free port");

    // device 0 can be an accelerator; the test needs no GPU
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            dev = ggml_backend_dev_get(i);
            break;
        }
    }
    TEST_CHECK(dev != nullptr, "find the CPU device");

    char endpoint[64];
    snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%d", port);
    ggml_backend_dev_t devices[1] = { dev };
    // the server loops forever: the thread is detached and ends with the process
    std::thread([&]() { ggml_backend_rpc_start_server(endpoint, nullptr, 1, 1, devices); }).detach();

    // control: a small message whose data never arrives is waited for, so a close below is caused by the size
    TEST_CHECK(send_prefix(port, RPC_CMD_GRAPH_COMPUTE, 64, 500) == outcome::open,
               "a small pending message must keep the connection open");

    const uint8_t cmds[] = { RPC_CMD_GRAPH_COMPUTE, RPC_CMD_SET_TENSOR_2D, RPC_CMD_SUPPORTS_OP_BATCH };
    for (const uint8_t cmd : cmds) {
        TEST_CHECK(send_prefix(port, cmd, RPC_MAX_MSG_SIZE + 1, 20000) == outcome::closed,
                   "a message one byte above the cap must be refused");
        TEST_CHECK(send_prefix(port, cmd, UINT64_MAX, 20000) == outcome::closed,
                   "a message of the largest possible size must be refused");
        printf("cmd %d: refused above the cap\n", cmd);
    }

    // the refusal ends that connection only
    close(connect_hello(port));
    printf("server still accepts connections\n");
    // the server thread is still running: leave without static destructors
    fflush(stdout);
    _exit(0);
}
