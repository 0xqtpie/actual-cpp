#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

struct socket_t;
typedef std::shared_ptr<socket_t> socket_ptr;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB
static constexpr size_t RPC_CONN_CAPS_SIZE = 24;

struct socket_t {
    ~socket_t();

    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    // Must be called at every message boundary: the RDMA transport coalesces
    // writes into fixed-size frames and posts the trailing partial frame only
    // here. No-op on TCP.
    bool flush();

    socket_ptr accept();

    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);
    const char * transport_name() const;

    static socket_ptr create_server(const char * host, int port);
    static socket_ptr connect(const char * host, int port);

    // Actual ring topology and other consumers that previously poked at the raw
    // socket fd go through these transport-agnostic helpers instead, so the
    // pimpl can transparently use a different transport (RDMA, ...).

    // Block up to timeout_sec waiting for the socket to become readable. A
    // timeout_sec < 0 blocks indefinitely; 0 polls without blocking. Returns
    // true if data became readable, false on timeout or error.
    bool wait_readable(int timeout_sec);

    // Non-blocking peek of up to size bytes. Returns the number of bytes
    // available (>=0) or -1 on error. Does not consume bytes from the stream.
    int peek(void * data, size_t size);

    // Non-blocking liveness check used by the ring reconnection logic. Returns
    // false if the peer has closed the connection or the socket is in error.
    bool is_alive();

    // Receive timeout for blocking recv() calls. Pass 0 to disable.
    bool set_recv_timeout(int timeout_sec);

    // Discover the local IPv4 address of the connected socket as a
    // dotted-decimal string. Used by the ring master to learn which interface
    // workers reach it on so it can advertise that address back to them.
    bool get_local_ipv4_str(char * out, size_t out_size);

    // Composite of wait_readable + accept used by ring code to wait for the
    // previous peer to dial in within a bounded window. Returns nullptr on
    // timeout, accept failure, or a NULL listener.
    static socket_ptr accept_with_timeout(const socket_ptr & listener, int timeout_sec);

    // Debug helper: log the local and peer endpoints of a connected socket.
    void log_endpoints(const char * label);

private:
    struct impl;
    explicit socket_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

bool rpc_transport_init();
void rpc_transport_shutdown();
