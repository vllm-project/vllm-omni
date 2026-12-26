// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "sio_ipc_ctx.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_rt.h"

extern "C" int32_t rtGetL2CacheOffset(uint32_t deviceId, uint64_t* offset);

namespace minimax_h3 {
namespace ascend_a3 {
namespace mc2 {

namespace {

static std::string acl_err_str(const char* op, aclError err) {
    const char* msg = aclGetRecentErrMsg();
    std::ostringstream oss;
    oss << "[minimax_h3.ascend_a3.mc2] " << op << " failed (aclError=" << static_cast<int>(err) << ")";
    if (msg && msg[0] != '\0') {
        oss << ": " << msg;
    }
    return oss.str();
}

static void send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] IPC socket send failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("[minimax_h3.ascend_a3.mc2] IPC socket peer closed during send");
        }
        sent += static_cast<size_t>(n);
    }
}

static void recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t recvd = 0;
    while (recvd < len) {
        ssize_t n = ::recv(fd, p + recvd, len - recvd, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] IPC socket recv failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("[minimax_h3.ascend_a3.mc2] IPC socket peer closed during recv");
        }
        recvd += static_cast<size_t>(n);
    }
}

static void set_sock_timeout(int fd, double timeout_sec) {
    struct timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_sec);
    tv.tv_usec = static_cast<suseconds_t>((timeout_sec - static_cast<double>(tv.tv_sec)) * 1e6);
    if (tv.tv_sec == 0 && tv.tv_usec == 0) tv.tv_sec = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static std::vector<int32_t> parse_visible_devices() {
    std::vector<int32_t> devs;
    const char* env = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
    if (!env || env[0] == '\0') return devs;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            try {
                devs.push_back(std::stoi(item));
            } catch (...) {
            }
        }
    }
    return devs;
}

struct HandshakeMeta {
    int32_t rank;
    int32_t bare_pid;
    int32_t local_dev;
    int32_t phy_dev;
    uint64_t data_bytes;
    uint64_t flag_bytes;
};

struct HandshakeKeys {
    char data_key[128];
    char flag_key[128];
};

static size_t align_up_2m(size_t sz) {
    constexpr size_t kAlign = 2ULL * 1024ULL * 1024ULL;
    return ((sz + kAlign - 1) / kAlign) * kAlign;
}

static std::string sanitize_session(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "default";
    if (out.size() > 48) out.resize(48);
    return out;
}

} // namespace

SioIpcContext::SioIpcContext(int32_t rank,
                             int32_t world_size,
                             int32_t local_device,
                             int32_t peer_device,
                             const std::string& session_id,
                             size_t ipc_buf_bytes,
                             double timeout_sec)
    : rank_(rank),
      world_size_(world_size),
      local_device_(local_device),
      peer_device_(peer_device),
      data_bytes_(align_up_2m(ipc_buf_bytes < (64ULL << 20) ? (64ULL << 20) : ipc_buf_bytes)),
      flag_bytes_(MC2_FLAG_BUF_BYTES) {
    if (world_size != 2 || (rank != 0 && rank != 1)) {
        throw std::invalid_argument("[minimax_h3.ascend_a3.mc2] SioIpcContext requires world_size==2 and rank in {0, 1}");
    }
    try {
        init_ipc(session_id, timeout_sec);
    } catch (...) {
        close(false);
        throw;
    }
}

SioIpcContext::~SioIpcContext() {
    close(false);
}

void SioIpcContext::init_ipc(const std::string& session_id, double timeout_sec) {
    aclError err = aclrtSetDevice(local_device_);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(acl_err_str("aclrtSetDevice", err));
    }

    // Query hardware L2 bypass VA window offset on dav-2201 (safe fallback to 0 if unsupported)
    {
        uint64_t l2_off = 0;
        if (rtGetL2CacheOffset(static_cast<uint32_t>(local_device_), &l2_off) == 0) {
            l2_cache_offset_ = l2_off;
        } else {
            l2_cache_offset_ = 0;
        }
    }

    // Resolve physical Die IDs from ASCEND_RT_VISIBLE_DEVICES when present
    auto vis = parse_visible_devices();
    if (local_device_ >= 0 && static_cast<size_t>(local_device_) < vis.size()) {
        local_phy_id_ = vis[local_device_];
    } else {
        local_phy_id_ = local_device_;
    }

    // Enable P2P access between local_device_ and peer_device_
    int32_t can_access = 0;
    err = aclrtDeviceCanAccessPeer(&can_access, local_device_, peer_device_);
    if (err != ACL_SUCCESS || !can_access) {
        throw std::runtime_error(acl_err_str("aclrtDeviceCanAccessPeer", err));
    }
    err = aclrtDeviceEnablePeerAccess(peer_device_, 0);
    if (err != ACL_SUCCESS) {
        // Ignore if already enabled in this process
        int32_t status = 0;
        if (aclrtDevicePeerAccessStatus(local_device_, peer_device_, &status) != ACL_SUCCESS || status == 0) {
            throw std::runtime_error(acl_err_str("aclrtDeviceEnablePeerAccess", err));
        }
    }
    peer_access_enabled_ = true;

    // Fetch bare host TGID required by Ascend kernel driver across PID namespaces
    int32_t bare_pid = 0;
    err = aclrtDeviceGetBareTgid(&bare_pid);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(acl_err_str("aclrtDeviceGetBareTgid", err));
    }

    // Allocate aligned device buffers:
    //   local_own_  : 2-slot local-only ping-pong buffer for our Cube GEMM partials (not IPC-exported)
    //   local_data_ : 2-slot IPC-exported receive buffer (peer Cube Fixpipe Dual-Push lands here) + 32 MiB P2P region
    //   local_flag_ : 2 MiB IPC-exported flag buffer (peer pushes band_ready & call_done here -> 0 remote polling)
    size_t own_bytes = gemm_slot_bytes() * 2ULL;
    err = aclrtMalloc(&local_own_, own_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || !local_own_) {
        throw std::runtime_error(acl_err_str("aclrtMalloc(local_own)", err));
    }
    err = aclrtMalloc(&local_data_, data_bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || !local_data_) {
        throw std::runtime_error(acl_err_str("aclrtMalloc(local_data)", err));
    }
    err = aclrtMalloc(&local_flag_, flag_bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || !local_flag_) {
        throw std::runtime_error(acl_err_str("aclrtMalloc(local_flag)", err));
    }
    err = aclrtMemset(local_flag_, flag_bytes_, 0, flag_bytes_);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(acl_err_str("aclrtMemset(local_flag)", err));
    }

    // Establish Unix domain socket between rank 0 and rank 1
    sock_path_ = "/tmp/minimax_h3_a3_mc2_" + sanitize_session(session_id) + ".sock";
    int listen_fd = -1;
    int conn_fd = -1;

    auto close_fds = [&]() {
        if (conn_fd >= 0) { ::close(conn_fd); conn_fd = -1; }
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
        if (owns_sock_ && !sock_path_.empty()) {
            ::unlink(sock_path_.c_str());
            owns_sock_ = false;
        }
    };

    try {
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path_.c_str(), sizeof(addr.sun_path) - 1);

        if (rank_ == 0) {
            listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (listen_fd < 0) {
                throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] socket() failed: ") + std::strerror(errno));
            }
            ::unlink(sock_path_.c_str());
            if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
                throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] bind() failed: ") + std::strerror(errno));
            }
            owns_sock_ = true;
            if (::listen(listen_fd, 1) < 0) {
                throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] listen() failed: ") + std::strerror(errno));
            }
            set_sock_timeout(listen_fd, timeout_sec);
            conn_fd = ::accept(listen_fd, nullptr, nullptr);
            if (conn_fd < 0) {
                throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] accept() timed out or failed: ") + std::strerror(errno));
            }
            set_sock_timeout(conn_fd, timeout_sec);
        } else {
            auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::milliseconds(static_cast<int64_t>(timeout_sec * 1000.0));
            while (true) {
                conn_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
                if (conn_fd < 0) {
                    throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] socket() failed: ") + std::strerror(errno));
                }
                if (::connect(conn_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                    break;
                }
                int saved = errno;
                ::close(conn_fd);
                conn_fd = -1;
                if (std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error(std::string("[minimax_h3.ascend_a3.mc2] connect() timed out: ") + std::strerror(saved));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            set_sock_timeout(conn_fd, timeout_sec);
        }

        // Phase 1: Exchange metadata (bare_pid, phy_dev, buffer sizes)
        HandshakeMeta my_meta{rank_, bare_pid, local_device_, local_phy_id_, data_bytes_, flag_bytes_};
        HandshakeMeta peer_meta{};
        if (rank_ == 0) {
            send_all(conn_fd, &my_meta, sizeof(my_meta));
            recv_all(conn_fd, &peer_meta, sizeof(peer_meta));
        } else {
            recv_all(conn_fd, &peer_meta, sizeof(peer_meta));
            send_all(conn_fd, &my_meta, sizeof(my_meta));
        }

        peer_phy_id_ = peer_meta.phy_dev;
        if (peer_meta.data_bytes != data_bytes_ || peer_meta.flag_bytes != flag_bytes_) {
            throw std::runtime_error("[minimax_h3.ascend_a3.mc2] IPC buffer size mismatch between rank 0 and rank 1");
        }
        // Same-card dual Dies on Ascend 910_93 are pairs (0,1), (2,3), (4,5), (6,7) linked via SIO
        is_sio_ = (local_phy_id_ >= 0 && peer_phy_id_ >= 0 &&
                   (local_phy_id_ / 2 == peer_phy_id_ / 2) &&
                   (local_phy_id_ != peer_phy_id_));

        // Phase 2: Export local buffers and whitelist peer bare_pid (+ configure SIO link if same-card)
        HandshakeKeys my_keys{};
        err = aclrtIpcMemGetExportKey(local_data_, data_bytes_, my_keys.data_key,
                                      sizeof(my_keys.data_key), ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT);
        if (err != ACL_SUCCESS) throw std::runtime_error(acl_err_str("aclrtIpcMemGetExportKey(data)", err));
        data_key_ = my_keys.data_key;

        err = aclrtIpcMemSetImportPid(my_keys.data_key, &peer_meta.bare_pid, 1);
        if (err != ACL_SUCCESS) throw std::runtime_error(acl_err_str("aclrtIpcMemSetImportPid(data)", err));

        err = aclrtIpcMemGetExportKey(local_flag_, flag_bytes_, my_keys.flag_key,
                                      sizeof(my_keys.flag_key), ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT);
        if (err != ACL_SUCCESS) throw std::runtime_error(acl_err_str("aclrtIpcMemGetExportKey(flag)", err));
        flag_key_ = my_keys.flag_key;

        err = aclrtIpcMemSetImportPid(my_keys.flag_key, &peer_meta.bare_pid, 1);
        if (err != ACL_SUCCESS) throw std::runtime_error(acl_err_str("aclrtIpcMemSetImportPid(flag)", err));

        if (is_sio_) {
            aclError e1 = aclrtIpcMemSetAttr(my_keys.data_key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK,
                                             ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_SIO);
            aclError e2 = aclrtIpcMemSetAttr(my_keys.flag_key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK,
                                             ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_SIO);
            if (e1 != ACL_SUCCESS || e2 != ACL_SUCCESS) {
                is_sio_ = false;
            }
        }

        // Phase 3: Exchange export keys
        HandshakeKeys peer_keys{};
        if (rank_ == 0) {
            send_all(conn_fd, &my_keys, sizeof(my_keys));
            recv_all(conn_fd, &peer_keys, sizeof(peer_keys));
        } else {
            recv_all(conn_fd, &peer_keys, sizeof(peer_keys));
            send_all(conn_fd, &my_keys, sizeof(my_keys));
        }

        // Phase 4: Import peer buffers with ENABLE_PEER_ACCESS
        err = aclrtIpcMemImportByKey(&peer_data_, peer_keys.data_key,
                                     ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
        if (err != ACL_SUCCESS || !peer_data_) {
            throw std::runtime_error(acl_err_str("aclrtIpcMemImportByKey(data)", err));
        }
        err = aclrtIpcMemImportByKey(&peer_flag_, peer_keys.flag_key,
                                     ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
        if (err != ACL_SUCCESS || !peer_flag_) {
            throw std::runtime_error(acl_err_str("aclrtIpcMemImportByKey(flag)", err));
        }

        // Phase 5: Final barrier so both ranks have mapped peer pointers before any kernel launch
        uint32_t ack_tx = 0xFA577002U;
        uint32_t ack_rx = 0;
        if (rank_ == 0) {
            send_all(conn_fd, &ack_tx, sizeof(ack_tx));
            recv_all(conn_fd, &ack_rx, sizeof(ack_rx));
        } else {
            recv_all(conn_fd, &ack_rx, sizeof(ack_rx));
            send_all(conn_fd, &ack_tx, sizeof(ack_tx));
        }
        if (ack_rx != 0xFA577002U) {
            throw std::runtime_error("[minimax_h3.ascend_a3.mc2] IPC handshake ACK mismatch");
        }
    } catch (...) {
        close_fds();
        throw;
    }

    close_fds();
}

void SioIpcContext::close(bool sync_device) {
    if (closed_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    // Never block indefinitely during SIGTERM/process teardown unless explicitly requested
    if (sync_device) {
        (void)aclrtSetDevice(local_device_);
        (void)aclrtSynchronizeDevice();
    }

    if (!data_key_.empty()) {
        (void)aclrtIpcMemClose(data_key_.c_str());
        data_key_.clear();
    }
    if (!flag_key_.empty()) {
        (void)aclrtIpcMemClose(flag_key_.c_str());
        flag_key_.clear();
    }
    peer_data_ = nullptr;
    peer_flag_ = nullptr;

    if (local_own_) {
        (void)aclrtFree(local_own_);
        local_own_ = nullptr;
    }
    if (local_data_) {
        (void)aclrtFree(local_data_);
        local_data_ = nullptr;
    }
    if (local_flag_) {
        (void)aclrtFree(local_flag_);
        local_flag_ = nullptr;
    }
    if (owns_sock_ && !sock_path_.empty()) {
        ::unlink(sock_path_.c_str());
        owns_sock_ = false;
    }
}

}  // namespace mc2
}  // namespace ascend_a3
}  // namespace minimax_h3
