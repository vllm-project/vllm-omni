// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace minimax_h3 {
namespace ascend_a3 {
namespace mc2 {

// Cache-line-aligned (64B = 8 uint64_t) flag buffer layout inside 2 MiB IPC flag buffer:
//   [0 .. 256*64 - 1]        : aic_ready[band][cid]       (16384 lines = 1 MiB)
//   [+0 .. +255]             : peer_band_ready[band]      (256 lines = 16 KiB, peer-pushed)
//   [+0 .. +15]              : local_ring_free[slot]      (16 lines = 1 KiB)
//   [+0 .. +15]              : peer_ring_free[slot]       (16 lines = 1 KiB, peer-pushed)
//   [+0 .. +63]              : p2p_ready[aiv_id]          (64 lines = 4 KiB)
//   [+0 .. +63]              : p2p_done[aiv_id]           (64 lines = 4 KiB)
static constexpr int32_t MC2_MAX_MTILES      = 256;
static constexpr int32_t MC2_MAX_NTILES      = 64;
static constexpr int32_t MC2_MAX_AIVS        = 64;
static constexpr int32_t MC2_RING_SLOTS      = 2;
static constexpr int32_t MC2_MAX_RING_SLOTS  = 16;
static constexpr int32_t MC2_FLAG_STRIDE_U64 = 8;

static constexpr size_t MC2_AIC_READY_BASE_U64 = 0;
static constexpr size_t MC2_BAND_READY_BASE_U64 =
    static_cast<size_t>(MC2_MAX_MTILES) * MC2_MAX_NTILES * MC2_FLAG_STRIDE_U64;
static constexpr size_t MC2_LOCAL_RING_FREE_BASE_U64 =
    MC2_BAND_READY_BASE_U64 + static_cast<size_t>(MC2_MAX_MTILES) * MC2_FLAG_STRIDE_U64;
static constexpr size_t MC2_PEER_RING_FREE_BASE_U64 =
    MC2_LOCAL_RING_FREE_BASE_U64 + static_cast<size_t>(MC2_MAX_RING_SLOTS) * MC2_FLAG_STRIDE_U64;
static constexpr size_t MC2_P2P_READY_BASE_U64 =
    MC2_PEER_RING_FREE_BASE_U64 + static_cast<size_t>(MC2_MAX_RING_SLOTS) * MC2_FLAG_STRIDE_U64;
static constexpr size_t MC2_P2P_DONE_BASE_U64 =
    MC2_P2P_READY_BASE_U64 + static_cast<size_t>(MC2_MAX_AIVS) * MC2_FLAG_STRIDE_U64;

static constexpr size_t MC2_FLAG_BUF_BYTES = 2ULL * 1024ULL * 1024ULL; // 2 MiB
static constexpr size_t MC2_P2P_REGION_BYTES = 32ULL * 1024ULL * 1024ULL; // 32 MiB dedicated for P2P Reduce

class SioIpcContext {
public:
    SioIpcContext(int32_t rank,
                  int32_t world_size,
                  int32_t local_device,
                  int32_t peer_device,
                  const std::string& session_id,
                  size_t ipc_buf_bytes,
                  double timeout_sec);
    ~SioIpcContext();

    SioIpcContext(const SioIpcContext&) = delete;
    SioIpcContext& operator=(const SioIpcContext&) = delete;

    // Idempotent, SIGTERM-safe teardown.
    void close(bool sync_device = false);

    bool is_closed() const { return closed_.load(std::memory_order_acquire); }
    bool is_sio() const { return is_sio_; }
    int32_t rank() const { return rank_; }
    int32_t world_size() const { return world_size_; }
    int32_t local_device() const { return local_device_; }
    int32_t peer_device() const { return peer_device_; }
    int32_t local_phy_id() const { return local_phy_id_; }
    int32_t peer_phy_id() const { return peer_phy_id_; }

    void* local_data() const { return local_data_; }
    void* peer_data() const { return peer_data_; }
    uint64_t* local_flag() const { return static_cast<uint64_t*>(local_flag_); }
    uint64_t* peer_flag() const { return static_cast<uint64_t*>(peer_flag_); }
    size_t data_bytes() const { return data_bytes_; }
    size_t flag_bytes() const { return flag_bytes_; }
    uint64_t l2_cache_offset() const { return l2_cache_offset_; }

    // Disjoint IPC memory regions:
    //   GEMM-MC2 2-slot ping-pong region: [0, data_bytes_ - MC2_P2P_REGION_BYTES)
    //   P2P-Reduce 2-slot region        : [data_bytes_ - MC2_P2P_REGION_BYTES, data_bytes_)
    size_t gemm_slot_bytes() const {
        return (data_bytes_ - MC2_P2P_REGION_BYTES) >> 1;
    }
    void* local_own_slot(uint64_t call_seq) const {
        size_t off = (call_seq & 1ULL) ? gemm_slot_bytes() : 0ULL;
        return static_cast<uint8_t*>(local_own_) + off;
    }
    void* local_gemm_slot(uint64_t call_seq) const {
        size_t off = (call_seq & 1ULL) ? gemm_slot_bytes() : 0ULL;
        return static_cast<uint8_t*>(local_data_) + off;
    }
    void* peer_gemm_slot(uint64_t call_seq) const {
        size_t off = (call_seq & 1ULL) ? gemm_slot_bytes() : 0ULL;
        return static_cast<uint8_t*>(peer_data_) + off;
    }

    void* local_p2p_data() const {
        return static_cast<uint8_t*>(local_data_) + (data_bytes_ - MC2_P2P_REGION_BYTES);
    }
    void* peer_p2p_data() const {
        return static_cast<uint8_t*>(peer_data_) + (data_bytes_ - MC2_P2P_REGION_BYTES);
    }
    size_t p2p_data_bytes() const { return MC2_P2P_REGION_BYTES; }

    uint64_t alloc_gemm_call_seq() { return gemm_call_seq_++; }
    uint64_t alloc_gemm_band_tags(uint64_t num_bands) {
        uint64_t base = gemm_band_tag_;
        gemm_band_tag_ += num_bands;
        return base;
    }
    uint64_t alloc_p2p_seq(uint64_t count) {
        uint64_t base = p2p_seq_;
        p2p_seq_ += count;
        return base;
    }

private:
    void init_ipc(const std::string& session_id, double timeout_sec);

    int32_t rank_ = 0;
    int32_t world_size_ = 2;
    int32_t local_device_ = 0;
    int32_t peer_device_ = 1;
    int32_t local_phy_id_ = -1;
    int32_t peer_phy_id_ = -1;
    bool is_sio_ = false;
    bool peer_access_enabled_ = false;

    size_t data_bytes_ = 0;
    size_t flag_bytes_ = MC2_FLAG_BUF_BYTES;

    void* local_own_ = nullptr;
    void* local_data_ = nullptr;
    void* peer_data_ = nullptr;
    void* local_flag_ = nullptr;
    void* peer_flag_ = nullptr;

    std::string data_key_;
    std::string flag_key_;
    std::string sock_path_;
    bool owns_sock_ = false;

    uint64_t gemm_call_seq_ = 1;
    uint64_t gemm_band_tag_ = 1;
    uint64_t p2p_seq_ = 1;
    uint64_t l2_cache_offset_ = 0;
    std::atomic<bool> closed_{false};
};

}  // namespace mc2
}  // namespace ascend_a3
}  // namespace minimax_h3
