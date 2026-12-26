// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
//
// Pure C-ABI host launcher for Ascend A3 (dav-2201) TP=2 MC2 + Cross-Process SIO P2P kernels.
// Zero Python/PyTorch/pybind11/HCCL library dependencies -> ABI-independent across Python 3.11-3.14.

#include <cstdint>
#include <exception>
#include <string>

#include "mc2_common.h"
#include "sio_ipc_ctx.h"

extern "C" void launch_fc2_v2_tp2(
    const void* x_gm,
    const void* w_gm,
    void* local_own_base,
    void* local_ipc_base,
    void* peer_ipc_base,
    uint64_t* local_sio_flag,
    uint64_t* peer_sio_flag,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t ring_slot_elems,
    uint64_t band_tag_base,
    uint64_t l2_cache_offset,
    int32_t group_m,
    int32_t w_is_nz,
    Mc2EpilogueParams ep,
    uint32_t num_aic,
    void* stream);

namespace {

thread_local std::string g_last_error;

inline void set_err(const std::string& msg) {
    g_last_error = msg;
}

int32_t validate_and_launch_outproj(
    void* ctx_handle,
    const void* x_ptr,
    const void* w_ptr,
    int64_t M,
    int64_t K,
    int64_t N,
    const Mc2EpilogueParams* ep,
    int32_t num_aic,
    int32_t group_m,
    int32_t w_is_nz,
    void* stream)
{
    if (!ctx_handle || !x_ptr || !w_ptr || !ep || !ep->out_hidden_ptr) {
        set_err("Invalid null pointer argument to MC2 OutProj launch");
        return -1;
    }
    auto* ctx = static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle);
    if (ctx->is_closed()) {
        set_err("SioIpcContext is closed");
        return -2;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 16) != 0 || (N % 16) != 0 || N > 16320) {
        set_err("Invalid GEMM shape: K and N must be positive multiples of 16 (N <= 16320)");
        return -3;
    }
    if (w_is_nz && ((N % 256) != 0 || (K % 256) != 0)) {
        set_err("w_is_nz=1 requires N and K to be multiples of 256");
        return -8;
    }
    if (num_aic < 1 || num_aic > 24) {
        set_err("num_aic must be in [1, 24]");
        return -4;
    }
    int64_t num_m_tiles = (M + 127) / 128;
    int64_t num_n_tiles = (N + 255) / 256;
    if (num_n_tiles > minimax_h3::ascend_a3::mc2::MC2_MAX_NTILES) {
        set_err("Matrix N tile count exceeds MC2 flag buffer capacity");
        return -5;
    }
    static constexpr size_t MC2_COMPACT_SLOT_BYTES = 12ULL * 1024ULL * 1024ULL;
    size_t fixed_slot_bytes = (ctx->gemm_slot_bytes() < MC2_COMPACT_SLOT_BYTES)
                                  ? ctx->gemm_slot_bytes()
                                  : MC2_COMPACT_SLOT_BYTES;
    size_t one_mtile_bytes = 128ULL * static_cast<size_t>(N) * 2ULL;
    int64_t max_grp_for_slot = static_cast<int64_t>(fixed_slot_bytes / one_mtile_bytes);
    if (max_grp_for_slot < 1) max_grp_for_slot = 1;

    int64_t eff_grp_m = (group_m >= 1) ? static_cast<int64_t>(group_m) : 6;
    if (eff_grp_m > max_grp_for_slot) eff_grp_m = max_grp_for_slot;
    int64_t min_grp = (num_m_tiles + minimax_h3::ascend_a3::mc2::MC2_MAX_MTILES - 1) /
                      minimax_h3::ascend_a3::mc2::MC2_MAX_MTILES;
    if (eff_grp_m < min_grp) eff_grp_m = min_grp;
    int64_t num_bands = MC2_COMPUTE_NUM_BANDS(M, num_m_tiles, eff_grp_m);
    int64_t band_rows = eff_grp_m * 128;
    if (band_rows > M) band_rows = M;
    size_t required_band_bytes = static_cast<size_t>(band_rows) * static_cast<size_t>(N) * 2ULL;
    if (required_band_bytes > fixed_slot_bytes) {
        set_err("IPC GEMM ring slot buffer too small for band_rows*N*2 bytes; increase ipc_buf_mb");
        return -6;
    }
    if (ep->mode != MC2_MODE_PURE_AR_RES && ep->out_mod_ptr == 0) {
        set_err("out_mod_ptr required when mode != 2");
        return -7;
    }

    uint64_t band_tag_base = ctx->alloc_gemm_band_tags(static_cast<uint64_t>(num_bands));
    int64_t ring_slot_elems = static_cast<int64_t>(fixed_slot_bytes >> 1);
    launch_mc2_gemm_tp2(
        x_ptr,
        w_ptr,
        ctx->local_own_slot(0),
        ctx->local_gemm_slot(0),
        ctx->peer_gemm_slot(0),
        ctx->local_flag(),
        ctx->peer_flag(),
        M, K, N,
        ring_slot_elems,
        band_tag_base,
        ctx->l2_cache_offset(),
        static_cast<int32_t>(eff_grp_m),
        w_is_nz ? 1 : 0,
        *ep,
        static_cast<uint32_t>(num_aic),
        stream);
    return 0;
}

int32_t validate_and_launch_fc2(
    void* ctx_handle,
    const void* x_ptr,
    const void* w_ptr,
    int64_t M,
    int64_t K,
    int64_t N,
    const Mc2EpilogueParams* ep,
    int32_t num_aic,
    int32_t group_m,
    int32_t w_is_nz,
    void* stream)
{
    if (!ctx_handle || !x_ptr || !w_ptr || !ep) {
        set_err("Invalid null argument in MC2 FC2 launch");
        return -1;
    }
    auto* ctx = static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle);
    if (ctx->is_closed()) {
        set_err("SioIpcContext is closed");
        return -2;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 16) != 0 || (N % 16) != 0 || N > 16320) {
        set_err("Invalid GEMM shape: require M>0 and K,N 16-aligned (N <= 16320)");
        return -3;
    }
    if (w_is_nz && ((N % 256) != 0 || (K % 256) != 0)) {
        set_err("w_is_nz=1 requires N and K to be multiples of 256");
        return -8;
    }
    if (ep->out_hidden_ptr == 0) {
        set_err("ep->out_hidden_ptr must be non-null");
        return -4;
    }
    if (ep->mode != MC2_MODE_PURE_AR_RES && ep->out_mod_ptr == 0) {
        set_err("ep->out_mod_ptr must be non-null for norm+adaln modes");
        return -5;
    }
    if (num_aic <= 0 || num_aic > 24) {
        num_aic = 20;
    }

    int64_t num_m_tiles = (M + 127) / 128;
    int64_t eff_grp_m = (group_m >= 1) ? static_cast<int64_t>(group_m) : 3;
    if (w_is_nz != 0 && M == 16416 && N == 5376 && (K % 512) == 0 && K >= 512 &&
        num_aic == 20 && (group_m <= 0 || group_m == 3 || group_m == 6)) {
        eff_grp_m = 3;
    }
    int64_t min_grp = (num_m_tiles + MC2_MAX_MTILES_C - 1) / MC2_MAX_MTILES_C;
    if (eff_grp_m < min_grp) eff_grp_m = min_grp;

    size_t max_band_bytes = static_cast<size_t>(eff_grp_m) * 128ULL * static_cast<size_t>(N) * 2ULL;
    size_t avail_slot_bytes = ctx->gemm_slot_bytes();
    size_t ring_slot_bytes = (avail_slot_bytes < (24ULL * 1024ULL * 1024ULL))
        ? avail_slot_bytes : (24ULL * 1024ULL * 1024ULL);
    if (max_band_bytes > ring_slot_bytes) {
        set_err("band ring slot overflow: reduce group_m");
        return -6;
    }

    int64_t num_bands = MC2_COMPUTE_NUM_BANDS(M, num_m_tiles, eff_grp_m);
    uint64_t band_tag_base = ctx->alloc_gemm_band_tags(static_cast<uint64_t>(num_bands));
    int64_t ring_slot_elems = static_cast<int64_t>(ring_slot_bytes >> 1);

    launch_fc2_v2_tp2(
        x_ptr,
        w_ptr,
        ctx->local_own_slot(0),
        ctx->local_gemm_slot(0),
        ctx->peer_gemm_slot(0),
        ctx->local_flag(),
        ctx->peer_flag(),
        M, K, N,
        ring_slot_elems,
        band_tag_base,
        ctx->l2_cache_offset(),
        static_cast<int32_t>(eff_grp_m),
        w_is_nz ? 1 : 0,
        *ep,
        static_cast<uint32_t>(num_aic),
        stream);
    return 0;
}

}  // namespace

extern "C" {

const char* minimax_h3_a3_mc2_last_error() {
    return g_last_error.c_str();
}

void* minimax_h3_a3_mc2_ctx_create(
    int32_t rank,
    int32_t world_size,
    int32_t local_device,
    int32_t peer_device,
    const char* session_id,
    int64_t ipc_buf_mb,
    double timeout_sec)
{
    try {
        g_last_error.clear();
        size_t bytes = static_cast<size_t>(ipc_buf_mb) * 1024ULL * 1024ULL;
        std::string sid = session_id ? session_id : "default";
        return new minimax_h3::ascend_a3::mc2::SioIpcContext(
            rank, world_size, local_device, peer_device, sid, bytes, timeout_sec);
    } catch (const std::exception& e) {
        set_err(e.what());
        return nullptr;
    } catch (...) {
        set_err("Unknown C++ exception in minimax_h3_a3_mc2_ctx_create");
        return nullptr;
    }
}

void minimax_h3_a3_mc2_ctx_close(void* ctx_handle, int32_t sync_device) {
    if (!ctx_handle) return;
    try {
        static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle)->close(sync_device != 0);
    } catch (...) {
    }
}

void minimax_h3_a3_mc2_ctx_destroy(void* ctx_handle) {
    if (!ctx_handle) return;
    try {
        delete static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle);
    } catch (...) {
    }
}

struct MinimaxH3Mc2CtxInfo {
    int32_t is_closed;
    int32_t is_sio;
    int32_t rank;
    int32_t world_size;
    int32_t local_device;
    int32_t peer_device;
    int32_t local_phy_id;
    int32_t peer_phy_id;
};

int32_t minimax_h3_a3_mc2_ctx_get_info(void* ctx_handle, MinimaxH3Mc2CtxInfo* out) {
    if (!ctx_handle || !out) return -1;
    auto* ctx = static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle);
    out->is_closed    = ctx->is_closed() ? 1 : 0;
    out->is_sio       = ctx->is_sio() ? 1 : 0;
    out->rank         = ctx->rank();
    out->world_size   = ctx->world_size();
    out->local_device = ctx->local_device();
    out->peer_device  = ctx->peer_device();
    out->local_phy_id = ctx->local_phy_id();
    out->peer_phy_id  = ctx->peer_phy_id();
    return 0;
}

int32_t minimax_h3_a3_outproj_mc2_tp2(
    void* ctx_handle,
    const void* x_ptr,
    const void* w_ptr,
    int64_t M,
    int64_t K,
    int64_t N,
    const Mc2EpilogueParams* ep,
    int32_t num_aic,
    int32_t group_m,
    int32_t w_is_nz,
    void* stream)
{
    return validate_and_launch_outproj(ctx_handle, x_ptr, w_ptr, M, K, N, ep, num_aic, group_m, w_is_nz, stream);
}

int32_t minimax_h3_a3_fc2_mc2_tp2(
    void* ctx_handle,
    const void* x_ptr,
    const void* w_ptr,
    int64_t M,
    int64_t K,
    int64_t N,
    const Mc2EpilogueParams* ep,
    int32_t num_aic,
    int32_t group_m,
    int32_t w_is_nz,
    void* stream)
{
    return validate_and_launch_fc2(ctx_handle, x_ptr, w_ptr, M, K, N, ep, num_aic, group_m, w_is_nz, stream);
}

int32_t minimax_h3_a3_p2p_reduce_add_rms_tp2(
    void* ctx_handle,
    const void* local_x_ptr,
    int64_t M,
    int64_t D,
    const Mc2EpilogueParams* ep,
    int32_t num_aiv,
    void* stream)
{
    if (!ctx_handle || !local_x_ptr || !ep || !ep->out_hidden_ptr) {
        set_err("Invalid null pointer argument to minimax_h3_a3_p2p_reduce_add_rms_tp2");
        return -1;
    }
    auto* ctx = static_cast<minimax_h3::ascend_a3::mc2::SioIpcContext*>(ctx_handle);
    if (ctx->is_closed()) {
        set_err("SioIpcContext is closed");
        return -2;
    }
    if (M <= 0 || D <= 0 || (D % 16) != 0 || D > 16320) {
        set_err("Invalid shape: M > 0 and D must be multiple of 16 (<= 16320)");
        return -3;
    }
    if (num_aiv < 1 || num_aiv > 48) {
        set_err("num_aiv must be in [1, 48]");
        return -4;
    }
    if (ep->mode != MC2_MODE_PURE_AR_RES && ep->out_mod_ptr == 0) {
        set_err("out_mod_ptr required when mode != 2");
        return -5;
    }

    int64_t row_bytes = D * 2;
    int64_t half_buf_bytes = static_cast<int64_t>(ctx->p2p_data_bytes() >> 1);
    int64_t slice_rows = half_buf_bytes / row_bytes;
    if (slice_rows < num_aiv) slice_rows = num_aiv;
    int64_t num_slices = (M + slice_rows - 1) / slice_rows;
    uint64_t seq_base = ctx->alloc_p2p_seq(static_cast<uint64_t>(num_slices));

    launch_p2p_reduce_add_rms_tp2(
        local_x_ptr,
        ctx->local_p2p_data(),
        ctx->peer_p2p_data(),
        ctx->local_flag(),
        ctx->peer_flag(),
        M, D,
        static_cast<int64_t>(ctx->p2p_data_bytes()),
        seq_base,
        *ep,
        static_cast<uint32_t>(num_aiv),
        stream);
    return 0;
}

}  // extern "C"
