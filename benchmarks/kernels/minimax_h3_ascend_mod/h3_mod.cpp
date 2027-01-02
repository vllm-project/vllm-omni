// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
//
// RMSNorm + indexed AdaLN modulation kernel for MiniMax-H3-Image DiT on Ascend A3.
//
// The historical overlay Triton kernel re-reads shift[idx[t]] and scale[idx[t]] from global
// memory once per token row. At M=3, H=5376 (bf16), those tables are only 32 KB each
// (63 KB total), so this kernel loads them into 192 KB UB once per vector core and
// streams x/y in double-buffered whole rows (10752 B = 21 x 512 B, naturally aligned).
//
// Arithmetic follows _rms_norm_indexed_scale_shift_impl, including two
// intermediate roundings back to bf16, while using exact Sqrt + Div instead of
// approximate hardware Rsqrt (~1.9e-3 relative error):
//   n = bf16( fp32(w) * (fp32(x) / sqrt(mean(fp32(x)^2) + eps)) )
//   y = bf16( fp32(n) * (1 + fp32(scale[i])) + fp32(shift[i]) )
#include "kernel_operator.h"

constexpr int32_t MAX_H = 5376;        // one DiT hidden row, bf16 -> 10752 B (21 x 512)
constexpr int32_t MAX_M = 3;           // DiT uses three modulation rows
constexpr int32_t IDX_CHUNK = 512;     // rows whose indices are pulled into UB per batch

class KernelRmsNormIndexed {
public:
    __aicore__ inline KernelRmsNormIndexed() {}

    __aicore__ inline void Init(GM_ADDR out, GM_ADDR x, GM_ADDR weight, GM_ADDR shift,
                                GM_ADDR scale, GM_ADDR indices, uint32_t rowBegin,
                                uint32_t rowCount, uint32_t h, uint32_t m, uint64_t indicesNumel, float eps, float invH)
    {
        h_ = h;
        m_ = m;
        eps_ = eps;
        invH_ = invH;
        rowCount_ = rowCount;
        gx_.SetGlobalBuffer((__gm__ bfloat16_t *)x + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gy_.SetGlobalBuffer((__gm__ bfloat16_t *)out + (uint64_t)rowBegin * h, (uint64_t)rowCount * h);
        gw_.SetGlobalBuffer((__gm__ bfloat16_t *)weight, h);
        gsh_.SetGlobalBuffer((__gm__ bfloat16_t *)shift, (uint64_t)m * h);
        gsc_.SetGlobalBuffer((__gm__ bfloat16_t *)scale, (uint64_t)m * h);
        // int64 indices read as int32 pairs; values are small (< MAX_M) so the low word suffices.
        // Start from tensor base because DataCopy requires a 32-byte aligned source address.
        gidx_.SetGlobalBuffer((__gm__ int32_t *)indices, indicesNumel * 2);
        rowBegin_ = rowBegin;

        pipe_.InitBuffer(qx_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(qy_, 2, MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bTab_, MAX_M * 2 * MAX_H * sizeof(bfloat16_t));
        pipe_.InitBuffer(bW_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bA_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bB_, MAX_H * sizeof(float));
        pipe_.InitBuffer(bRed_, 2048 * sizeof(float));
        pipe_.InitBuffer(bIdx_, (IDX_CHUNK * 2 + 16) * sizeof(int32_t));

        tab_ = bTab_.Get<bfloat16_t>();
        AscendC::DataCopy(tab_, gsh_, m_ * h_);                      // [0, M*H)      shift
        AscendC::DataCopy(tab_[MAX_M * MAX_H], gsc_, m_ * h_);       // [M*H, 2M*H)   scale
        wF_ = bW_.Get<float>();
        wB_ = bW_.Get<bfloat16_t>();
        fa_ = bA_.Get<float>();
        fb_ = bB_.Get<float>();
        red_ = bRed_.Get<float>();
        idxL_ = bIdx_.Get<int32_t>();
    }

    __aicore__ inline void Process()
    {
        // Make resident modulation tables filled on MTE2 visible to vector reads below.
        AscendC::PipeBarrier<PIPE_ALL>();
        {
            // Keep one fp32 copy of weight in UB instead of casting 5376 lanes per row.
            AscendC::LocalTensor<bfloat16_t> wb = qx_.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(wb, gw_, h_);
            qx_.EnQue(wb);
            wb = qx_.DeQue<bfloat16_t>();
            AscendC::Cast(wF_, wb, AscendC::RoundMode::CAST_NONE, h_);
#ifdef H3_CAST_WEIGHT
            AscendC::DataCopy(wB_, wb, h_);
#endif
            qx_.FreeTensor(wb);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t base = 0; base < rowCount_; base += IDX_CHUNK) {
            uint32_t n = (rowCount_ - base) < IDX_CHUNK ? (rowCount_ - base) : IDX_CHUNK;
            // Align the copy start down to 32 bytes (8 int32s) and skip the lead-in.
            uint64_t want = (uint64_t)(rowBegin_ + base) * 2;
            uint64_t from = want / 8 * 8;
            uint32_t lead = (uint32_t)(want - from);
            AscendC::DataCopy(idxL_, gidx_[from], (lead + n * 2 + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < n; ++r) {
                Row(base + r, (uint32_t)idxL_.GetValue(lead + r * 2));
            }
        }
    }

private:
    __aicore__ inline void Row(uint32_t row, uint32_t sel)
    {
        AscendC::LocalTensor<bfloat16_t> xl = qx_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xl, gx_[(uint64_t)row * h_], h_);
        qx_.EnQue(xl);
        xl = qx_.DeQue<bfloat16_t>();

        AscendC::Cast(fa_, xl, AscendC::RoundMode::CAST_NONE, h_);   // fa = fp32(x)
        AscendC::Mul(fb_, fa_, fa_, h_);                             // fb = x^2
        AscendC::ReduceSum<float>(red_, fb_, red_[1024], h_);
#ifdef H3_SCALAR_MEAN
        AscendC::PipeBarrier<PIPE_ALL>();
        float mean = red_.GetValue(0) * invH_ + eps_;
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate(red_, mean, 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Sqrt(red_, red_, 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        float inv = 1.0f / red_.GetValue(0);
#else
        // Experimental vector-pipe mean path (kept for reproducibility; disabled by default
        // in build.sh because V<->S synchronization showed numerical drift on CANN 9.2.1).
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Muls(red_, red_, invH_, 8);
        AscendC::Adds(red_, red_, eps_, 8);
        AscendC::Sqrt(red_, red_, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVT_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVT_);
        float inv = 1.0f / red_.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVT2_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVT2_);
#endif

        AscendC::Muls(fa_, fa_, inv, h_);
#ifdef H3_CAST_WEIGHT
        AscendC::Cast(fb_, wB_, AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Mul(fa_, fa_, fb_, h_);
#else
        AscendC::Mul(fa_, fa_, wF_, h_);
#endif

        AscendC::LocalTensor<bfloat16_t> yl = qy_.AllocTensor<bfloat16_t>();
        AscendC::Cast(yl, fa_, AscendC::RoundMode::CAST_RINT, h_);   // BF16 norm-intermediate rounding
        qx_.FreeTensor(xl);
        AscendC::Cast(fa_, yl, AscendC::RoundMode::CAST_NONE, h_);

        AscendC::Cast(fb_, tab_[MAX_M * MAX_H + sel * h_], AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Adds(fb_, fb_, 1.0f, h_);
        AscendC::Mul(fa_, fa_, fb_, h_);
        AscendC::Cast(fb_, tab_[sel * h_], AscendC::RoundMode::CAST_NONE, h_);
        AscendC::Add(fa_, fa_, fb_, h_);
        AscendC::Cast(yl, fa_, AscendC::RoundMode::CAST_RINT, h_);   // BF16 output rounding

        qy_.EnQue<bfloat16_t>(yl);
        yl = qy_.DeQue<bfloat16_t>();
        AscendC::DataCopy(gy_[(uint64_t)row * h_], yl, h_);
        qy_.FreeTensor(yl);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qx_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qy_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bTab_, bW_, bA_, bB_, bRed_, bIdx_;
    AscendC::LocalTensor<bfloat16_t> tab_;
    AscendC::LocalTensor<float> fa_, fb_, red_, wF_;
    AscendC::LocalTensor<bfloat16_t> wB_;
    static constexpr AscendC::TEventID EVT_ = EVENT_ID2;
    static constexpr AscendC::TEventID EVT2_ = EVENT_ID3;
    AscendC::LocalTensor<int32_t> idxL_;
    AscendC::GlobalTensor<bfloat16_t> gx_, gy_, gw_, gsh_, gsc_;
    AscendC::GlobalTensor<int32_t> gidx_;
    uint32_t h_, m_, rowCount_, rowBegin_;
    float eps_, invH_;
};

extern "C" __global__ __aicore__ void rms_norm_indexed(GM_ADDR out, GM_ADDR x, GM_ADDR weight,
                                                       GM_ADDR shift, GM_ADDR scale, GM_ADDR indices,
                                                       uint32_t rows, uint32_t h, uint32_t m, uint64_t indicesNumel, float eps, float invH)
{
    if (h != MAX_H || m != MAX_M || indicesNumel < ((uint64_t)rows + 3) / 4 * 4) {
        return;
    }
    uint32_t cores = AscendC::GetBlockNum();
    uint32_t id = AscendC::GetBlockIdx();
    uint32_t base = rows / cores;
    uint32_t rem = rows % cores;
    uint32_t begin = id < rem ? id * (base + 1) : rem * (base + 1) + (id - rem) * base;
    uint32_t count = id < rem ? base + 1 : base;
    if (count == 0) {
        return;
    }
    KernelRmsNormIndexed op;
    op.Init(out, x, weight, shift, scale, indices, begin, count, h, m, indicesNumel, eps, invH);
    op.Process();
}

// Contract: fixed H/M, non-null aligned buffers; each index must be in [0, M).
// indicesNumel describes the allocated int64 elements, padded to a multiple of 4.
extern "C" int32_t rms_norm_indexed_checked_launch(uint32_t blockDim, void *stream, void *out, void *x,
                                        void *weight, void *shift, void *scale, void *indices,
                                        uint32_t rows, uint32_t h, uint32_t m, uint64_t indicesNumel, float eps, float invH)
{
    if (h != MAX_H || m != MAX_M || (blockDim != 40 && blockDim != 48) || rows == 0 ||
        indicesNumel < ((uint64_t)rows + 3) / 4 * 4 || indicesNumel % 4 != 0 ||
        !out || !x || !weight || !shift || !scale || !indices) {
        return -1;
    }
    rms_norm_indexed<<<blockDim, nullptr, stream>>>((GM_ADDR)out, (GM_ADDR)x, (GM_ADDR)weight,
                                                    (GM_ADDR)shift, (GM_ADDR)scale, (GM_ADDR)indices,
                                                    rows, h, m, indicesNumel, eps, invH);
    return 0;
}
