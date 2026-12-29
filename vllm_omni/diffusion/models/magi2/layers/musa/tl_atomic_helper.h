// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

__device__ __forceinline__ int magi2_tl_atomic_add_i32(int *base, int offset, int val) {
  return atomicAdd(base + offset, val);
}

__device__ __forceinline__ uint64_t magi2_tl_pack_f32_idx(float val, int idx, int max_idx) {
  uint32_t fbits = *reinterpret_cast<const uint32_t *>(&val);
  uint32_t ord = (fbits & 0x80000000u) ? (~fbits) : (fbits | 0x80000000u);
  uint32_t inv_idx = static_cast<uint32_t>(max_idx - idx);
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_idx);
}

__device__ __forceinline__ int magi2_tl_unpack_idx(uint64_t key, int max_idx) {
  return max_idx - static_cast<int>(key & 0xFFFFFFFFull);
}

__device__ __forceinline__ uint64_t magi2_tl_warp_argmax_key(uint64_t key) {
  for (int mask = 16; mask >= 1; mask >>= 1) {
    int hi = static_cast<int>(static_cast<uint32_t>(key >> 32));
    int lo = static_cast<int>(static_cast<uint32_t>(key & 0xFFFFFFFFull));
    uint32_t o_hi = static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFu, hi, mask, 32));
    uint32_t o_lo = static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFu, lo, mask, 32));
    uint64_t other = (static_cast<uint64_t>(o_hi) << 32) | static_cast<uint64_t>(o_lo);
    if (other > key) {
      key = other;
    }
  }
  return key;
}
