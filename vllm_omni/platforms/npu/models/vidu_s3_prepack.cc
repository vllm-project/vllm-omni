// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#include <cstdint>
#include <cstddef>

extern "C" void pack_g16(const std::uint8_t* source, std::uint32_t* target,
                         std::size_t leading, std::size_t channels, std::size_t packed_k) {
    std::uint32_t low_code[8][256];
    std::uint32_t high_code[8][256];
    for (unsigned lane = 0; lane < 8; ++lane) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            const auto encode = [](unsigned nibble) {
                return nibble < 8 ? nibble : (0U - (nibble & 7U)) & 15U;
            };
            low_code[lane][byte] = encode(byte & 15U) << (4 * lane);
            high_code[lane][byte] = encode(byte >> 4) << (4 * lane);
        }
    }
    const std::size_t blocks = packed_k / 64;
    const std::size_t n8 = channels / 8;
    #pragma omp parallel for schedule(static)
    for (std::size_t tile = 0; tile < leading * blocks; ++tile) {
        const auto* input = source + (tile / blocks) * channels * packed_k + (tile % blocks) * 64;
        auto* first = target + tile * 128 * n8;
        auto* second = first + 64 * n8;
        for (std::size_t g0 = 0; g0 < n8; g0 += 8) {
            const auto end = g0 + 8 < n8 ? g0 + 8 : n8;
            for (unsigned k = 0; k < 64; ++k) {
                for (std::size_t g = g0; g < end; ++g) {
                    const auto* column = input + (g * 8) * packed_k + k;
                    std::uint32_t low = 0;
                    std::uint32_t high = 0;
                    for (unsigned lane = 0; lane < 8; ++lane) {
                        const unsigned code = column[lane * packed_k];
                        low |= low_code[lane][code];
                        high |= high_code[lane][code];
                    }
                    first[k * n8 + g] = low;
                    second[k * n8 + g] = high;
                }
            }
        }
    }
}

extern "C" unsigned max_scale(const std::uint8_t* scales, std::size_t count) {
    unsigned largest = 0;
    #pragma omp parallel for reduction(max:largest)
    for (std::size_t idx = 0; idx < count; ++idx) {
        if (scales[idx] > largest) {
            largest = scales[idx];
        }
    }
    return largest;
}
