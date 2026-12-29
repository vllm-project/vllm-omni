// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#if CATLASS_ARCH == 2201
#include "atlas_a2/policy.hpp"
namespace omni::npu {
using CurrentArch = AtlasA2Policy;
}
#else
#error "Missing MonoKernel policy for CATLASS_ARCH"
#endif
