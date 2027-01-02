// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#if CATLASS_ARCH == 2201
#include "monokernel/arch/atlas_a2/attention.hpp"
#else
#error "Missing MonoKernel attention implementation for CATLASS_ARCH"
#endif
