# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(qwen21_block LANGUAGES ASC CXX)
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../../platforms/npu/megakernel/cmake/catlass.cmake")
omni_catlass_library(qwen21_block block.cpp ATTENTION)
