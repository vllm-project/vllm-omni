# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(omni_linear LANGUAGES ASC CXX)
include(cmake/catlass.cmake)
omni_catlass_library(omni_linear linear.cpp)
