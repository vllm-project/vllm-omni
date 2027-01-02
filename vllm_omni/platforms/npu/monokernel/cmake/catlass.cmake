# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set(CATLASS_ROOT "" CACHE PATH "CATLASS checkout")
if(NOT EXISTS "${CATLASS_ROOT}/include/catlass/catlass.hpp")
    message(FATAL_ERROR "Set CATLASS_ROOT to a CATLASS source directory containing include/catlass/catlass.hpp")
endif()
set(OMNI_CATLASS_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/../include")
if(NOT CATLASS_ARCH MATCHES "^[0-9]+$" OR NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/../arch/${CATLASS_ARCH}.cmake")
    message(FATAL_ERROR "Unsupported MonoKernel architecture '${CATLASS_ARCH}'")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../arch/${CATLASS_ARCH}.cmake")

function(omni_catlass_library target source)
    set_source_files_properties(${source} PROPERTIES LANGUAGE ASC)
    add_library(${target} SHARED ${source})
    target_include_directories(${target} PRIVATE "${OMNI_CATLASS_INCLUDE}" "${CATLASS_ROOT}/include")
    target_compile_definitions(${target} PRIVATE CATLASS_ARCH=${CATLASS_ARCH} K_MAX_SHAPE_DIM=0
        OMNI_MONOKERNEL_SOURCE_ID="${OMNI_MONOKERNEL_SOURCE_ID}")
    target_compile_options(${target} PRIVATE --npu-arch=dav-${CATLASS_ARCH} -O2 -std=c++17
        -Wno-ignored-attributes -Wno-unused-value -Wno-macro-redefined
        ${OMNI_ARCH_OPTIONS})
    target_link_directories(${target} PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
    target_link_libraries(${target} PRIVATE ascendc_runtime runtime ascendcl tiling_api platform)
endfunction()
