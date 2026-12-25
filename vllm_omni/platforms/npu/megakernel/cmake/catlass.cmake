# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set(CATLASS_ROOT "" CACHE PATH "CATLASS checkout")
if(NOT EXISTS "${CATLASS_ROOT}/include/catlass/catlass.hpp")
    message(FATAL_ERROR "Point CATLASS_ROOT at CATLASS 41bf90da655bba3c66d0acd7e00abe33960ecfd6")
endif()
set(OMNI_CATLASS_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/../include")

function(omni_catlass_library target source)
    set_source_files_properties(${source} PROPERTIES LANGUAGE ASC)
    add_library(${target} SHARED ${source})
    target_include_directories(${target} PRIVATE "${OMNI_CATLASS_INCLUDE}" "${CATLASS_ROOT}/include")
    if("ATTENTION" IN_LIST ARGN)
        set(fai "${CATLASS_ROOT}/examples/23_flash_attention_infer")
        if(NOT EXISTS "${fai}/fai_kernel.cpp")
            message(FATAL_ERROR "CATLASS example 23 is required for BF16 attention")
        endif()
        target_include_directories(${target} PRIVATE "${fai}")
    endif()
    target_compile_definitions(${target} PRIVATE CATLASS_ARCH=2201 K_MAX_SHAPE_DIM=0)
    target_compile_options(${target} PRIVATE --npu-arch=dav-2201 -O2 -std=c++17
        -Wno-ignored-attributes -Wno-unused-value -Wno-macro-redefined
        "SHELL:-mllvm -cce-aicore-record-overflow=true"
        "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false")
    target_link_directories(${target} PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
    target_link_libraries(${target} PRIVATE ascendc_runtime runtime ascendcl tiling_api platform)
endfunction()
