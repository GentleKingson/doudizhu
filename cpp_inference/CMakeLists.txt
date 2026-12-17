cmake_minimum_required(VERSION 3.18)
project(ddz_ggml_inference LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Configure ggml as a minimal static backend library (CPU default; CUDA/Metal/Vulkan toggleable)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/ggml ${CMAKE_BINARY_DIR}/ggml)

add_library(ddz_ggml_core STATIC
    src/gguf_loader.cpp
    src/transformer_block.cpp
    src/marvel_runner.cpp
    src/yomi_runner.cpp
    src/critic_runner.cpp
    src/policy_control.cpp
    src/c_api.cpp
)

target_include_directories(ddz_ggml_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../nanopokerlib/cpp
)

target_link_libraries(ddz_ggml_core
    PUBLIC
        ggml
        ggml-base
        ggml-cpu
)

target_compile_options(ddz_ggml_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

# Pure C11 ABI smoke test executable (links ONLY libddz_ggml_core.a — zero Python)
add_executable(test_c_api tests/test_c_api.c)
target_link_libraries(test_c_api PRIVATE ddz_ggml_core m)
target_compile_options(test_c_api PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang>:-std=c11 -O2 -Wall -Wextra>
)

# Optional thin pybind11 wrapper for direct parity testing & Python arena benchmarks
option(DDZ_BUILD_PYTHON "Build thin pybind11 wrapper module ddz_ggml" ON)
if(DDZ_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_RES
    )
    if(PYBIND11_RES EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(ddz_ggml src/pybind_module.cpp)
    target_link_libraries(ddz_ggml PRIVATE ddz_ggml_core)
    target_compile_options(ddz_ggml PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wno-unused-parameter>
    )
endif()
