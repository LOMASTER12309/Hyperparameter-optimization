cmake_minimum_required(VERSION 3.16)

project(hpo_core
    VERSION 0.1.0
    DESCRIPTION "Header-only core for mixed hyperparameter optimization"
    LANGUAGES CXX
)

# -----------------------------
# Global C++ settings
# -----------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# -----------------------------
# Library target (header-only)
# -----------------------------
add_library(hpo_core INTERFACE)

target_include_directories(hpo_core
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(hpo_core
    INTERFACE
        cxx_std_20
)

# -----------------------------
# Example / test executable
# -----------------------------
add_executable(hpo_test
    src/main.cpp
)

target_link_libraries(hpo_test
    PRIVATE
        hpo_core
)

# -----------------------------
# Warnings (optional but recommended)
# -----------------------------
if (MSVC)
    target_compile_options(hpo_test PRIVATE /W4)
else()
    target_compile_options(hpo_test PRIVATE -Wall -Wextra -Wpedantic)
endif()

# -----------------------------
# EvolutionStrategy demos
# -----------------------------
add_executable(es_demo
    test/es_demo.cpp
)

target_link_libraries(es_demo
    PRIVATE
        hpo_core
)

add_executable(es_grid
    test/es_grid.cpp
)

target_link_libraries(es_grid
    PRIVATE
        hpo_core
)

add_executable(es_bench
    test/es_bench.cpp
)

target_link_libraries(es_bench
    PRIVATE
        hpo_core
)

if (MSVC)
    target_compile_options(es_demo PRIVATE /W4)
    target_compile_options(es_grid PRIVATE /W4)
    target_compile_options(es_bench PRIVATE /W4)
else()
    target_compile_options(es_demo PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(es_grid PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(es_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

# -----------------------------
# Build type default
# -----------------------------
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# -----------------------------
# Runtime checks
# -----------------------------
include(CTest)

if (BUILD_TESTING)
    add_test(NAME hpo_test COMMAND hpo_test)
    add_test(NAME es_demo COMMAND es_demo)
    add_test(NAME es_grid COMMAND es_grid)
    add_test(NAME es_bench COMMAND es_bench)
endif()
