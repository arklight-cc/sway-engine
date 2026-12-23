cmake_minimum_required(VERSION 3.20)
project(omni_ggml CXX)
# Links against a prebuilt ggml (scripts/build_ggml.bat all). ggml/build.bat gives the paths:
#   -DGGML_SRC=<ggml v1.3.0 source> -DGGML_BUILD=<its build folder>
set(CMAKE_CXX_STANDARD 17)
add_executable(omni_ggml omni_ggml.cpp)
target_include_directories(omni_ggml PRIVATE ${GGML_SRC}/include)
target_link_libraries(omni_ggml PRIVATE
    ${GGML_BUILD}/src/Release/ggml.lib ${GGML_BUILD}/src/Release/ggml-base.lib ${GGML_BUILD}/src/Release/ggml-cpu.lib)
# the same model as a C API for the Rust engine (rust/sway_engine)
add_library(omni_lib SHARED omni_ggml.cpp)
target_compile_definitions(omni_lib PRIVATE OMNI_LIB)
target_include_directories(omni_lib PRIVATE ${GGML_SRC}/include)
target_link_libraries(omni_lib PRIVATE
    ${GGML_BUILD}/src/Release/ggml.lib ${GGML_BUILD}/src/Release/ggml-base.lib ${GGML_BUILD}/src/Release/ggml-cpu.lib)
