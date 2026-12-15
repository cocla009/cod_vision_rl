cmake_minimum_required(VERSION 3.18)
project(rm_rl_auto_aim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
find_package(OpenVINO QUIET COMPONENTS Runtime)

add_executable(rm_rl_aim
    src/main.cpp
    src/rl_policy.cpp
)

target_include_directories(rm_rl_aim PRIVATE include)
target_compile_options(rm_rl_aim PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(rm_rl_aim PRIVATE Threads::Threads)

if(OpenVINO_FOUND)
    message(STATUS "OpenVINO Runtime FOUND — enabling full P-core OpenVINO C++ inference")
    target_compile_definitions(rm_rl_aim PRIVATE USE_OPENVINO)
    target_link_libraries(rm_rl_aim PRIVATE openvino::runtime)
else()
    message(STATUS "OpenVINO Runtime NOT found — building with dry-run mock inference stub")
endif()
