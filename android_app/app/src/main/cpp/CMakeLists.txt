cmake_minimum_required(VERSION 3.22.1)
project(plamo3_nano_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Extreme size & speed optimization for Nothing Phone (2) (Snapdragon 8+ Gen 1: ARMv9 dotprod + fp16)
add_library(plamo3_nano SHARED
    plamo3_jni.cpp
    ../../../../../engine/plamo3_nano.cpp
    ../../../../../engine/plamo3_convert.cpp
)

target_include_directories(plamo3_nano PRIVATE
    ../../../../../engine
)

target_compile_options(plamo3_nano PRIVATE
    -O3
    -flto
    -fno-exceptions
    -fno-rtti
    -fno-math-errno
    -ffp-contract=fast
    -ffunction-sections
    -fdata-sections
    $<$<STREQUAL:${ANDROID_ABI},arm64-v8a>:-march=armv8.2-a+dotprod+fp16>
)

target_link_options(plamo3_nano PRIVATE
    -flto
    -Wl,--gc-sections
    -Wl,--strip-all
)

find_library(log-lib log)
target_link_libraries(plamo3_nano ${log-lib} m)
