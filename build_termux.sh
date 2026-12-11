#!/usr/bin/env bash
# One-command build for Nothing Phone (2) (Termux ARM64) or Linux x86_64
set -euo pipefail
cd "$(dirname "$0")"

ARCH=$(uname -m)
CXX=${CXX:-clang++}
command -v "$CXX" >/dev/null 2>&1 || CXX=g++

COMMON_FLAGS="-O3 -flto -fno-exceptions -fno-rtti -fno-math-errno -ffp-contract=fast -ffunction-sections -fdata-sections -Wl,--gc-sections -std=c++17"

if [ "$ARCH" = "aarch64" ]; then
    echo "[build] Target: ARM64 (Nothing Phone 2 / Snapdragon 8+ Gen 1: dotprod + fp16)"
    ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16"
else
    echo "[build] Target: $ARCH (native SIMD)"
    ARCH_FLAGS="-march=native"
fi

$CXX $COMMON_FLAGS $ARCH_FLAGS -DPLAMO3_MAIN engine/plamo3_nano.cpp -o plamo3-nano -lpthread -lm
strip -s plamo3-nano || true

$CXX $COMMON_FLAGS $ARCH_FLAGS -shared -fPIC engine/plamo3_nano.cpp -o libplamo3_nano.so -lpthread -lm
strip -s libplamo3_nano.so || true

ls -lh plamo3-nano libplamo3_nano.so
echo "[build] Done! Run: python3 webui/plamo3_webui.py --model <path/to/model.p3q>"
