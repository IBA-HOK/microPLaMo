#!/usr/bin/env bash
# Unified cross-platform build script with --target-device selection.
# Usage:
#   ./build.sh --target-device=nothing2   # Android arm64 APK optimized for Nothing Phone (2) (Snapdragon 8+ Gen 1)
#   ./build.sh --target-device=android    # Generic Android arm64 APK (dynamic P-core + i8mm fallback)
#   ./build.sh --target-device=iphone     # iOS arm64 IPA optimized for Apple Silicon (requires macOS/Xcode)
#   ./build.sh --target-device=desktop    # Native desktop CLI (x86_64 AVX512/AVX2 or ARM64 NEON + scalar fallback)
set -euo pipefail
cd "$(dirname "$0")"

TARGET_DEVICE="nothing2"
for arg in "$@"; do
  case "$arg" in
    --target-device=*) TARGET_DEVICE="${arg#*=}" ;;
    --target-device)   shift; TARGET_DEVICE="${1:-nothing2}" ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
  esac
done

echo "[plamo3_nano] Building for --target-device=${TARGET_DEVICE}"

case "$TARGET_DEVICE" in
  nothing2|android-nothing2|np2)
    PLAMO3_TARGET_DEVICE_DEF=1 ./build_apk.sh
    ;;
  android|android-generic)
    PLAMO3_TARGET_DEVICE_DEF=2 ./build_apk.sh
    ;;
  iphone|ios|apple)
    ./build_ios.sh
    ;;
  desktop|x86|mac|linux)
    EXTRA_FLAGS="-march=native"
    EXTRA_LIBS="-lm"
    if [[ "$(uname -s)" == "Darwin" ]]; then
      EXTRA_FLAGS="-DPLAMO3_USE_ACCELERATE=1"
      EXTRA_LIBS="-framework Accelerate -lm"
    fi
    g++ -std=c++17 -O3 $EXTRA_FLAGS -pthread -DPLAMO3_MAIN -DPLAMO3_TARGET_DEVICE=4 \
      engine/plamo3_nano.cpp -o plamo3_nano $EXTRA_LIBS
    ./plamo3_nano --show-profile
    ;;
  *)
    echo "Unknown --target-device: $TARGET_DEVICE (expected: nothing2 | android | iphone | desktop)"
    exit 1
    ;;
esac
