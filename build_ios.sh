#!/usr/bin/env bash
# Build iOS Plamo3Nano (.ipa) on macOS with Xcode 15+ and xcodegen.
# Usage:
#   ./build_ios.sh                 # Unsigned .ipa (for AltStore / Sideloadly / TrollStore)
#   ./build_ios.sh --team-id XXXX  # Signed .ipa with Apple Developer Team ID
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[ERROR] iOS .ipa compilation requires macOS with Xcode (iPhoneOS SDK)."
  echo "        Use macOS locally with ./build_ios.sh, or push to GitHub to run .github/workflows/build_ios.yml (macos-14)."
  exit 1
fi

TEAM_ID=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --team-id) TEAM_ID="$2"; shift 2 ;;
    --team-id=*) TEAM_ID="${1#*=}"; shift ;;
    *) shift ;;
  esac
done

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "[INFO] Installing xcodegen via Homebrew..."
  brew install xcodegen
fi

pushd ios_app >/dev/null
xcodegen generate

BUILD_DIR="$(pwd)/build_ios"
rm -rf "$BUILD_DIR"

if [[ -n "$TEAM_ID" ]]; then
  xcodebuild -project Plamo3Nano.xcodeproj -scheme Plamo3Nano \
    -configuration Release -sdk iphoneos -arch arm64 \
    DEVELOPMENT_TEAM="$TEAM_ID" \
    -derivedDataPath "$BUILD_DIR" build
else
  xcodebuild -project Plamo3Nano.xcodeproj -scheme Plamo3Nano \
    -configuration Release -sdk iphoneos -arch arm64 \
    CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" \
    -derivedDataPath "$BUILD_DIR" build
fi

APP_PATH="$BUILD_DIR/Build/Products/Release-iphoneos/Plamo3Nano.app"
rm -rf "$BUILD_DIR/Payload"
mkdir -p "$BUILD_DIR/Payload"
cp -R "$APP_PATH" "$BUILD_DIR/Payload/"
(cd "$BUILD_DIR" && zip -qry "../Plamo3Nano-ios-arm64.ipa" Payload)
popd >/dev/null

mv ios_app/Plamo3Nano-ios-arm64.ipa ./Plamo3Nano-ios-arm64.ipa
ls -lh Plamo3Nano-ios-arm64.ipa
