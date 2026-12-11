#!/usr/bin/env bash
# Direct CLI APK build script (requires ANDROID_HOME with platforms;android-35, build-tools;35.0.0, ndk;27.x)
set -euo pipefail
cd "$(dirname "$0")"

SDK=${ANDROID_HOME:-/tmp/android_sdk}
BT=$SDK/build-tools/35.0.0
ANDROID_JAR=$SDK/platforms/android-35/android.jar
NDK_DIR=$(ls -d "$SDK"/ndk/* | head -n 1)
CLANGXX=$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++

WORK=/tmp/plamo3_apk_work
rm -rf "$WORK"
mkdir -p "$WORK/res_flat" "$WORK/obj" "$WORK/gen" "$WORK/apk_stage/lib/arm64-v8a"

"$CLANGXX" -std=c++17 -O3 -flto -fno-exceptions -fno-rtti -fno-math-errno -ffp-contract=fast \
  -march=armv8.2-a+dotprod+fp16 -DPLAMO3_TARGET_DEVICE=${PLAMO3_TARGET_DEVICE_DEF:-1} \
  -ffunction-sections -fdata-sections \
  -Iengine -shared -fPIC -static-libstdc++ \
  android_app/app/src/main/cpp/plamo3_jni.cpp \
  engine/plamo3_nano.cpp \
  engine/plamo3_convert.cpp \
  -Wl,--gc-sections -Wl,--strip-all -Wl,-z,max-page-size=16384 \
  -llog -lm \
  -o "$WORK/apk_stage/lib/arm64-v8a/libplamo3_nano.so"

"$BT/aapt2" compile -o "$WORK/res_flat" android_app/app/src/main/res/layout/activity_main.xml
"$BT/aapt2" link -o "$WORK/base.apk" -I "$ANDROID_JAR" \
  --manifest android_app/app/src/main/AndroidManifest.xml \
  --java "$WORK/gen" "$WORK/res_flat/"*.flat

javac --release 11 -cp "$ANDROID_JAR" -d "$WORK/obj" \
  "$WORK/gen/dev/plamo3nano/R.java" \
  android_app/app/src/main/java/dev/plamo3nano/Plamo3Native.java \
  android_app/app/src/main/java/dev/plamo3nano/Plamo3PdfExtractor.java \
  android_app/app/src/main/java/dev/plamo3nano/Plamo3Glossary.java \
  android_app/app/src/main/java/dev/plamo3nano/MainActivity.java

"$BT/d8" --release --min-api 31 --lib "$ANDROID_JAR" \
  --output "$WORK/apk_stage" $(find "$WORK/obj" -name '*.class')

python3 - << PY
import zipfile
with zipfile.ZipFile("$WORK/base.apk", "r") as zin, zipfile.ZipFile("$WORK/unsigned.apk", "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, zin.read(item.filename))
    zout.write("$WORK/apk_stage/classes.dex", "classes.dex")
    zout.write("$WORK/apk_stage/lib/arm64-v8a/libplamo3_nano.so", "lib/arm64-v8a/libplamo3_nano.so")
PY

"$BT/zipalign" -p -f 4 "$WORK/unsigned.apk" "$WORK/aligned.apk"
if [ ! -f debug.keystore ]; then
  keytool -genkeypair -keystore debug.keystore -storepass android -keypass android \
    -alias plamo3nano -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=PLaMo3Nano, O=LocalTest, C=JP" >/dev/null 2>&1
fi
"$BT/apksigner" sign --ks debug.keystore --ks-pass pass:android --key-pass pass:android \
  --ks-key-alias plamo3nano --out Plamo3Nano-arm64-v8a.apk "$WORK/aligned.apk"
ls -lh Plamo3Nano-arm64-v8a.apk
