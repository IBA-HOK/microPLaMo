plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.plamo3nano"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.plamo3nano"
        minSdk = 31 // Nothing Phone (2) runs Android 13+ (API 33+)
        targetSdk = 35
        versionCode = 7
        versionName = "1.6"

        ndk {
            // Strip all non-ARM64 ABIs to keep APK ultra-tiny (< 2 MB)
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // Zero third-party UI dependencies -> ultra-small APK!
}
