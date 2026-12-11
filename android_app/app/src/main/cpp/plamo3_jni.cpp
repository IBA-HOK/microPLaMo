#include <jni.h>
#include <string.h>
#include <string>
#include <vector>
#include "plamo3_nano.h"

struct JniStreamCtx {
    JNIEnv*   env;
    jobject   callback;
    jmethodID onToken;
};

static int jni_token_cb(const char* utf8_piece, void* ud) {
    auto* sc = (JniStreamCtx*)ud;
    if (!sc->callback || !sc->onToken) return 0;
    jstring jpiece = sc->env->NewStringUTF(utf8_piece);
    jboolean stop = sc->env->CallBooleanMethod(sc->callback, sc->onToken, jpiece);
    sc->env->DeleteLocalRef(jpiece);
    return stop ? 1 : 0;
}

struct JniProgCtx {
    JNIEnv*   env;
    jobject   callback;
    jmethodID onProgress;
};

static void jni_prog_cb(int pct, const char* msg, void* ud) {
    auto* pc = (JniProgCtx*)ud;
    if (!pc->callback || !pc->onProgress) return;
    jstring jmsg = pc->env->NewStringUTF(msg ? msg : "");
    pc->env->CallVoidMethod(pc->callback, pc->onProgress, (jint)pct, jmsg);
    pc->env->DeleteLocalRef(jmsg);
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_dev_plamo3nano_Plamo3Native_nativeOpen(
    JNIEnv* env, jclass, jstring jpath, jint maxCtx, jint nThreads
) {
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    Plamo3Ctx* ctx = plamo3_open(path, (int)maxCtx, (int)nThreads);
    env->ReleaseStringUTFChars(jpath, path);
    return (jlong)(uintptr_t)ctx;
}

JNIEXPORT void JNICALL
Java_dev_plamo3nano_Plamo3Native_nativeClose(JNIEnv*, jclass, jlong handle) {
    if (handle != 0) plamo3_close((Plamo3Ctx*)(uintptr_t)handle);
}

JNIEXPORT jint JNICALL
Java_dev_plamo3nano_Plamo3Native_nativeConvertSafetensors(
    JNIEnv* env, jclass,
    jstring jsf, jstring jtok, jstring jcfg, jstring jout, jobject callback
) {
    const char* sf  = env->GetStringUTFChars(jsf, nullptr);
    const char* tok = env->GetStringUTFChars(jtok, nullptr);
    const char* cfg = env->GetStringUTFChars(jcfg, nullptr);
    const char* out = env->GetStringUTFChars(jout, nullptr);

    JniProgCtx pc{env, callback, nullptr};
    if (callback) {
        jclass cls = env->GetObjectClass(callback);
        pc.onProgress = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }

    int rc = plamo3_convert_safetensors(sf, tok, cfg, out, callback ? jni_prog_cb : nullptr, &pc);

    env->ReleaseStringUTFChars(jsf, sf);
    env->ReleaseStringUTFChars(jtok, tok);
    env->ReleaseStringUTFChars(jcfg, cfg);
    env->ReleaseStringUTFChars(jout, out);
    return (jint)rc;
}

JNIEXPORT jstring JNICALL
Java_dev_plamo3nano_Plamo3Native_nativeTranslate(
    JNIEnv* env, jclass, jlong handle,
    jstring jtext, jstring jsrc, jstring jtgt, jstring jform,
    jint maxNewTokens, jobject callback
) {
    auto* ctx = (Plamo3Ctx*)(uintptr_t)handle;
    if (!ctx) return env->NewStringUTF("ERR: model not loaded");

    const char* text = env->GetStringUTFChars(jtext, nullptr);
    const char* src  = jsrc  ? env->GetStringUTFChars(jsrc, nullptr)  : "";
    const char* tgt  = env->GetStringUTFChars(jtgt, nullptr);
    const char* form = jform ? env->GetStringUTFChars(jform, nullptr) : "";

    JniStreamCtx sc{env, callback, nullptr};
    if (callback) {
        jclass cls = env->GetObjectClass(callback);
        sc.onToken = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(cls);
    }

    Plamo3Stats st{};
    int rc = plamo3_translate(
        ctx, text, src, tgt, form, (int)maxNewTokens,
        callback ? jni_token_cb : nullptr, &sc,
        nullptr, 0, &st
    );

    env->ReleaseStringUTFChars(jtext, text);
    if (jsrc)  env->ReleaseStringUTFChars(jsrc, src);
    env->ReleaseStringUTFChars(jtgt, tgt);
    if (jform) env->ReleaseStringUTFChars(jform, form);

    char summary[256];
    if (rc < 0) {
        snprintf(summary, sizeof(summary), "ERROR(%d)", rc);
    } else {
        snprintf(summary, sizeof(summary),
            "prompt=%d tok (%.0fms) | gen=%d tok (%.0fms, %.1f tok/s) | model=%.1f MiB | KV=%.1f MiB",
            st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec,
            st.model_bytes / (1024.0 * 1024.0), st.kv_cache_bytes / (1024.0 * 1024.0));
    }
    return env->NewStringUTF(summary);
}


JNIEXPORT jobjectArray JNICALL
Java_dev_plamo3nano_Plamo3Native_nativeTranslateBatch(
    JNIEnv* env, jclass, jlong handle,
    jobjectArray jtexts, jstring jsrc, jstring jtgt, jstring jform,
    jint maxNewTokens
) {
    jclass strCls = env->FindClass("java/lang/String");
    auto* ctx = (Plamo3Ctx*)(uintptr_t)handle;
    if (!ctx || !jtexts) return env->NewObjectArray(0, strCls, nullptr);

    jsize count = env->GetArrayLength(jtexts);
    if (count <= 0) return env->NewObjectArray(0, strCls, nullptr);
    if (count > 4) count = 4;

    std::vector<jstring> jstrs(count, nullptr);
    std::vector<const char*> cstrs(count, "");
    for (jsize i = 0; i < count; ++i) {
        jstrs[i] = (jstring)env->GetObjectArrayElement(jtexts, i);
        cstrs[i] = jstrs[i] ? env->GetStringUTFChars(jstrs[i], nullptr) : "";
    }
    const char* src  = jsrc  ? env->GetStringUTFChars(jsrc, nullptr)  : "";
    const char* tgt  = env->GetStringUTFChars(jtgt, nullptr);
    const char* form = jform ? env->GetStringUTFChars(jform, nullptr) : "";

    std::vector<std::vector<char>> bufs(count, std::vector<char>(65536, 0));
    std::vector<char*> out_ptrs(count);
    std::vector<size_t> out_caps(count);
    for (jsize i = 0; i < count; ++i) {
        out_ptrs[i] = bufs[i].data();
        out_caps[i] = bufs[i].size();
    }

    Plamo3Stats st{};
    int rc = plamo3_translate_batch(
        ctx, cstrs.data(), (int)count, src, tgt, form, (int)maxNewTokens,
        out_ptrs.data(), out_caps.data(), &st
    );

    for (jsize i = 0; i < count; ++i) {
        if (jstrs[i]) {
            env->ReleaseStringUTFChars(jstrs[i], cstrs[i]);
            env->DeleteLocalRef(jstrs[i]);
        }
    }
    if (jsrc)  env->ReleaseStringUTFChars(jsrc, src);
    env->ReleaseStringUTFChars(jtgt, tgt);
    if (jform) env->ReleaseStringUTFChars(jform, form);

    jobjectArray res = env->NewObjectArray(count + 1, strCls, nullptr);
    for (jsize i = 0; i < count; ++i) {
        jstring s = env->NewStringUTF(rc >= 0 ? bufs[i].data() : "");
        env->SetObjectArrayElement(res, i, s);
        env->DeleteLocalRef(s);
    }
    char summary[256];
    if (rc < 0) {
        snprintf(summary, sizeof(summary), "ERROR(%d)", rc);
    } else {
        snprintf(summary, sizeof(summary),
            "batch=%d | prompt=%d tok (%.0fms) | gen=%d tok (%.0fms, %.1f tok/s)",
            (int)count, st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec);
    }
    jstring js = env->NewStringUTF(summary);
    env->SetObjectArrayElement(res, count, js);
    env->DeleteLocalRef(js);
    return res;
}

} // extern "C"

