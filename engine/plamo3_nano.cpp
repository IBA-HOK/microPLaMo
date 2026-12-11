/*
 * plamo3_nano.cpp - Ultra-Minimal Single-File Inference Engine for PLaMo 3 Translate 0.8B
 *
 * Target: Nothing Phone (2) (Snapdragon 8+ Gen 1, ARMv9 Cortex-X2 + 3x Cortex-A710, NEON dotprod + fp16)
 * Also compiles with AVX2 / F16C / FMA / AVX-512 VNNI on x86_64 Linux/macOS.
 *
 * Zero external dependencies (only libc / libm / pthread).
 */

#include "plamo3_nano.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <unordered_map>
#include <deque>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#include <pthread/qos.h>
#if defined(PLAMO3_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif
#endif

#ifndef PLAMO3_TARGET_DEVICE
#if defined(__APPLE__) && (defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
#define PLAMO3_TARGET_DEVICE PLAMO3_TARGET_IPHONE
#elif defined(__ANDROID__)
#define PLAMO3_TARGET_DEVICE PLAMO3_TARGET_ANDROID_NOTHING2
#else
#define PLAMO3_TARGET_DEVICE PLAMO3_TARGET_AUTO
#endif
#endif
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__) || defined(__F16C__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

static std::atomic<int> g_runtime_target_device{PLAMO3_TARGET_DEVICE};

static int parse_target_device_str(const char* name) {
    if (!name || !name[0]) return PLAMO3_TARGET_AUTO;
    if (!strcmp(name, "nothing2") || !strcmp(name, "android-nothing2") || !strcmp(name, "np2"))
        return PLAMO3_TARGET_ANDROID_NOTHING2;
    if (!strcmp(name, "android") || !strcmp(name, "android-generic"))
        return PLAMO3_TARGET_ANDROID_GENERIC;
    if (!strcmp(name, "iphone") || !strcmp(name, "ios") || !strcmp(name, "apple"))
        return PLAMO3_TARGET_IPHONE;
    if (!strcmp(name, "desktop") || !strcmp(name, "x86") || !strcmp(name, "mac"))
        return PLAMO3_TARGET_DESKTOP;
    return PLAMO3_TARGET_AUTO;
}

static int effective_target_device() {
    int td = g_runtime_target_device.load(std::memory_order_relaxed);
    if (td == PLAMO3_TARGET_AUTO) {
        const char* env_td = getenv("PLAMO3_TARGET_DEVICE");
        if (env_td && env_td[0]) td = parse_target_device_str(env_td);
    }
    if (td == PLAMO3_TARGET_AUTO) {
#if defined(__APPLE__) && (defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
        td = PLAMO3_TARGET_IPHONE;
#elif defined(__ANDROID__)
        td = PLAMO3_TARGET_ANDROID_NOTHING2;
#else
        td = PLAMO3_TARGET_DESKTOP;
#endif
    }
    return td;
}

static int detect_apple_pcores() {
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        return pcores;
    }
    int ncpu = 0;
    sz = sizeof(ncpu);
    if (sysctlbyname("hw.physicalcpu", &ncpu, &sz, nullptr, 0) == 0 && ncpu > 0) {
        return ncpu > 4 ? 4 : ncpu;
    }
#endif
    return 0;
}

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static inline float fp16_to_fp32_soft(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

static inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#elif defined(__aarch64__) && (defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE))
    __fp16 f16;
    memcpy(&f16, &h, 2);
    return (float)f16;
#else
    return fp16_to_fp32_soft(h);
#endif
}

static inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static inline size_t align64(size_t x) { return (x + 63u) & ~63u; }

/* ===================== Fast SIMD Math Helpers ===================== */
#if defined(__AVX2__)
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
    const __m256 log2e = _mm256_set1_ps(1.44269504089f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(fx, ln2_hi));
    r = _mm256_sub_ps(r, _mm256_mul_ps(fx, ln2_lo));
    // Degree-5 polynomial for exp(r), |r| <= ln2/2
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i imm = _mm256_cvtps_epi32(fx);
    imm = _mm256_add_epi32(imm, _mm256_set1_epi32(127));
    imm = _mm256_slli_epi32(imm, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(imm));
}
#endif

#if defined(__ARM_NEON)
static inline float32x4_t fast_exp_neon(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504089f));
    float32x4_t r = vfmsq_n_f32(x, fx, 0.693359375f);
    r = vfmsq_n_f32(r, fx, -2.12194440e-4f);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
    y = vfmaq_f32(r, y, vmulq_f32(r, r));
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    int32x4_t imm = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(imm));
}
#endif

/* ===================== .p3q Binary Header ===================== */
#pragma pack(push, 1)
struct P3QHeader {
    char     magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t swa_pattern;
    float    rms_norm_eps;
    float    rope_local_theta;
    float    rope_full_theta;
    float    rope_yarn_factor;
    float    rope_yarn_orig_ctx;
    float    rope_yarn_beta_fast;
    float    rope_yarn_beta_slow;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t tag_id;
    uint32_t pad_id;
    uint32_t qtype_embed;
    uint32_t qtype_attn;
    uint32_t qtype_mlp;
    uint32_t qtype_head;
    uint64_t tok_offset;
    uint64_t tok_size;
    uint64_t weights_offset;
};
#pragma pack(pop)

enum QType : uint32_t { QT_Q4_0 = 0, QT_Q3_0 = 1, QT_Q2_A64 = 2, QT_Q4_0_R4 = 3 };

static inline size_t row_bytes(uint32_t cols, uint32_t qtype) {
    if (qtype == QT_Q4_0 || qtype == QT_Q4_0_R4) return (cols / 32) * 18;
    if (qtype == QT_Q3_0)   return (cols / 32) * 14;
    if (qtype == QT_Q2_A64) return (cols / 64) * 20;
    return 0;
}

/* ===================== Quantized Activation Buffer (Q8_0) ===================== */
struct ActQ8 {
    std::vector<int8_t>  q;     // len = cols
    std::vector<float>   s32;   // len = cols / 32
    std::vector<int32_t> sum32; // sum of int8 q per 32-block (eliminates zero-point sub in matvec!)
    std::vector<float>   sum64; // sum of float x per 64-block (for Q2_A64 offset)

    void ensure(int cols) {
        if ((int)q.size() < cols) {
            q.resize(cols);
            s32.resize(cols / 32);
            sum32.resize(cols / 32);
            sum64.resize(cols / 64);
        }
    }
};

static void quantize_act_q8(const float* __restrict__ x, int cols, ActQ8& act, bool need_sum64) {
    act.ensure(cols);
    const int nb32 = cols / 32;
    int8_t* __restrict__ qout = act.q.data();
    float* __restrict__ s32 = act.s32.data();
    int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vmin_q = _mm512_set1_ps(-127.0f);
    const __m512 vmax_q = _mm512_set1_ps(127.0f);
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        __m512 v0 = _mm512_loadu_ps(xb);
        __m512 v1 = _mm512_loadu_ps(xb + 16);
        __m512 a0 = _mm512_and_ps(v0, abs_mask);
        __m512 a1 = _mm512_and_ps(v1, abs_mask);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float d = amax * (1.0f / 127.0f);
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        s32[b] = d;
        __m512 vid = _mm512_set1_ps(id);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vid), vmin_q), vmax_q));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vid), vmin_q), vmax_q));
        sum32[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128((__m128i*)(qout + b * 32), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i*)(qout + b * 32 + 16), _mm512_cvtepi32_epi8(q1));
    }
#elif defined(__AVX2__)
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin_q = _mm256_set1_ps(-127.0f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        __m256 v0 = _mm256_loadu_ps(xb);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        float d = amax * (1.0f / 127.0f);
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        s32[b] = d;
        __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, vid), vmin_q), vmax_q));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, vid), vmin_q), vmax_q));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, vid), vmin_q), vmax_q));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, vid), vmin_q), vmax_q));

        __m256i isum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(isum), _mm256_extracti128_si256(isum, 1));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
        sum32[b] = _mm_cvtsi128_si32(s128);

        __m256i p01 = _mm256_packs_epi32(i0, i1); // lane0: i0[0..3],i1[0..3]; lane1: i0[4..7],i1[4..7]
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i p8 = _mm256_packs_epi16(p01, p23);
        p8 = _mm256_permute4x64_epi64(p8, 0xD8);
        _mm256_storeu_si256((__m256i*)(qout + b * 32), p8);
    }
#elif defined(__ARM_NEON)
    const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
    const float32x4_t vmax_q = vdupq_n_f32(127.0f);
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        float32x4_t v0 = vld1q_f32(xb);
        float32x4_t v1 = vld1q_f32(xb + 4);
        float32x4_t v2 = vld1q_f32(xb + 8);
        float32x4_t v3 = vld1q_f32(xb + 12);
        float32x4_t v4 = vld1q_f32(xb + 16);
        float32x4_t v5 = vld1q_f32(xb + 20);
        float32x4_t v6 = vld1q_f32(xb + 24);
        float32x4_t v7 = vld1q_f32(xb + 28);
        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float d = amax * (1.0f / 127.0f);
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        s32[b] = d;
        int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v0, id), vmax_q), vmin_q));
        int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v1, id), vmax_q), vmin_q));
        int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v2, id), vmax_q), vmin_q));
        int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v3, id), vmax_q), vmin_q));
        int32x4_t q4 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v4, id), vmax_q), vmin_q));
        int32x4_t q5 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v5, id), vmax_q), vmin_q));
        int32x4_t q6 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v6, id), vmax_q), vmin_q));
        int32x4_t q7 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v7, id), vmax_q), vmin_q));
        int32x4_t is0 = vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3));
        int32x4_t is1 = vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7));
        sum32[b] = vaddvq_s32(vaddq_s32(is0, is1));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int16x8_t h2 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
        int16x8_t h3 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
        vst1q_s8(qout + b * 32,      vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        vst1q_s8(qout + b * 32 + 16, vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3)));
    }
#else
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax * (1.0f / 127.0f);
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        s32[b] = d;
        int8_t* qb = qout + b * 32;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qb[i] = (int8_t)v;
            s += v;
        }
        sum32[b] = s;
    }
#endif

    if (need_sum64) {
        int nb64 = cols / 64;
        float* __restrict__ s64 = act.sum64.data();
        for (int b = 0; b < nb64; ++b) {
            const float* xb = x + b * 64;
            float s = 0.0f;
            for (int i = 0; i < 64; ++i) s += xb[i];
            s64[b] = s;
        }
    }
}

/* ===================== Fast Multi-Row Dot Products (4 rows + 1 row) ===================== */

#if defined(__AVX2__)
static inline __m128i hsum4_epi32_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i u0 = _mm256_unpacklo_epi32(a0, a1);
    __m256i u1 = _mm256_unpackhi_epi32(a0, a1);
    __m256i u2 = _mm256_unpacklo_epi32(a2, a3);
    __m256i u3 = _mm256_unpackhi_epi32(a2, a3);
    __m256i s01 = _mm256_add_epi32(u0, u1);
    __m256i s23 = _mm256_add_epi32(u2, u3);
    __m256i p0 = _mm256_unpacklo_epi64(s01, s23);
    __m256i p1 = _mm256_unpackhi_epi64(s01, s23);
    __m256i s = _mm256_add_epi32(p0, p1);
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}
#endif

static inline void dot4_q4_0_q8(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const ActQ8& act,
    int cols,
    float* __restrict__ out4
) {
    const int nb = cols / 32;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + b * 18;
        const uint8_t* b1 = w1 + b * 18;
        const uint8_t* b2 = w2 + b * 18;
        const uint8_t* b3 = w3 + b * 18;
        __builtin_prefetch(b0 + 72, 0, 0);
        __builtin_prefetch(b1 + 72, 0, 0);
        __builtin_prefetch(b2 + 72, 0, 0);
        __builtin_prefetch(b3 + 72, 0, 0);

        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);

        uint8x16_t p0 = vld1q_u8(b0 + 2);
        uint8x16_t p1 = vld1q_u8(b1 + 2);
        uint8x16_t p2 = vld1q_u8(b2 + 2);
        uint8x16_t p3 = vld1q_u8(b3 + 2);

        int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0);
        int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0);
        int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0);
        int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0);

        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);

        int32x4_t s = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        s = vsubq_s32(s, vdupq_n_s32(sum32[b] << 3));

        float32x4_t dw = {
            fp16_to_fp32(load_u16(b0)),
            fp16_to_fp32(load_u16(b1)),
            fp16_to_fp32(load_u16(b2)),
            fp16_to_fp32(load_u16(b3))
        };
        accf = vfmaq_f32(accf, vcvtq_f32_s32(s), vmulq_n_f32(dw, sx[b]));
    }
    vst1q_f32(out4, accf);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + b * 18;
        const uint8_t* b1 = w1 + b * 18;
        const uint8_t* b2 = w2 + b * 18;
        const uint8_t* b3 = w3 + b * 18;
        _mm_prefetch((const char*)(b0 + 72), _MM_HINT_T0);
        _mm_prefetch((const char*)(b1 + 72), _MM_HINT_T0);
        _mm_prefetch((const char*)(b2 + 72), _MM_HINT_T0);
        _mm_prefetch((const char*)(b3 + 72), _MM_HINT_T0);

        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));

        auto unpack = [&](const uint8_t* blk) -> __m256i {
            __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
            __m128i lo = _mm_and_si128(p, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask_lo);
            return _mm256_set_m128i(hi, lo);
        };

        __m256i u0 = unpack(b0);
        __m256i u1 = unpack(b1);
        __m256i u2 = unpack(b2);
        __m256i u3 = unpack(b3);

#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0, x);
        __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1, x);
        __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u2, x);
        __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u3, x);
#else
        __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x), ones16);
        __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x), ones16);
        __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x), ones16);
        __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x), ones16);
#endif
        __m128i s = hsum4_epi32_avx2(a0, a1, a2, a3);
        s = _mm_sub_epi32(s, _mm_set1_epi32(sum32[b] << 3));

#if defined(__F16C__)
        __m128 dw = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, load_u16(b3), load_u16(b2), load_u16(b1), load_u16(b0)));
#else
        __m128 dw = _mm_set_ps(
            fp16_to_fp32(load_u16(b3)),
            fp16_to_fp32(load_u16(b2)),
            fp16_to_fp32(load_u16(b1)),
            fp16_to_fp32(load_u16(b0))
        );
#endif
        __m128 sc = _mm_mul_ps(dw, _mm_set1_ps(sx[b]));
        accf = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, accf);
    }
    _mm_storeu_ps(out4, accf);
#else
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blks[4] = { w0 + b * 18, w1 + b * 18, w2 + b * 18, w3 + b * 18 };
        const int8_t* xb = qx + b * 32;
        int32_t s[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            const uint8_t* qs = blks[k] + 2;
            int32_t acc = 0;
            for (int j = 0; j < 16; ++j) {
                acc += (int)(qs[j] & 0x0F) * xb[j] + (int)(qs[j] >> 4) * xb[j + 16];
            }
            s[k] = acc - (sum32[b] << 3);
        }
        float sxb = sx[b];
        f0 += (fp16_to_fp32(load_u16(blks[0])) * sxb) * (float)s[0];
        f1 += (fp16_to_fp32(load_u16(blks[1])) * sxb) * (float)s[1];
        f2 += (fp16_to_fp32(load_u16(blks[2])) * sxb) * (float)s[2];
        f3 += (fp16_to_fp32(load_u16(blks[3])) * sxb) * (float)s[3];
    }
    out4[0] = f0; out4[1] = f1; out4[2] = f2; out4[3] = f3;
#endif
}


static inline void dot8_q4_0_q8(
    const uint8_t* __restrict__ w0,
    size_t rb,
    const ActQ8& act,
    int cols,
    float* __restrict__ out8
) {
    const uint8_t* __restrict__ w1 = w0 + rb;
    const uint8_t* __restrict__ w2 = w1 + rb;
    const uint8_t* __restrict__ w3 = w2 + rb;
    const uint8_t* __restrict__ w4 = w3 + rb;
    const uint8_t* __restrict__ w5 = w4 + rb;
    const uint8_t* __restrict__ w6 = w5 + rb;
    const uint8_t* __restrict__ w7 = w6 + rb;
    const int nb = cols / 32;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf0 = vdupq_n_f32(0.0f);
    float32x4_t accf1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        size_t boff = (size_t)b * 18;
        const uint8_t* b0 = w0 + boff; const uint8_t* b1 = w1 + boff;
        const uint8_t* b2 = w2 + boff; const uint8_t* b3 = w3 + boff;
        const uint8_t* b4 = w4 + boff; const uint8_t* b5 = w5 + boff;
        const uint8_t* b6 = w6 + boff; const uint8_t* b7 = w7 + boff;
        __builtin_prefetch(b0 + 72, 0, 0); __builtin_prefetch(b1 + 72, 0, 0);
        __builtin_prefetch(b2 + 72, 0, 0); __builtin_prefetch(b3 + 72, 0, 0);
        __builtin_prefetch(b4 + 72, 0, 0); __builtin_prefetch(b5 + 72, 0, 0);
        __builtin_prefetch(b6 + 72, 0, 0); __builtin_prefetch(b7 + 72, 0, 0);

        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);

        uint8x16_t p0 = vld1q_u8(b0 + 2); uint8x16_t p1 = vld1q_u8(b1 + 2);
        uint8x16_t p2 = vld1q_u8(b2 + 2); uint8x16_t p3 = vld1q_u8(b3 + 2);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);

        uint8x16_t p4 = vld1q_u8(b4 + 2); uint8x16_t p5 = vld1q_u8(b5 + 2);
        uint8x16_t p6 = vld1q_u8(b6 + 2); uint8x16_t p7 = vld1q_u8(b7 + 2);
        int32x4_t a4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p4, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p4, 4)), x1);
        int32x4_t a5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p5, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p5, 4)), x1);
        int32x4_t a6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p6, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p6, 4)), x1);
        int32x4_t a7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p7, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p7, 4)), x1);

        int32x4_t vsub = vdupq_n_s32(sum32[b] << 3);
        int32x4_t s0123 = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vsub);
        int32x4_t s4567 = vsubq_s32(vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)), vsub);

        float sxb = sx[b];
        float32x4_t dw0 = { fp16_to_fp32(load_u16(b0)), fp16_to_fp32(load_u16(b1)), fp16_to_fp32(load_u16(b2)), fp16_to_fp32(load_u16(b3)) };
        float32x4_t dw1 = { fp16_to_fp32(load_u16(b4)), fp16_to_fp32(load_u16(b5)), fp16_to_fp32(load_u16(b6)), fp16_to_fp32(load_u16(b7)) };
        accf0 = vfmaq_f32(accf0, vcvtq_f32_s32(s0123), vmulq_n_f32(dw0, sxb));
        accf1 = vfmaq_f32(accf1, vcvtq_f32_s32(s4567), vmulq_n_f32(dw1, sxb));
    }
    vst1q_f32(out8, accf0);
    vst1q_f32(out8 + 4, accf1);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf0 = _mm_setzero_ps();
    __m128 accf1 = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        size_t boff = (size_t)b * 18;
        const uint8_t* b0 = w0 + boff; const uint8_t* b1 = w1 + boff;
        const uint8_t* b2 = w2 + boff; const uint8_t* b3 = w3 + boff;
        const uint8_t* b4 = w4 + boff; const uint8_t* b5 = w5 + boff;
        const uint8_t* b6 = w6 + boff; const uint8_t* b7 = w7 + boff;
        _mm_prefetch((const char*)(b0 + 72), _MM_HINT_T0);
        _mm_prefetch((const char*)(b4 + 72), _MM_HINT_T0);

        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
        auto unpack = [&](const uint8_t* blk) -> __m256i {
            __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo), _mm_and_si128(p, mask_lo));
        };
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b0), x);
        __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b1), x);
        __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b2), x);
        __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b3), x);
        __m256i a4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b4), x);
        __m256i a5 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b5), x);
        __m256i a6 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b6), x);
        __m256i a7 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(b7), x);
#else
        __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b0), x), ones16);
        __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b1), x), ones16);
        __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b2), x), ones16);
        __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b3), x), ones16);
        __m256i a4 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b4), x), ones16);
        __m256i a5 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b5), x), ones16);
        __m256i a6 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b6), x), ones16);
        __m256i a7 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(b7), x), ones16);
#endif
        __m128i vsub = _mm_set1_epi32(sum32[b] << 3);
        __m128i s0 = _mm_sub_epi32(hsum4_epi32_avx2(a0, a1, a2, a3), vsub);
        __m128i s1 = _mm_sub_epi32(hsum4_epi32_avx2(a4, a5, a6, a7), vsub);

        __m128 vsx = _mm_set1_ps(sx[b]);
#if defined(__F16C__)
        __m128i h0 = _mm_set_epi16(0, 0, 0, 0, load_u16(b3), load_u16(b2), load_u16(b1), load_u16(b0));
        __m128i h1 = _mm_set_epi16(0, 0, 0, 0, load_u16(b7), load_u16(b6), load_u16(b5), load_u16(b4));
        __m128 dw0 = _mm_cvtph_ps(h0);
        __m128 dw1 = _mm_cvtph_ps(h1);
#else
        __m128 dw0 = _mm_set_ps(fp16_to_fp32(load_u16(b3)), fp16_to_fp32(load_u16(b2)), fp16_to_fp32(load_u16(b1)), fp16_to_fp32(load_u16(b0)));
        __m128 dw1 = _mm_set_ps(fp16_to_fp32(load_u16(b7)), fp16_to_fp32(load_u16(b6)), fp16_to_fp32(load_u16(b5)), fp16_to_fp32(load_u16(b4)));
#endif
        accf0 = _mm_fmadd_ps(_mm_cvtepi32_ps(s0), _mm_mul_ps(dw0, vsx), accf0);
        accf1 = _mm_fmadd_ps(_mm_cvtepi32_ps(s1), _mm_mul_ps(dw1, vsx), accf1);
    }
    _mm_storeu_ps(out8, accf0);
    _mm_storeu_ps(out8 + 4, accf1);
#else
    dot4_q4_0_q8(w0, w1, w2, w3, act, cols, out8);
    dot4_q4_0_q8(w4, w5, w6, w7, act, cols, out8 + 4);
#endif
}


/* ===================== Repacked 4-Row Interleaved Q4_0_R4 Kernels ===================== */
/* Tile layout per 4 rows x 32 cols (72 bytes, 0 bytes overhead vs QT_Q4_0):
 *   [0..7]   : 4 x uint16_t FP16 scales (d0, d1, d2, d3) contiguous for 1-instruction vector cvt
 *   [8..23]  : 16 bytes packed nibbles for row 0
 *   [24..39] : 16 bytes packed nibbles for row 1
 *   [40..55] : 16 bytes packed nibbles for row 2
 *   [56..71] : 16 bytes packed nibbles for row 3
 * Single sequential memory stream eliminates strided L1/L2 prefetcher & TLB thrashing.
 */
static inline void dot4_q4_0_r4_q8(
    const uint8_t* __restrict__ tile,
    const ActQ8& act,
    int cols,
    float* __restrict__ out4
) {
    const int nb = cols / 32;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf = vdupq_n_f32(0.0f);
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        __builtin_prefetch(p + 288, 0, 0);
        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);

        uint8x16_t p0 = vld1q_u8(p + 8);
        uint8x16_t p1 = vld1q_u8(p + 24);
        uint8x16_t p2 = vld1q_u8(p + 40);
        uint8x16_t p3 = vld1q_u8(p + 56);

        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);

        int32x4_t s = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vdupq_n_s32(sum32[b] << 3));
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16*)p));
#else
        float32x4_t dw = {
            fp16_to_fp32(load_u16(p + 0)), fp16_to_fp32(load_u16(p + 2)),
            fp16_to_fp32(load_u16(p + 4)), fp16_to_fp32(load_u16(p + 6))
        };
#endif
        accf = vfmaq_f32(accf, vcvtq_f32_s32(s), vmulq_n_f32(dw, sx[b]));
    }
    vst1q_f32(out4, accf);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf = _mm_setzero_ps();
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        _mm_prefetch((const char*)(p + 288), _MM_HINT_T0);
        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
        auto unpack = [&](const uint8_t* qs) -> __m256i {
            __m128i v = _mm_loadu_si128((const __m128i*)qs);
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
        };
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p + 8),  x);
        __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p + 24), x);
        __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p + 40), x);
        __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p + 56), x);
#else
        __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p + 8),  x), ones16);
        __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p + 24), x), ones16);
        __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p + 40), x), ones16);
        __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p + 56), x), ones16);
#endif
        __m128i s = _mm_sub_epi32(hsum4_epi32_avx2(a0, a1, a2, a3), _mm_set1_epi32(sum32[b] << 3));
#if defined(__F16C__)
        __m128 dw = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p));
#else
        __m128 dw = _mm_set_ps(
            fp16_to_fp32(load_u16(p + 6)), fp16_to_fp32(load_u16(p + 4)),
            fp16_to_fp32(load_u16(p + 2)), fp16_to_fp32(load_u16(p + 0))
        );
#endif
        accf = _mm_fmadd_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(dw, _mm_set1_ps(sx[b])), accf);
    }
    _mm_storeu_ps(out4, accf);
#else
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        const int8_t* xb = qx + b * 32;
        float sxb = sx[b];
        int32_t sub = sum32[b] << 3;
        for (int k = 0; k < 4; ++k) {
            const uint8_t* qs = p + 8 + k * 16;
            int32_t acc = 0;
            for (int j = 0; j < 16; ++j) {
                acc += (int)(qs[j] & 0x0F) * xb[j] + (int)(qs[j] >> 4) * xb[j + 16];
            }
            f[k] += (fp16_to_fp32(load_u16(p + k * 2)) * sxb) * (float)(acc - sub);
        }
    }
    out4[0] = f[0]; out4[1] = f[1]; out4[2] = f[2]; out4[3] = f[3];
#endif
}

static inline void dot8_q4_0_r4_q8(
    const uint8_t* __restrict__ tile0,
    size_t tile_stride,
    const ActQ8& act,
    int cols,
    float* __restrict__ out8
) {
    const uint8_t* __restrict__ tile1 = tile0 + tile_stride;
    const int nb = cols / 32;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf0 = vdupq_n_f32(0.0f);
    float32x4_t accf1 = vdupq_n_f32(0.0f);
    const uint8_t* p0 = tile0;
    const uint8_t* p1 = tile1;
    for (int b = 0; b < nb; ++b, p0 += 72, p1 += 72) {
        __builtin_prefetch(p0 + 288, 0, 0);
        __builtin_prefetch(p1 + 288, 0, 0);
        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);

        uint8x16_t q0 = vld1q_u8(p0 + 8);  uint8x16_t q1 = vld1q_u8(p0 + 24);
        uint8x16_t q2 = vld1q_u8(p0 + 40); uint8x16_t q3 = vld1q_u8(p0 + 56);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), x1);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), x1);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), x1);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), x1);

        uint8x16_t q4 = vld1q_u8(p1 + 8);  uint8x16_t q5 = vld1q_u8(p1 + 24);
        uint8x16_t q6 = vld1q_u8(p1 + 40); uint8x16_t q7 = vld1q_u8(p1 + 56);
        int32x4_t a4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q4, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), x1);
        int32x4_t a5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q5, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q5, 4)), x1);
        int32x4_t a6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q6, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q6, 4)), x1);
        int32x4_t a7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q7, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(q7, 4)), x1);

        int32x4_t vsub = vdupq_n_s32(sum32[b] << 3);
        int32x4_t s0 = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vsub);
        int32x4_t s1 = vsubq_s32(vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)), vsub);

        float sxb = sx[b];
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t dw0 = vcvt_f32_f16(vld1_f16((const __fp16*)p0));
        float32x4_t dw1 = vcvt_f32_f16(vld1_f16((const __fp16*)p1));
#else
        float32x4_t dw0 = { fp16_to_fp32(load_u16(p0)), fp16_to_fp32(load_u16(p0+2)), fp16_to_fp32(load_u16(p0+4)), fp16_to_fp32(load_u16(p0+6)) };
        float32x4_t dw1 = { fp16_to_fp32(load_u16(p1)), fp16_to_fp32(load_u16(p1+2)), fp16_to_fp32(load_u16(p1+4)), fp16_to_fp32(load_u16(p1+6)) };
#endif
        accf0 = vfmaq_f32(accf0, vcvtq_f32_s32(s0), vmulq_n_f32(dw0, sxb));
        accf1 = vfmaq_f32(accf1, vcvtq_f32_s32(s1), vmulq_n_f32(dw1, sxb));
    }
    vst1q_f32(out8, accf0);
    vst1q_f32(out8 + 4, accf1);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf0 = _mm_setzero_ps();
    __m128 accf1 = _mm_setzero_ps();
    const uint8_t* p0 = tile0;
    const uint8_t* p1 = tile1;
    for (int b = 0; b < nb; ++b, p0 += 72, p1 += 72) {
        _mm_prefetch((const char*)(p0 + 288), _MM_HINT_T0);
        _mm_prefetch((const char*)(p1 + 288), _MM_HINT_T0);
        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
        auto unpack = [&](const uint8_t* qs) -> __m256i {
            __m128i v = _mm_loadu_si128((const __m128i*)qs);
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
        };
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p0 + 8),  x);
        __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p0 + 24), x);
        __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p0 + 40), x);
        __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p0 + 56), x);
        __m256i a4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p1 + 8),  x);
        __m256i a5 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p1 + 24), x);
        __m256i a6 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p1 + 40), x);
        __m256i a7 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack(p1 + 56), x);
#else
        __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p0 + 8),  x), ones16);
        __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p0 + 24), x), ones16);
        __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p0 + 40), x), ones16);
        __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p0 + 56), x), ones16);
        __m256i a4 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p1 + 8),  x), ones16);
        __m256i a5 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p1 + 24), x), ones16);
        __m256i a6 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p1 + 40), x), ones16);
        __m256i a7 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack(p1 + 56), x), ones16);
#endif
        __m128i vsub = _mm_set1_epi32(sum32[b] << 3);
        __m128i s0 = _mm_sub_epi32(hsum4_epi32_avx2(a0, a1, a2, a3), vsub);
        __m128i s1 = _mm_sub_epi32(hsum4_epi32_avx2(a4, a5, a6, a7), vsub);
        __m128 vsx = _mm_set1_ps(sx[b]);
#if defined(__F16C__)
        __m128 dw0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p0));
        __m128 dw1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p1));
#else
        __m128 dw0 = _mm_set_ps(fp16_to_fp32(load_u16(p0+6)), fp16_to_fp32(load_u16(p0+4)), fp16_to_fp32(load_u16(p0+2)), fp16_to_fp32(load_u16(p0)));
        __m128 dw1 = _mm_set_ps(fp16_to_fp32(load_u16(p1+6)), fp16_to_fp32(load_u16(p1+4)), fp16_to_fp32(load_u16(p1+2)), fp16_to_fp32(load_u16(p1)));
#endif
        accf0 = _mm_fmadd_ps(_mm_cvtepi32_ps(s0), _mm_mul_ps(dw0, vsx), accf0);
        accf1 = _mm_fmadd_ps(_mm_cvtepi32_ps(s1), _mm_mul_ps(dw1, vsx), accf1);
    }
    _mm_storeu_ps(out8, accf0);
    _mm_storeu_ps(out8 + 4, accf1);
#else
    dot4_q4_0_r4_q8(tile0, act, cols, out8);
    dot4_q4_0_r4_q8(tile1, act, cols, out8 + 4);
#endif
}


#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
static bool has_arm_i8mm() {
#if defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__))
    static int cached = -1;
    if (cached < 0) {
        const char* env_no = getenv("PLAMO3_NO_I8MM");
        if (env_no && env_no[0] == '1') {
            cached = 0;
        } else {
#if defined(__linux__)
            // Linux / Android arm64: HWCAP2_I8MM = (1UL << 13)
            unsigned long hwcap2 = getauxval(AT_HWCAP2);
            cached = ((hwcap2 & (1UL << 13)) != 0) ? 1 : 0;
#elif defined(__APPLE__)
            // iOS / macOS Apple Silicon (A16 Bionic / M2 and newer): sysctl FEAT_I8MM
            int val = 0;
            size_t len = sizeof(val);
            if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &len, nullptr, 0) == 0) {
                cached = (val != 0) ? 1 : 0;
            } else {
                cached = 0;
            }
#endif
        }
    }
    return cached != 0;
#else
    return false;
#endif
}

#if defined(__aarch64__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10))
__attribute__((target("i8mm")))
static void dot4_batch8_q4_0_r4_q8_i8mm(
    const uint8_t* __restrict__ tile,
    const ActQ8* __restrict__ acts,
    int B,
    float* __restrict__ out,
    int out_stride,
    int cols
) {
    const int nb = cols / 32;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf[8];
    for (int t = 0; t < B; ++t) accf[t] = vdupq_n_f32(0.0f);
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        __builtin_prefetch(p + 288, 0, 0);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16*)p));
#else
        float32x4_t dw = {
            fp16_to_fp32(load_u16(p + 0)), fp16_to_fp32(load_u16(p + 2)),
            fp16_to_fp32(load_u16(p + 4)), fp16_to_fp32(load_u16(p + 6))
        };
#endif
        uint8x16_t p0 = vld1q_u8(p + 8);
        uint8x16_t p1 = vld1q_u8(p + 24);
        uint8x16_t p2 = vld1q_u8(p + 40);
        uint8x16_t p3 = vld1q_u8(p + 56);
        int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), w0h = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
        int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), w1h = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
        int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), w2h = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
        int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), w3h = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));

        // Pack 2x8 weight tiles for smmla (32 MACs per instruction!)
        int8x16_t w01_a = vcombine_s8(vget_low_s8(w0l),  vget_low_s8(w1l));
        int8x16_t w01_b = vcombine_s8(vget_high_s8(w0l), vget_high_s8(w1l));
        int8x16_t w01_c = vcombine_s8(vget_low_s8(w0h),  vget_low_s8(w1h));
        int8x16_t w01_d = vcombine_s8(vget_high_s8(w0h), vget_high_s8(w1h));

        int8x16_t w23_a = vcombine_s8(vget_low_s8(w2l),  vget_low_s8(w3l));
        int8x16_t w23_b = vcombine_s8(vget_high_s8(w2l), vget_high_s8(w3l));
        int8x16_t w23_c = vcombine_s8(vget_low_s8(w2h),  vget_low_s8(w3h));
        int8x16_t w23_d = vcombine_s8(vget_high_s8(w2h), vget_high_s8(w3h));

        int bo = b * 32;
        int t = 0;
        for (; t + 1 < B; t += 2) {
            const int8_t* qx0 = acts[t].q.data() + bo;
            const int8_t* qx1 = acts[t + 1].q.data() + bo;
            int8x16_t xa = vcombine_s8(vld1_s8(qx0),      vld1_s8(qx1));
            int8x16_t xb = vcombine_s8(vld1_s8(qx0 + 8),  vld1_s8(qx1 + 8));
            int8x16_t xc = vcombine_s8(vld1_s8(qx0 + 16), vld1_s8(qx1 + 16));
            int8x16_t xd = vcombine_s8(vld1_s8(qx0 + 24), vld1_s8(qx1 + 24));

            int32x4_t c01 = vdupq_n_s32(0);
            c01 = vmmlaq_s32(c01, w01_a, xa);
            c01 = vmmlaq_s32(c01, w01_b, xb);
            c01 = vmmlaq_s32(c01, w01_c, xc);
            c01 = vmmlaq_s32(c01, w01_d, xd);

            int32x4_t c23 = vdupq_n_s32(0);
            c23 = vmmlaq_s32(c23, w23_a, xa);
            c23 = vmmlaq_s32(c23, w23_b, xb);
            c23 = vmmlaq_s32(c23, w23_c, xc);
            c23 = vmmlaq_s32(c23, w23_d, xd);

            // c01 = [r0.t0, r0.t1, r1.t0, r1.t1], c23 = [r2.t0, r2.t1, r3.t0, r3.t1]
            int32x4_t st0 = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(acts[t].sum32[b] << 3));
            int32x4_t st1 = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(acts[t + 1].sum32[b] << 3));
            accf[t]     = vfmaq_f32(accf[t],     vcvtq_f32_s32(st0), vmulq_n_f32(dw, acts[t].s32[b]));
            accf[t + 1] = vfmaq_f32(accf[t + 1], vcvtq_f32_s32(st1), vmulq_n_f32(dw, acts[t + 1].s32[b]));
        }
        if (t < B) {
            const int8_t* qx = acts[t].q.data() + bo;
            int8x16_t x0 = vld1q_s8(qx);
            int8x16_t x1 = vld1q_s8(qx + 16);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, x0), w0h, x1);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, x0), w1h, x1);
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, x0), w2h, x1);
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, x0), w3h, x1);
            int32x4_t s = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vdupq_n_s32(acts[t].sum32[b] << 3));
            accf[t] = vfmaq_f32(accf[t], vcvtq_f32_s32(s), vmulq_n_f32(dw, acts[t].s32[b]));
        }
    }
    for (int t = 0; t < B; ++t) vst1q_f32(out + (size_t)t * out_stride, accf[t]);
}
#endif
#endif

static inline void dot4_batch8_q4_0_r4_q8(
    const uint8_t* __restrict__ tile,
    const ActQ8* __restrict__ acts,
    int B,
    float* __restrict__ out,
    int out_stride,
    int cols
) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10))
    if (B >= 2 && has_arm_i8mm()) {
        dot4_batch8_q4_0_r4_q8_i8mm(tile, acts, B, out, out_stride, cols);
        return;
    }
#endif
    const int nb = cols / 32;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t accf[8];
    for (int t = 0; t < B; ++t) accf[t] = vdupq_n_f32(0.0f);
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        __builtin_prefetch(p + 288, 0, 0);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t dw = vcvt_f32_f16(vld1_f16((const __fp16*)p));
#else
        float32x4_t dw = {
            fp16_to_fp32(load_u16(p + 0)), fp16_to_fp32(load_u16(p + 2)),
            fp16_to_fp32(load_u16(p + 4)), fp16_to_fp32(load_u16(p + 6))
        };
#endif
        uint8x16_t p0 = vld1q_u8(p + 8);
        uint8x16_t p1 = vld1q_u8(p + 24);
        uint8x16_t p2 = vld1q_u8(p + 40);
        uint8x16_t p3 = vld1q_u8(p + 56);
        int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), w0h = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
        int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), w1h = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
        int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), w2h = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
        int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), w3h = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));
        int bo = b * 32;
        for (int t = 0; t < B; ++t) {
            const int8_t* qx = acts[t].q.data() + bo;
            int8x16_t x0 = vld1q_s8(qx);
            int8x16_t x1 = vld1q_s8(qx + 16);
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, x0), w0h, x1);
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, x0), w1h, x1);
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, x0), w2h, x1);
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, x0), w3h, x1);
            int32x4_t s = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vdupq_n_s32(acts[t].sum32[b] << 3));
            accf[t] = vfmaq_f32(accf[t], vcvtq_f32_s32(s), vmulq_n_f32(dw, acts[t].s32[b]));
        }
    }
    for (int t = 0; t < B; ++t) vst1q_f32(out + (size_t)t * out_stride, accf[t]);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf[8];
    for (int t = 0; t < B; ++t) accf[t] = _mm_setzero_ps();
    const uint8_t* p = tile;
    for (int b = 0; b < nb; ++b, p += 72) {
        _mm_prefetch((const char*)(p + 288), _MM_HINT_T0);
#if defined(__F16C__)
        __m128 dw = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p));
#else
        __m128 dw = _mm_set_ps(
            fp16_to_fp32(load_u16(p + 6)), fp16_to_fp32(load_u16(p + 4)),
            fp16_to_fp32(load_u16(p + 2)), fp16_to_fp32(load_u16(p + 0))
        );
#endif
        auto unpack = [&](const uint8_t* qs) -> __m256i {
            __m128i v = _mm_loadu_si128((const __m128i*)qs);
            return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
        };
        __m256i u0 = unpack(p + 8);
        __m256i u1 = unpack(p + 24);
        __m256i u2 = unpack(p + 40);
        __m256i u3 = unpack(p + 56);
        int bo = b * 32;
        for (int t = 0; t < B; ++t) {
            __m256i x = _mm256_loadu_si256((const __m256i*)(acts[t].q.data() + bo));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
            __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0, x);
            __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1, x);
            __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u2, x);
            __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u3, x);
#else
            __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x), ones16);
            __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x), ones16);
            __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x), ones16);
            __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x), ones16);
#endif
            __m128i s = _mm_sub_epi32(hsum4_epi32_avx2(a0, a1, a2, a3), _mm_set1_epi32(acts[t].sum32[b] << 3));
            accf[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(dw, _mm_set1_ps(acts[t].s32[b])), accf[t]);
        }
    }
    for (int t = 0; t < B; ++t) _mm_storeu_ps(out + (size_t)t * out_stride, accf[t]);
#else
    for (int t = 0; t < B; ++t) {
        dot4_q4_0_r4_q8(tile, acts[t], cols, out + (size_t)t * out_stride);
    }
#endif
}

static inline float dot1_q4_0_q8(const uint8_t* __restrict__ wrow, const ActQ8& act, int cols) {
    const int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        float dw = fp16_to_fp32(load_u16(blk));
        uint8x16_t packed = vld1q_u8(blk + 2);
        int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(packed, mask_lo));
        int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(qx + b * 32));
        acc = vdotq_s32(acc, w1, vld1q_s8(qx + b * 32 + 16));
        int32_t s = vaddvq_s32(acc) - (sum32[b] << 3);
        sumf += (dw * sx[b]) * (float)s;
    }
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        float dw = fp16_to_fp32(load_u16(blk));
        __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
        __m256i u = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo), _mm_and_si128(p, mask_lo));
        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i prod32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
#else
        __m256i prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16);
#endif
        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod32), _mm256_extracti128_si256(prod32, 1));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
        int32_t s = _mm_cvtsi128_si32(sum128) - (sum32[b] << 3);
        sumf += (dw * sx[b]) * (float)s;
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        float dw = fp16_to_fp32(load_u16(blk));
        const uint8_t* qs = blk + 2;
        const int8_t* xb = qx + b * 32;
        int32_t s = 0;
        for (int j = 0; j < 16; ++j) {
            s += (int)(qs[j] & 0x0F) * xb[j] + (int)(qs[j] >> 4) * xb[j + 16];
        }
        sumf += (dw * sx[b]) * (float)(s - (sum32[b] << 3));
    }
#endif
    return sumf;
}

/* --- Q3_0 SIMD unpacking (32 x 3-bit values from 12 bytes, safe 8B+4B load) --- */
#if defined(__AVX2__)
static inline __m256i unpack_q3_32_avx2(const uint8_t* qs) {
    uint64_t lo8;
    uint32_t hi4;
    memcpy(&lo8, qs, 8);
    memcpy(&hi4, qs + 8, 4);
    __m128i raw = _mm_set_epi64x((int64_t)hi4, (int64_t)lo8);
    const __m128i shuf_g = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    __m128i g4 = _mm_shuffle_epi8(raw, shuf_g); // 4 x 24-bit groups in 4 u32 lanes
    const __m128i m7 = _mm_set1_epi32(7);
    __m128i lo16 = _mm_or_si128(
        _mm_or_si128(_mm_and_si128(g4, m7), _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 3), m7), 8)),
        _mm_or_si128(_mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 6), m7), 16), _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 9), m7), 24))
    );
    __m128i hi16 = _mm_or_si128(
        _mm_or_si128(_mm_and_si128(_mm_srli_epi32(g4, 12), m7), _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 15), m7), 8)),
        _mm_or_si128(_mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 18), m7), 16), _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(g4, 21), m7), 24))
    );
    return _mm256_set_m128i(_mm_unpackhi_epi32(lo16, hi16), _mm_unpacklo_epi32(lo16, hi16));
}
#endif

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
static inline void unpack_q3_32_neon(const uint8_t* qs, int8x16_t& out0, int8x16_t& out1) {
    uint32_t g[4];
    for (int i = 0; i < 4; ++i) {
        g[i] = (uint32_t)qs[i*3] | ((uint32_t)qs[i*3+1] << 8) | ((uint32_t)qs[i*3+2] << 16);
    }
    uint32x4_t g4 = vld1q_u32(g);
    uint32x4_t m7 = vdupq_n_u32(7);
    uint32x4_t lo16 = vorrq_u32(
        vorrq_u32(vandq_u32(g4, m7), vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 3), m7), 8)),
        vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 6), m7), 16), vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 9), m7), 24))
    );
    uint32x4_t hi16 = vorrq_u32(
        vorrq_u32(vandq_u32(vshrq_n_u32(g4, 12), m7), vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 15), m7), 8)),
        vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 18), m7), 16), vshlq_n_u32(vandq_u32(vshrq_n_u32(g4, 21), m7), 24))
    );
    out0 = vreinterpretq_s8_u32(vzip1q_u32(lo16, hi16));
    out1 = vreinterpretq_s8_u32(vzip2q_u32(lo16, hi16));
}
#endif

static inline void dot4_q3_0_q8(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const ActQ8& act,
    int cols,
    float* __restrict__ out4
) {
    const int nb = cols / 32;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t accf = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + b * 14;
        const uint8_t* b1 = w1 + b * 14;
        const uint8_t* b2 = w2 + b * 14;
        const uint8_t* b3 = w3 + b * 14;
        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
        int8x16_t w00, w01, w10, w11, w20, w21, w30, w31;
        unpack_q3_32_neon(b0 + 2, w00, w01);
        unpack_q3_32_neon(b1 + 2, w10, w11);
        unpack_q3_32_neon(b2 + 2, w20, w21);
        unpack_q3_32_neon(b3 + 2, w30, w31);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w00, x0), w01, x1);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w10, x0), w11, x1);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w20, x0), w21, x1);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w30, x0), w31, x1);
        int32x4_t s = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        s = vsubq_s32(s, vdupq_n_s32(sum32[b] << 2));
        float32x4_t dw = {
            fp16_to_fp32(load_u16(b0)),
            fp16_to_fp32(load_u16(b1)),
            fp16_to_fp32(load_u16(b2)),
            fp16_to_fp32(load_u16(b3))
        };
        accf = vfmaq_f32(accf, vcvtq_f32_s32(s), vmulq_n_f32(dw, sx[b]));
    }
    vst1q_f32(out4, accf);
#elif defined(__AVX2__)
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m128 accf = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + b * 14;
        const uint8_t* b1 = w1 + b * 14;
        const uint8_t* b2 = w2 + b * 14;
        const uint8_t* b3 = w3 + b * 14;
        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
        __m256i u0 = unpack_q3_32_avx2(b0 + 2);
        __m256i u1 = unpack_q3_32_avx2(b1 + 2);
        __m256i u2 = unpack_q3_32_avx2(b2 + 2);
        __m256i u3 = unpack_q3_32_avx2(b3 + 2);
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0, x);
        __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1, x);
        __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u2, x);
        __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u3, x);
#else
        __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x), ones16);
        __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x), ones16);
        __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x), ones16);
        __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x), ones16);
#endif
        __m128i s = hsum4_epi32_avx2(a0, a1, a2, a3);
        s = _mm_sub_epi32(s, _mm_set1_epi32(sum32[b] << 2));
#if defined(__F16C__)
        __m128 dw = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, load_u16(b3), load_u16(b2), load_u16(b1), load_u16(b0)));
#else
        __m128 dw = _mm_set_ps(
            fp16_to_fp32(load_u16(b3)),
            fp16_to_fp32(load_u16(b2)),
            fp16_to_fp32(load_u16(b1)),
            fp16_to_fp32(load_u16(b0))
        );
#endif
        accf = _mm_fmadd_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(dw, _mm_set1_ps(sx[b])), accf);
    }
    _mm_storeu_ps(out4, accf);
#else
    float f[4] = {0, 0, 0, 0};
    const uint8_t* ws[4] = {w0, w1, w2, w3};
    for (int b = 0; b < nb; ++b) {
        const int8_t* xb = qx + b * 32;
        float sxb = sx[b];
        int32_t sub = sum32[b] << 2;
        for (int k = 0; k < 4; ++k) {
            const uint8_t* blk = ws[k] + b * 14;
            float dw = fp16_to_fp32(load_u16(blk));
            const uint8_t* qs = blk + 2;
            int32_t s = 0;
            for (int g = 0; g < 4; ++g) {
                uint32_t bits = (uint32_t)qs[g * 3] | ((uint32_t)qs[g * 3 + 1] << 8) | ((uint32_t)qs[g * 3 + 2] << 16);
                const int8_t* xg = xb + g * 8;
                s += (int)((bits >>  0) & 7) * xg[0] + (int)((bits >>  3) & 7) * xg[1]
                   + (int)((bits >>  6) & 7) * xg[2] + (int)((bits >>  9) & 7) * xg[3]
                   + (int)((bits >> 12) & 7) * xg[4] + (int)((bits >> 15) & 7) * xg[5]
                   + (int)((bits >> 18) & 7) * xg[6] + (int)((bits >> 21) & 7) * xg[7];
            }
            f[k] += (dw * sxb) * (float)(s - sub);
        }
    }
    memcpy(out4, f, 16);
#endif
}

static inline float dot1_q3_0_q8(const uint8_t* __restrict__ wrow, const ActQ8& act, int cols) {
    const int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const int32_t* __restrict__ sum32 = act.sum32.data();
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        float dw = fp16_to_fp32(load_u16(blk));
        int8x16_t u0, u1;
        unpack_q3_32_neon(blk + 2, u0, u1);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), u0, vld1q_s8(qx + b * 32)), u1, vld1q_s8(qx + b * 32 + 16));
        int32_t s = vaddvq_s32(acc) - (sum32[b] << 2);
        sumf += (dw * sx[b]) * (float)s;
    }
#elif defined(__AVX2__)
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        float dw = fp16_to_fp32(load_u16(blk));
        __m256i u = unpack_q3_32_avx2(blk + 2);
        __m256i x = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i prod32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
#else
        __m256i prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16);
#endif
        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod32), _mm256_extracti128_si256(prod32, 1));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
        int32_t s = _mm_cvtsi128_si32(sum128) - (sum32[b] << 2);
        sumf += (dw * sx[b]) * (float)s;
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        float dw = fp16_to_fp32(load_u16(blk));
        const uint8_t* qs = blk + 2;
        const int8_t* xb = qx + b * 32;
        int32_t s = 0;
        for (int g = 0; g < 4; ++g) {
            uint32_t bits = (uint32_t)qs[g * 3] | ((uint32_t)qs[g * 3 + 1] << 8) | ((uint32_t)qs[g * 3 + 2] << 16);
            const int8_t* xg = xb + g * 8;
            s += (int)((bits >>  0) & 7) * xg[0] + (int)((bits >>  3) & 7) * xg[1]
               + (int)((bits >>  6) & 7) * xg[2] + (int)((bits >>  9) & 7) * xg[3]
               + (int)((bits >> 12) & 7) * xg[4] + (int)((bits >> 15) & 7) * xg[5]
               + (int)((bits >> 18) & 7) * xg[6] + (int)((bits >> 21) & 7) * xg[7];
        }
        sumf += (dw * sx[b]) * (float)(s - (sum32[b] << 2));
    }
#endif
    return sumf;
}

/* --- Q2_A64 SIMD --- */
#if defined(__AVX2__)
static inline void unpack_q2_64_avx2(const uint8_t* qs, __m256i& w0, __m256i& w1) {
    __m128i p = _mm_loadu_si128((const __m128i*)qs); // 16 bytes -> 64 x 2-bit values
    const __m128i m3 = _mm_set1_epi8(3);
    __m128i u0 = _mm_and_si128(p, m3);
    __m128i u1 = _mm_and_si128(_mm_srli_epi16(p, 2), m3);
    __m128i u2 = _mm_and_si128(_mm_srli_epi16(p, 4), m3);
    __m128i u3 = _mm_and_si128(_mm_srli_epi16(p, 6), m3);
    __m128i lo01 = _mm_unpacklo_epi8(u0, u1);
    __m128i hi01 = _mm_unpackhi_epi8(u0, u1);
    __m128i lo23 = _mm_unpacklo_epi8(u2, u3);
    __m128i hi23 = _mm_unpackhi_epi8(u2, u3);
    w0 = _mm256_set_m128i(_mm_unpackhi_epi16(lo01, lo23), _mm_unpacklo_epi16(lo01, lo23));
    w1 = _mm256_set_m128i(_mm_unpackhi_epi16(hi01, hi23), _mm_unpacklo_epi16(hi01, hi23));
}
#endif

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
static inline void unpack_q2_64_neon(const uint8_t* qs, int8x16_t out[4]) {
    uint8x16_t p = vld1q_u8(qs);
    uint8x16_t m3 = vdupq_n_u8(3);
    uint8x16_t u0 = vandq_u8(p, m3);
    uint8x16_t u1 = vandq_u8(vshrq_n_u8(p, 2), m3);
    uint8x16_t u2 = vandq_u8(vshrq_n_u8(p, 4), m3);
    uint8x16_t u3 = vshrq_n_u8(p, 6);
    uint8x16_t lo01 = vzip1q_u8(u0, u1);
    uint8x16_t hi01 = vzip2q_u8(u0, u1);
    uint8x16_t lo23 = vzip1q_u8(u2, u3);
    uint8x16_t hi23 = vzip2q_u8(u2, u3);
    out[0] = vreinterpretq_s8_u16(vzip1q_u16(vreinterpretq_u16_u8(lo01), vreinterpretq_u16_u8(lo23)));
    out[1] = vreinterpretq_s8_u16(vzip2q_u16(vreinterpretq_u16_u8(lo01), vreinterpretq_u16_u8(lo23)));
    out[2] = vreinterpretq_s8_u16(vzip1q_u16(vreinterpretq_u16_u8(hi01), vreinterpretq_u16_u8(hi23)));
    out[3] = vreinterpretq_s8_u16(vzip2q_u16(vreinterpretq_u16_u8(hi01), vreinterpretq_u16_u8(hi23)));
}
#endif

static inline float dot1_q2_a64_q8(const uint8_t* __restrict__ wrow, const ActQ8& act, int cols) {
    const int nb = cols / 64;
    float sumf = 0.0f;
    const int8_t* __restrict__ qx = act.q.data();
    const float*  __restrict__ sx = act.s32.data();
    const float*  __restrict__ sum64 = act.sum64.data();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 20;
        float dw = fp16_to_fp32(load_u16(blk));
        float mw = fp16_to_fp32(load_u16(blk + 2));
        int8x16_t wv[4];
        unpack_q2_64_neon(blk + 4, wv);
        const int8_t* xb = qx + b * 64;
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv[0], vld1q_s8(xb)), wv[1], vld1q_s8(xb + 16));
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv[2], vld1q_s8(xb + 32)), wv[3], vld1q_s8(xb + 48));
        int32_t s0 = vaddvq_s32(a0);
        int32_t s1 = vaddvq_s32(a1);
        sumf += mw * sum64[b] + dw * (sx[b * 2] * (float)s0 + sx[b * 2 + 1] * (float)s1);
    }
#elif defined(__AVX2__)
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 20;
        float dw = fp16_to_fp32(load_u16(blk));
        float mw = fp16_to_fp32(load_u16(blk + 2));
        __m256i u0, u1;
        unpack_q2_64_avx2(blk + 4, u0, u1);
        __m256i x0 = _mm256_loadu_si256((const __m256i*)(qx + b * 64));
        __m256i x1 = _mm256_loadu_si256((const __m256i*)(qx + b * 64 + 32));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
        __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0, x0);
        __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1, x1);
#else
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones16);
#endif
        __m128i sum_pair = hsum4_epi32_avx2(p0, p1, _mm256_setzero_si256(), _mm256_setzero_si256());
        int32_t s0 = _mm_cvtsi128_si32(sum_pair);
        int32_t s1 = _mm_extract_epi32(sum_pair, 1);
        sumf += mw * sum64[b] + dw * (sx[b * 2] * (float)s0 + sx[b * 2 + 1] * (float)s1);
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 20;
        float dw = fp16_to_fp32(load_u16(blk));
        float mw = fp16_to_fp32(load_u16(blk + 2));
        const uint8_t* qs = blk + 4;
        const int8_t* xb0 = qx + b * 64;
        const int8_t* xb1 = xb0 + 32;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 8; ++i) {
            uint8_t p = qs[i];
            s0 += (int)(p & 3) * xb0[i*4] + (int)((p>>2)&3) * xb0[i*4+1] + (int)((p>>4)&3) * xb0[i*4+2] + (int)((p>>6)&3) * xb0[i*4+3];
        }
        for (int i = 0; i < 8; ++i) {
            uint8_t p = qs[i + 8];
            s1 += (int)(p & 3) * xb1[i*4] + (int)((p>>2)&3) * xb1[i*4+1] + (int)((p>>4)&3) * xb1[i*4+2] + (int)((p>>6)&3) * xb1[i*4+3];
        }
        sumf += mw * sum64[b] + dw * (sx[b * 2] * (float)s0 + sx[b * 2 + 1] * (float)s1);
    }
#endif
    return sumf;
}


static inline void dot_batch8_q4_0_q8(
    const uint8_t* __restrict__ wrow,
    const ActQ8* __restrict__ acts,
    int B,
    float* __restrict__ out,
    int out_stride,
    int cols
) {
    const int nb = cols / 32;
    float sumf[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    if (B == 8) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            __builtin_prefetch(blk + 72, 0, 0);
            float dw = fp16_to_fp32(load_u16(blk));
            uint8x16_t packed = vld1q_u8(blk + 2);
            int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(packed, mask_lo));
            int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            int bo = b * 32;
            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[0].q.data() + bo)), w1, vld1q_s8(acts[0].q.data() + bo + 16));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[1].q.data() + bo)), w1, vld1q_s8(acts[1].q.data() + bo + 16));
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[2].q.data() + bo)), w1, vld1q_s8(acts[2].q.data() + bo + 16));
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[3].q.data() + bo)), w1, vld1q_s8(acts[3].q.data() + bo + 16));
            int32x4_t a4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[4].q.data() + bo)), w1, vld1q_s8(acts[4].q.data() + bo + 16));
            int32x4_t a5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[5].q.data() + bo)), w1, vld1q_s8(acts[5].q.data() + bo + 16));
            int32x4_t a6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[6].q.data() + bo)), w1, vld1q_s8(acts[6].q.data() + bo + 16));
            int32x4_t a7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(acts[7].q.data() + bo)), w1, vld1q_s8(acts[7].q.data() + bo + 16));
            int32x4_t sv0 = {acts[0].sum32[b], acts[1].sum32[b], acts[2].sum32[b], acts[3].sum32[b]};
            int32x4_t sv1 = {acts[4].sum32[b], acts[5].sum32[b], acts[6].sum32[b], acts[7].sum32[b]};
            int32x4_t sub0 = vshlq_n_s32(sv0, 3);
            int32x4_t sub1 = vshlq_n_s32(sv1, 3);
            int32x4_t s0 = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), sub0);
            int32x4_t s1 = vsubq_s32(vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)), sub1);
            float32x4_t sx0 = {acts[0].s32[b], acts[1].s32[b], acts[2].s32[b], acts[3].s32[b]};
            float32x4_t sx1 = {acts[4].s32[b], acts[5].s32[b], acts[6].s32[b], acts[7].s32[b]};
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s0), vmulq_n_f32(sx0, dw));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s1), vmulq_n_f32(sx1, dw));
        }
        vst1q_f32(sumf, acc0);
        vst1q_f32(sumf + 4, acc1);
    } else {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            __builtin_prefetch(blk + 72, 0, 0);
            float dw = fp16_to_fp32(load_u16(blk));
            uint8x16_t packed = vld1q_u8(blk + 2);
            int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(packed, mask_lo));
            int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            for (int t = 0; t < B; ++t) {
                const int8_t* qx = acts[t].q.data() + b * 32;
                int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(qx));
                acc = vdotq_s32(acc, w1, vld1q_s8(qx + 16));
                int32_t s = vaddvq_s32(acc) - (acts[t].sum32[b] << 3);
                sumf[t] += (dw * acts[t].s32[b]) * (float)s;
            }
        }
    }
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    if (B == 8) {
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            _mm_prefetch((const char*)(blk + 72), _MM_HINT_T0);
            __m128 vdw = _mm_set1_ps(fp16_to_fp32(load_u16(blk)));
            __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
            __m256i u = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo), _mm_and_si128(p, mask_lo));
            int bo = b * 32;
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
            __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[0].q.data() + bo)));
            __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[1].q.data() + bo)));
            __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[2].q.data() + bo)));
            __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[3].q.data() + bo)));
            __m256i a4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[4].q.data() + bo)));
            __m256i a5 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[5].q.data() + bo)));
            __m256i a6 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[6].q.data() + bo)));
            __m256i a7 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(acts[7].q.data() + bo)));
#else
            __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[0].q.data() + bo))), ones16);
            __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[1].q.data() + bo))), ones16);
            __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[2].q.data() + bo))), ones16);
            __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[3].q.data() + bo))), ones16);
            __m256i a4 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[4].q.data() + bo))), ones16);
            __m256i a5 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[5].q.data() + bo))), ones16);
            __m256i a6 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[6].q.data() + bo))), ones16);
            __m256i a7 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i*)(acts[7].q.data() + bo))), ones16);
#endif
            __m128i sub0 = _mm_slli_epi32(_mm_set_epi32(acts[3].sum32[b], acts[2].sum32[b], acts[1].sum32[b], acts[0].sum32[b]), 3);
            __m128i sub1 = _mm_slli_epi32(_mm_set_epi32(acts[7].sum32[b], acts[6].sum32[b], acts[5].sum32[b], acts[4].sum32[b]), 3);
            __m128i s0 = _mm_sub_epi32(hsum4_epi32_avx2(a0, a1, a2, a3), sub0);
            __m128i s1 = _mm_sub_epi32(hsum4_epi32_avx2(a4, a5, a6, a7), sub1);
            __m128 sx0 = _mm_set_ps(acts[3].s32[b], acts[2].s32[b], acts[1].s32[b], acts[0].s32[b]);
            __m128 sx1 = _mm_set_ps(acts[7].s32[b], acts[6].s32[b], acts[5].s32[b], acts[4].s32[b]);
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(s0), _mm_mul_ps(vdw, sx0), acc0);
            acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(s1), _mm_mul_ps(vdw, sx1), acc1);
        }
        _mm_storeu_ps(sumf, acc0);
        _mm_storeu_ps(sumf + 4, acc1);
    } else {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            float dw = fp16_to_fp32(load_u16(blk));
            __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
            __m256i u = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo), _mm_and_si128(p, mask_lo));
            for (int t = 0; t < B; ++t) {
                __m256i x = _mm256_loadu_si256((const __m256i*)(acts[t].q.data() + b * 32));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
                __m256i prod32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
#else
                __m256i prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16);
#endif
                __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod32), _mm256_extracti128_si256(prod32, 1));
                sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
                sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
                int32_t s = _mm_cvtsi128_si32(sum128) - (acts[t].sum32[b] << 3);
                sumf[t] += (dw * acts[t].s32[b]) * (float)s;
            }
        }
    }
#else
    for (int t = 0; t < B; ++t) sumf[t] = dot1_q4_0_q8(wrow, acts[t], cols);
#endif
    for (int t = 0; t < B; ++t) out[(size_t)t * out_stride] = sumf[t];
}

static inline void dot_batch8_q3_0_q8(
    const uint8_t* __restrict__ wrow,
    const ActQ8* __restrict__ acts,
    int B,
    float* __restrict__ out,
    int out_stride,
    int cols
) {
    const int nb = cols / 32;
    float sumf[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        float dw = fp16_to_fp32(load_u16(blk));
        int8x16_t u0, u1;
        unpack_q3_32_neon(blk + 2, u0, u1);
        for (int t = 0; t < B; ++t) {
            const int8_t* qx = acts[t].q.data() + b * 32;
            int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), u0, vld1q_s8(qx)), u1, vld1q_s8(qx + 16));
            int32_t s = vaddvq_s32(acc) - (acts[t].sum32[b] << 2);
            sumf[t] += (dw * acts[t].s32[b]) * (float)s;
        }
    }
#elif defined(__AVX2__)
#if !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        float dw = fp16_to_fp32(load_u16(blk));
        __m256i u = unpack_q3_32_avx2(blk + 2);
        for (int t = 0; t < B; ++t) {
            __m256i x = _mm256_loadu_si256((const __m256i*)(acts[t].q.data() + b * 32));
#if defined(__AVX512VL__) && defined(__AVX512VNNI__)
            __m256i prod32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
#else
            __m256i prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones16);
#endif
            __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod32), _mm256_extracti128_si256(prod32, 1));
            sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
            sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
            int32_t s = _mm_cvtsi128_si32(sum128) - (acts[t].sum32[b] << 2);
            sumf[t] += (dw * acts[t].s32[b]) * (float)s;
        }
    }
#else
    for (int t = 0; t < B; ++t) sumf[t] = dot1_q3_0_q8(wrow, acts[t], cols);
#endif
    for (int t = 0; t < B; ++t) out[(size_t)t * out_stride] = sumf[t];
}

static void dequant_row(const uint8_t* wrow, float* out, int cols, uint32_t qtype) {
    if (qtype == QT_Q4_0) {
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            float d = fp16_to_fp32(load_u16(blk));
            const uint8_t* qs = blk + 2;
            float* o = out + b * 32;
            for (int j = 0; j < 16; ++j) {
                o[j]      = d * ((int)(qs[j] & 0x0F) - 8);
                o[j + 16] = d * ((int)(qs[j] >> 4) - 8);
            }
        }
    } else if (qtype == QT_Q3_0) {
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 14;
            float d = fp16_to_fp32(load_u16(blk));
            const uint8_t* qs = blk + 2;
            float* o = out + b * 32;
            for (int g = 0; g < 4; ++g) {
                uint32_t bits = (uint32_t)qs[g * 3] | ((uint32_t)qs[g * 3 + 1] << 8) | ((uint32_t)qs[g * 3 + 2] << 16);
                for (int k = 0; k < 8; ++k) o[g * 8 + k] = d * ((int)((bits >> (3 * k)) & 7) - 4);
            }
        }
    } else {
        int nb = cols / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 20;
            float d = fp16_to_fp32(load_u16(blk));
            float m = fp16_to_fp32(load_u16(blk + 2));
            const uint8_t* qs = blk + 4;
            float* o = out + b * 64;
            for (int i = 0; i < 16; ++i) {
                uint8_t p = qs[i];
                o[i * 4 + 0] = m + d * (float)( p       & 3);
                o[i * 4 + 1] = m + d * (float)((p >> 2) & 3);
                o[i * 4 + 2] = m + d * (float)((p >> 4) & 3);
                o[i * 4 + 3] = m + d * (float)((p >> 6) & 3);
            }
        }
    }
}

/* ===================== Lock-Free Adaptive Spin-Wait Thread Pool ===================== */
struct alignas(64) LocalMax {
    float   val;
    int32_t id;
};

struct MatJob {
    const uint8_t* w;
    const ActQ8*   acts;      // array of `batch` ActQ8
    float*         out;       // for batch==1: [rows]; for batch>1: [batch, out_stride]
    int            batch;
    int            out_stride;
    int            rows;
    int            cols;
    uint32_t       qtype;
    size_t         rb;
    bool           argmax_mode;
    LocalMax*      local_max; // per-thread array [16] when argmax_mode==true
};

// Detect high-performance P-cores by reading sysfs max frequency (safe fallback on non-Linux/SELinux)
static std::vector<int> detect_p_cores() {
    std::vector<int> cores;
#if defined(__linux__)
    std::vector<std::pair<long, int>> freq_cpu;
    for (int cpu = 0; cpu < 64; ++cpu) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        long freq = 0;
        if (fscanf(f, "%ld", &freq) == 1 && freq > 0) {
            freq_cpu.push_back({freq, cpu});
        }
        fclose(f);
    }
    if (!freq_cpu.empty()) {
        std::sort(freq_cpu.begin(), freq_cpu.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        });
        for (const auto& fc : freq_cpu) cores.push_back(fc.second);
    }
#endif
    return cores;
}

static void pin_current_thread(int cpu_id) {
    const char* no_pin = getenv("PLAMO3_NO_PIN");
    if (no_pin && no_pin[0] == '1') return;
#if defined(__APPLE__)
    // iOS / Apple Silicon: sched_setaffinity is unavailable; use USER_INTERACTIVE QoS
    // so XNU schedules inference threads on P-cores (Avalanche/Everest/Coll) with top priority.
    (void)cpu_id;
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

struct ThreadPool {
    int n_threads = 1;
    std::vector<pthread_t> threads;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  cv_work = PTHREAD_COND_INITIALIZER;
    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<int>      next_row{0};
    std::atomic<int>      done_workers{0};
    MatJob job{};

    static void process_chunk_argmax(const MatJob& j, int r0, int r1, int tid) {
        const ActQ8& act = j.acts[0];
        float best_val = j.local_max[tid].val;
        int32_t best_id = j.local_max[tid].id;
        auto upd = [&](const float* vals, int base_r, int cnt) {
            for (int k = 0; k < cnt; ++k) {
                float v = vals[k];
                int32_t id = base_r + k;
                if (v > best_val || (v == best_val && id < best_id)) {
                    best_val = v;
                    best_id = id;
                }
            }
        };
        float tmp[8];
        int r = r0;
        if (j.qtype == QT_Q4_0_R4) {
            int r1_al = std::min(r1, j.rows & ~3);
            for (; r + 7 < r1_al; r += 8) {
                dot8_q4_0_r4_q8(j.w + (size_t)r * j.rb, 4 * j.rb, act, j.cols, tmp);
                upd(tmp, r, 8);
            }
            for (; r + 3 < r1_al; r += 4) {
                dot4_q4_0_r4_q8(j.w + (size_t)r * j.rb, act, j.cols, tmp);
                upd(tmp, r, 4);
            }
            for (; r < r1; ++r) {
                tmp[0] = dot1_q4_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                upd(tmp, r, 1);
            }
        } else if (j.qtype == QT_Q4_0) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            for (; r + 7 < r1; r += 8) {
                dot8_q4_0_q8(j.w + (size_t)r * j.rb, j.rb, act, j.cols, tmp);
                upd(tmp, r, 8);
            }
#endif
            for (; r + 3 < r1; r += 4) {
                const uint8_t* base = j.w + (size_t)r * j.rb;
                dot4_q4_0_q8(base, base + j.rb, base + 2 * j.rb, base + 3 * j.rb, act, j.cols, tmp);
                upd(tmp, r, 4);
            }
            for (; r < r1; ++r) {
                tmp[0] = dot1_q4_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                upd(tmp, r, 1);
            }
        } else if (j.qtype == QT_Q3_0) {
            for (; r + 3 < r1; r += 4) {
                const uint8_t* base = j.w + (size_t)r * j.rb;
                dot4_q3_0_q8(base, base + j.rb, base + 2 * j.rb, base + 3 * j.rb, act, j.cols, tmp);
                upd(tmp, r, 4);
            }
            for (; r < r1; ++r) {
                tmp[0] = dot1_q3_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                upd(tmp, r, 1);
            }
        } else {
            for (; r < r1; ++r) {
                tmp[0] = dot1_q2_a64_q8(j.w + (size_t)r * j.rb, act, j.cols);
                upd(tmp, r, 1);
            }
        }
        j.local_max[tid].val = best_val;
        j.local_max[tid].id  = best_id;
    }

    static void process_chunk(const MatJob& j, int r0, int r1, int tid = 0) {
        if (j.argmax_mode) {
            process_chunk_argmax(j, r0, r1, tid);
            return;
        }
        if (j.batch == 1) {
            const ActQ8& act = j.acts[0];
            int r = r0;
            if (j.qtype == QT_Q4_0_R4) {
                int r1_al = std::min(r1, j.rows & ~3);
                for (; r + 7 < r1_al; r += 8) {
                    dot8_q4_0_r4_q8(j.w + (size_t)r * j.rb, 4 * j.rb, act, j.cols, j.out + r);
                }
                for (; r + 3 < r1_al; r += 4) {
                    dot4_q4_0_r4_q8(j.w + (size_t)r * j.rb, act, j.cols, j.out + r);
                }
                for (; r < r1; ++r) {
                    j.out[r] = dot1_q4_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                }
            } else if (j.qtype == QT_Q4_0) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
                for (; r + 7 < r1; r += 8) {
                    dot8_q4_0_q8(j.w + (size_t)r * j.rb, j.rb, act, j.cols, j.out + r);
                }
#endif
                for (; r + 3 < r1; r += 4) {
                    const uint8_t* base = j.w + (size_t)r * j.rb;
                    dot4_q4_0_q8(base, base + j.rb, base + 2 * j.rb, base + 3 * j.rb, act, j.cols, j.out + r);
                }
                for (; r < r1; ++r) {
                    j.out[r] = dot1_q4_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                }
            } else if (j.qtype == QT_Q3_0) {
                for (; r + 3 < r1; r += 4) {
                    const uint8_t* base = j.w + (size_t)r * j.rb;
                    dot4_q3_0_q8(base, base + j.rb, base + 2 * j.rb, base + 3 * j.rb, act, j.cols, j.out + r);
                }
                for (; r < r1; ++r) {
                    j.out[r] = dot1_q3_0_q8(j.w + (size_t)r * j.rb, act, j.cols);
                }
            } else {
                for (; r < r1; ++r) {
                    j.out[r] = dot1_q2_a64_q8(j.w + (size_t)r * j.rb, act, j.cols);
                }
            }
        } else {
            // Batched GEMM: read each weight row once across all `j.batch` tokens!
            // Keep weight row hot in L1/L2 while sweeping tokens.
            for (int b0 = 0; b0 < j.batch; b0 += 8) {
                int bc = std::min(8, j.batch - b0);
                if (j.qtype == QT_Q4_0_R4) {
                    int r = r0;
                    int r1_al = std::min(r1, j.rows & ~3);
                    for (; r + 3 < r1_al; r += 4) {
                        dot4_batch8_q4_0_r4_q8(j.w + (size_t)r * j.rb, j.acts + b0, bc, j.out + (size_t)b0 * j.out_stride + r, j.out_stride, j.cols);
                    }
                    for (; r < r1; ++r) {
                        dot_batch8_q4_0_q8(j.w + (size_t)r * j.rb, j.acts + b0, bc, j.out + (size_t)b0 * j.out_stride + r, j.out_stride, j.cols);
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t* wrow = j.w + (size_t)r * j.rb;
                        if (j.qtype == QT_Q4_0) {
                            dot_batch8_q4_0_q8(wrow, j.acts + b0, bc, j.out + (size_t)b0 * j.out_stride + r, j.out_stride, j.cols);
                        } else if (j.qtype == QT_Q3_0) {
                            dot_batch8_q3_0_q8(wrow, j.acts + b0, bc, j.out + (size_t)b0 * j.out_stride + r, j.out_stride, j.cols);
                        } else {
                            for (int b = 0; b < bc; ++b) {
                                j.out[(size_t)(b0 + b) * j.out_stride + r] = dot1_q2_a64_q8(wrow, j.acts[b0 + b], j.cols);
                            }
                        }
                    }
                }
            }
        }
    }

    void steal_and_run(const MatJob& j) {
        const int chunk = (j.batch > 1) ? 16 : 64;
        for (;;) {
            int r0 = next_row.fetch_add(chunk, std::memory_order_relaxed);
            if (r0 >= j.rows) break;
            int r1 = std::min(r0 + chunk, j.rows);
            process_chunk(j, r0, r1);
        }
    }

    struct WorkerArg { ThreadPool* pool; int tid; };
    std::vector<WorkerArg> args;

    static void* worker_fn(void* p) {
        auto* wa = (WorkerArg*)p;
        ThreadPool* pool = wa->pool;
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = pool->epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                // Spin briefly (~50-100us) to avoid kernel futex sleep between layers
                for (int sp = 0; sp < 25000; ++sp) {
                    cpu_relax();
                    cur = pool->epoch.load(std::memory_order_acquire);
                    if (cur != seen || pool->stop.load(std::memory_order_relaxed)) break;
                }
                if (cur == seen && !pool->stop.load(std::memory_order_relaxed)) {
                    pthread_mutex_lock(&pool->mu);
                    while (!pool->stop.load(std::memory_order_relaxed) &&
                           pool->epoch.load(std::memory_order_acquire) == seen) {
                        pthread_cond_wait(&pool->cv_work, &pool->mu);
                    }
                    pthread_mutex_unlock(&pool->mu);
                    cur = pool->epoch.load(std::memory_order_acquire);
                }
            }
            if (pool->stop.load(std::memory_order_acquire)) return nullptr;
            seen = cur;
            MatJob j = pool->job;
            pool->steal_and_run(j);
            pool->done_workers.fetch_add(1, std::memory_order_release);
        }
    }

    void init(int nt) {
        n_threads = nt < 1 ? 1 : (nt > 16 ? 16 : nt);
        if (n_threads <= 1) return;
        threads.resize(n_threads - 1);
        args.resize(n_threads - 1);
        for (int i = 0; i < n_threads - 1; ++i) {
            args[i] = {this, i + 1};
            pthread_create(&threads[i], nullptr, worker_fn, &args[i]);
        }
    }

    void destroy() {
        if (n_threads <= 1) return;
        pthread_mutex_lock(&mu);
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        pthread_cond_broadcast(&cv_work);
        pthread_mutex_unlock(&mu);
        for (auto& t : threads) pthread_join(t, nullptr);
        threads.clear();
    }

    void run(const uint8_t* w, const ActQ8* acts, int batch, float* out, int out_stride, int rows, int cols, uint32_t qtype) {
        MatJob j{w, acts, out, batch, out_stride, rows, cols, qtype, row_bytes(cols, qtype), false, nullptr};
        if (n_threads <= 1 || (batch == 1 && rows < 256)) {
            process_chunk(j, 0, rows);
            return;
        }
        job = j;
        next_row.store(0, std::memory_order_relaxed);
        done_workers.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        // Only wake via condvar if any worker might be sleeping; harmless if spinning,
        // or we can broadcast unconditionally? No, mutex lock/broadcast defeats spin!
        // Instead, just do a quick trylock or wake? Actually workers sleep only after >100us idle.
        // We track nothing—let's check: if we only need cond_broadcast on first job after idle,
        // or simply call steal_and_run and wait. Wait: if a worker IS in pthread_cond_wait,
        // it WILL NOT wake unless we signal cv_work!
        // So we must ensure workers in cond_wait get woken!
        // Solution: atomic sleeping_count! Only lock+broadcast if sleeping_count > 0!
        // Let's keep it 100% deadlock-free below in `dispatch`.
        pthread_mutex_lock(&mu);
        pthread_cond_broadcast(&cv_work);
        pthread_mutex_unlock(&mu);

        steal_and_run(j);
        while (done_workers.load(std::memory_order_acquire) < n_threads - 1) {
            cpu_relax();
        }
    }
};

/* Let's refine ThreadPool so sleeping workers don't cause mutex overhead during hot decode! */
struct FastThreadPool {
    int n_threads = 1;
    std::vector<pthread_t> threads;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  cv_work = PTHREAD_COND_INITIALIZER;
    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<int>      next_row{0};
    std::atomic<int>      done_workers{0};
    std::atomic<int>      sleeping{0};
    MatJob job{};

    struct WorkerArg { FastThreadPool* pool; int tid; int cpu_id; };
    std::vector<WorkerArg> args;
    LocalMax local_max[16];

    // Guided Work-Stealing: shrinks chunk size near the tail (64->32->16->8, aligned to 8)
    // to eliminate big.LITTLE (X2 vs A710) straggler tail latency!
    void steal_and_run(const MatJob& j, int tid) {
        const int max_c = (j.batch > 1) ? 16 : 64;
        const int min_c = 8;
        for (;;) {
            int cur = next_row.load(std::memory_order_relaxed);
            if (cur >= j.rows) break;
            int rem = j.rows - cur;
            int chunk = rem / (n_threads * 2);
            chunk = (chunk + 7) & ~7;
            if (chunk < min_c) chunk = min_c;
            if (chunk > max_c) chunk = max_c;
            int r0 = next_row.fetch_add(chunk, std::memory_order_relaxed);
            if (r0 >= j.rows) break;
            int r1 = std::min(r0 + chunk, j.rows);
            ThreadPool::process_chunk(j, r0, r1, tid);
        }
    }

    static void* worker_fn(void* p) {
        auto* wa = (WorkerArg*)p;
        FastThreadPool* pool = wa->pool;
        #if defined(__APPLE__)
        pin_current_thread(wa->cpu_id);
#else
        if (wa->cpu_id >= 0) pin_current_thread(wa->cpu_id);
#endif
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = pool->epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int sp = 0; sp < 40000; ++sp) {
                    cpu_relax();
                    cur = pool->epoch.load(std::memory_order_acquire);
                    if (cur != seen || pool->stop.load(std::memory_order_relaxed)) break;
                }
                if (cur == seen && !pool->stop.load(std::memory_order_relaxed)) {
                    pthread_mutex_lock(&pool->mu);
                    pool->sleeping.fetch_add(1, std::memory_order_release);
                    while (!pool->stop.load(std::memory_order_relaxed) &&
                           pool->epoch.load(std::memory_order_acquire) == seen) {
                        pthread_cond_wait(&pool->cv_work, &pool->mu);
                    }
                    pool->sleeping.fetch_sub(1, std::memory_order_release);
                    pthread_mutex_unlock(&pool->mu);
                    cur = pool->epoch.load(std::memory_order_acquire);
                }
            }
            if (pool->stop.load(std::memory_order_acquire)) return nullptr;
            seen = cur;
            MatJob j = pool->job;
            pool->steal_and_run(j, wa->tid);
            pool->done_workers.fetch_add(1, std::memory_order_release);
        }
    }

    void init(int nt) {
        n_threads = nt < 1 ? 1 : (nt > 16 ? 16 : nt);
        const char* no_pin = getenv("PLAMO3_NO_PIN");
        std::vector<int> pcores = (no_pin && no_pin[0] == '1') ? std::vector<int>{} : detect_p_cores();
        if (!pcores.empty()) pin_current_thread(pcores[0]);
#if defined(__APPLE__)
        else pin_current_thread(-1);
#endif
        if (n_threads <= 1) return;
        threads.resize(n_threads - 1);
        args.resize(n_threads - 1);
        for (int i = 0; i < n_threads - 1; ++i) {
            int cid = ((size_t)(i + 1) < pcores.size()) ? pcores[i + 1] : -1;
            args[i] = {this, i + 1, cid};
            pthread_create(&threads[i], nullptr, worker_fn, &args[i]);
        }
    }

    void destroy() {
        if (n_threads <= 1) return;
        pthread_mutex_lock(&mu);
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        pthread_cond_broadcast(&cv_work);
        pthread_mutex_unlock(&mu);
        for (auto& t : threads) pthread_join(t, nullptr);
        threads.clear();
    }

    void matvec(const uint8_t* w, const ActQ8& act, float* out, int rows, int cols, uint32_t qtype) {
        run(w, &act, 1, out, rows, rows, cols, qtype, false);
    }

    int32_t matvec_argmax(const uint8_t* w, const ActQ8& act, int rows, int cols, uint32_t qtype) {
        for (int t = 0; t < n_threads; ++t) {
            local_max[t].val = -1e38f;
            local_max[t].id  = 0;
        }
        run(w, &act, 1, nullptr, rows, rows, cols, qtype, true);
        float best_val = local_max[0].val;
        int32_t best_id = local_max[0].id;
        for (int t = 1; t < n_threads; ++t) {
            if (local_max[t].val > best_val || (local_max[t].val == best_val && local_max[t].id < best_id)) {
                best_val = local_max[t].val;
                best_id  = local_max[t].id;
            }
        }
        return best_id;
    }

    void matmul_batch(const uint8_t* w, const ActQ8* acts, int batch, float* out, int out_stride, int rows, int cols, uint32_t qtype) {
        run(w, acts, batch, out, out_stride, rows, cols, qtype, false);
    }

    void run(const uint8_t* w, const ActQ8* acts, int batch, float* out, int out_stride, int rows, int cols, uint32_t qtype, bool argmax_mode) {
        MatJob j{w, acts, out, batch, out_stride, rows, cols, qtype, row_bytes(cols, qtype), argmax_mode, argmax_mode ? local_max : nullptr};
        if (n_threads <= 1 || (batch == 1 && rows < 256)) {
            ThreadPool::process_chunk(j, 0, rows, 0);
            return;
        }
        job = j;
        next_row.store(0, std::memory_order_relaxed);
        done_workers.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        if (sleeping.load(std::memory_order_acquire) > 0) {
            pthread_mutex_lock(&mu);
            pthread_cond_broadcast(&cv_work);
            pthread_mutex_unlock(&mu);
        }
        steal_and_run(j, 0);
        while (done_workers.load(std::memory_order_acquire) < n_threads - 1) {
            cpu_relax();
        }
    }
};

/* ===================== Exact PLaMo 3 Unigram Viterbi Tokenizer ===================== */
struct TrieNode {
    int32_t token_id = -1;
    int64_t score = -20000000LL;
    uint32_t child_start = 0;
    uint16_t child_count = 0;
};

struct Tokenizer {
    std::vector<std::string> pieces;
    std::vector<uint8_t>     flags;
    int32_t                  byte_ids[256];
    std::unordered_map<std::string, int32_t> special_map;

    struct Edge { uint8_t ch; uint32_t next; };
    std::vector<TrieNode> nodes;
    std::vector<Edge>     edges;
    int max_tok_bytes = 0;

    bool load(const uint8_t* blob, size_t blob_size) {
        if (blob_size < 4 + 256 * 4) return false;
        const uint8_t* p = blob;
        uint32_t n;
        memcpy(&n, p, 4); p += 4;
        memcpy(byte_ids, p, 256 * 4); p += 256 * 4;

        pieces.resize(n);
        flags.resize(n);

        struct TempNode {
            int32_t token_id = -1;
            int64_t score = -20000000LL;
            std::vector<std::pair<uint8_t, uint32_t>> ch;
        };
        std::vector<TempNode> tnodes(1);

        for (uint32_t i = 0; i < n; ++i) {
            float score;
            uint16_t len;
            uint8_t fl, pad;
            memcpy(&score, p, 4); p += 4;
            memcpy(&len, p, 2);   p += 2;
            fl = *p++; pad = *p++; (void)pad;
            pieces[i].assign((const char*)p, len);
            p += len;
            flags[i] = fl;

            if (fl == 1) {
                special_map[pieces[i]] = (int32_t)i;
                continue;
            }
            if (fl == 2 || len == 0) continue;

            if ((int)len > max_tok_bytes) max_tok_bytes = (int)len;
            uint32_t cur = 0;
            for (uint16_t k = 0; k < len; ++k) {
                uint8_t c = (uint8_t)pieces[i][k];
                uint32_t nxt = 0;
                for (auto& kv : tnodes[cur].ch) {
                    if (kv.first == c) { nxt = kv.second; break; }
                }
                if (nxt == 0) {
                    nxt = (uint32_t)tnodes.size();
                    tnodes[cur].ch.push_back({c, nxt});
                    tnodes.emplace_back();
                }
                cur = nxt;
            }
            tnodes[cur].token_id = (int32_t)i;
            tnodes[cur].score = (int64_t)llround((double)score * 1e4);
        }

        nodes.resize(tnodes.size());
        size_t total_edges = 0;
        for (auto& tn : tnodes) total_edges += tn.ch.size();
        edges.reserve(total_edges);
        for (size_t i = 0; i < tnodes.size(); ++i) {
            auto& ch = tnodes[i].ch;
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            nodes[i].token_id = tnodes[i].token_id;
            nodes[i].score = tnodes[i].score;
            nodes[i].child_start = (uint32_t)edges.size();
            nodes[i].child_count = (uint16_t)ch.size();
            for (auto& kv : ch) edges.push_back({kv.first, kv.second});
        }
        return true;
    }

    inline uint32_t step(uint32_t node, uint8_t c) const {
        const auto& nd = nodes[node];
        uint32_t lo = nd.child_start;
        uint32_t hi = lo + nd.child_count;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (edges[mid].ch < c) lo = mid + 1;
            else hi = mid;
        }
        if (lo < nd.child_start + nd.child_count && edges[lo].ch == c) return edges[lo].next;
        return 0;
    }

    static inline int utf8_char_len(uint8_t b) {
        if ((b & 0x80) == 0) return 1;
        if ((b & 0xE0) == 0xC0) return 2;
        if ((b & 0xF0) == 0xE0) return 3;
        if ((b & 0xF8) == 0xF0) return 4;
        return 1;
    }

    void encode_segment(const char* s, size_t n, std::vector<int32_t>& out) const {
        if (n == 0) return;
        const int64_t INF = (1LL << 60);
        const int64_t UNK_COST = 10000000LL;
        std::vector<int64_t> dp(n + 1, INF);
        std::vector<int32_t> best_id(n + 1, -1);
        std::vector<int32_t> best_len(n + 1, 1);
        dp[n] = 0;

        for (int i = (int)n - 1; i >= 0; --i) {
            int clen = utf8_char_len((uint8_t)s[i]);
            if (i + clen > (int)n) clen = 1;
            dp[i] = dp[i + clen] + UNK_COST;
            best_id[i] = -1;
            best_len[i] = clen;

            uint32_t cur = 0;
            int lim = std::min((int)n, i + max_tok_bytes);
            for (int j = i; j < lim; ++j) {
                cur = step(cur, (uint8_t)s[j]);
                if (cur == 0) break;
                if (nodes[cur].token_id >= 0) {
                    int len = j - i + 1;
                    int64_t cost = dp[i + len] - nodes[cur].score;
                    if (cost < dp[i] || (cost == dp[i] && len > best_len[i])) {
                        dp[i] = cost;
                        best_id[i] = nodes[cur].token_id;
                        best_len[i] = len;
                    }
                }
            }
        }

        size_t pos = 0;
        while (pos < n) {
            if (best_id[pos] >= 0) {
                out.push_back(best_id[pos]);
                pos += (size_t)best_len[pos];
            } else {
                int clen = best_len[pos];
                for (int k = 0; k < clen && pos + k < n; ++k) {
                    out.push_back(byte_ids[(uint8_t)s[pos + k]]);
                }
                pos += (size_t)clen;
            }
        }
    }

    void encode_plain(const char* text, size_t n, std::vector<int32_t>& out) const {
        size_t i = 0;
        size_t seg_start = 0;
        while (i < n) {
            if (text[i] == ' ') {
                size_t j = i;
                while (j < n && text[j] == ' ') j++;
                if (j - i >= 2) {
                    encode_segment(text + seg_start, i - seg_start, out);
                    encode_segment(text + i, j - i, out);
                    seg_start = j;
                    i = j;
                    continue;
                }
            }
            int clen = utf8_char_len((uint8_t)text[i]);
            if (i + clen <= n) {
                size_t j = i + clen;
                int count = 1;
                while (j + clen <= n && memcmp(text + i, text + j, clen) == 0) {
                    j += clen;
                    count++;
                }
                if (count >= 4) {
                    encode_segment(text + seg_start, i - seg_start, out);
                    encode_segment(text + i, j - i, out);
                    seg_start = j;
                    i = j;
                    continue;
                }
            }
            i += (size_t)clen;
        }
        if (seg_start < n) {
            encode_segment(text + seg_start, n - seg_start, out);
        }
    }

    void encode(const std::string& text, std::vector<int32_t>& out) const {
        size_t pos = 0;
        while (pos < text.size()) {
            size_t st = text.find("<|plamo:", pos);
            if (st == std::string::npos) {
                encode_plain(text.data() + pos, text.size() - pos, out);
                break;
            }
            size_t en = text.find("|>", st + 8);
            if (en == std::string::npos || en - st > 72) {
                encode_plain(text.data() + pos, text.size() - pos, out);
                break;
            }
            if (st > pos) encode_plain(text.data() + pos, st - pos, out);
            std::string sp = text.substr(st, en + 2 - st);
            auto it = special_map.find(sp);
            if (it != special_map.end()) out.push_back(it->second);
            else encode_plain(sp.data(), sp.size(), out);
            pos = en + 2;
        }
    }

    static inline int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= pieces.size()) return "";
        if (flags[id] == 2) {
            const std::string& p = pieces[id];
            if (p.size() >= 5) {
                char c = (char)((hex_val(p[3]) << 4) | hex_val(p[4]));
                return std::string(&c, 1);
            }
            return "";
        }
        if (flags[id] == 1) return "";
        return pieces[id];
    }
};

/* ===================== Model Layer Pointers ===================== */
struct LayerWeights {
    const float*   pre_mixer_norm;
    const float*   q_norm;
    const float*   k_norm;
    const uint8_t* qkv_proj;
    const uint8_t* o_proj;
    const float*   post_mixer_norm;
    const float*   pre_mlp_norm;
    const uint8_t* gate_up_proj;
    const uint8_t* down_proj;
    const float*   post_mlp_norm;
};

/* ===================== INT8 Quantized KV Cache ===================== */
struct LayerKV {
    bool is_full = false;
    int  capacity = 0;
    std::vector<int8_t> k_q;   // [capacity, head_dim]
    std::vector<float>  k_s;   // [capacity]
    std::vector<int8_t> v_q;   // [capacity, head_dim]
    std::vector<float>  v_s;   // [capacity]
};

static inline void quantize_vec_q8(const float* __restrict__ src, int n, int8_t* __restrict__ dst, float* out_scale) {
#if defined(__AVX2__)
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src + i), abs_mask));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float amax = _mm_cvtss_f32(m128);
    float d = amax * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_scale = d;
    const __m256 vid = _mm256_set1_ps(id);
    const __m256 vmin_q = _mm256_set1_ps(-127.0f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);
    for (int i = 0; i < n; i += 32) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i),      vid), vmin_q), vmax_q));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8),  vid), vmin_q), vmax_q));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i + 16), vid), vmin_q), vmax_q));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i + 24), vid), vmin_q), vmax_q));
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i*)(dst + i), p8);
    }
#elif defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    }
    float amax = vmaxvq_f32(vmax);
    float d = amax * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_scale = d;
    const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
    const float32x4_t vmax_q = vdupq_n_f32(127.0f);
    for (int i = 0; i < n; i += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(vld1q_f32(src + i),      id), vmax_q), vmin_q));
        int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(vld1q_f32(src + i + 4),  id), vmax_q), vmin_q));
        int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(vld1q_f32(src + i + 8),  id), vmax_q), vmin_q));
        int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(vld1q_f32(src + i + 12), id), vmax_q), vmin_q));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    }
#else
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float d = amax * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_scale = d;
    for (int i = 0; i < n; ++i) {
        int v = (int)lrintf(src[i] * id);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        dst[i] = (int8_t)v;
    }
#endif
}

static inline void rms_norm(const float* x, const float* __restrict__ w, float* out, int n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__)
    __m256 vss = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(v, v, vss);
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vss), _mm256_extractf128_ps(vss, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    ss = _mm_cvtss_f32(s128);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#elif defined(__ARM_NEON)
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, v, v);
    }
    ss = vaddvq_f32(vss);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
#else
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
}

static inline void vec_add(float* __restrict__ dst, const float* __restrict__ src, int n) {
#if defined(__AVX2__)
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#else
    for (int i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

static inline void silu_mul(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 neg_g = _mm256_sub_ps(zero, g);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(neg_g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
#elif defined(__ARM_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        float32x4_t denom = vaddq_f32(one, fast_exp_neon(vnegq_f32(g)));
        float32x4_t sig = vdivq_f32(one, denom);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(g, sig), u));
    }
#else
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
#endif
}


/* ===================== Fused Operators (Zero Intermediate RAM Round-Trip) ===================== */
static inline void quantize_block32_q8(const float* __restrict__ xb, int8_t* __restrict__ qout, float* out_s, int32_t* out_sum) {
#if defined(__AVX2__)
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin_q = _mm256_set1_ps(-127.0f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);
    __m256 v0 = _mm256_loadu_ps(xb);
    __m256 v1 = _mm256_loadu_ps(xb + 8);
    __m256 v2 = _mm256_loadu_ps(xb + 16);
    __m256 v3 = _mm256_loadu_ps(xb + 24);
    __m256 m = _mm256_max_ps(
        _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
        _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask))
    );
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float d = _mm_cvtss_f32(m128) * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_s = d;
    __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, vid), vmin_q), vmax_q));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, vid), vmin_q), vmax_q));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, vid), vmin_q), vmax_q));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, vid), vmin_q), vmax_q));
    __m256i isum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(isum), _mm256_extracti128_si256(isum, 1));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    *out_sum = _mm_cvtsi128_si32(s128);
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    _mm256_storeu_si256((__m256i*)qout, _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8));
#elif defined(__ARM_NEON)
    const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
    const float32x4_t vmax_q = vdupq_n_f32(127.0f);
    float32x4_t v0 = vld1q_f32(xb),      v1 = vld1q_f32(xb + 4);
    float32x4_t v2 = vld1q_f32(xb + 8),  v3 = vld1q_f32(xb + 12);
    float32x4_t v4 = vld1q_f32(xb + 16), v5 = vld1q_f32(xb + 20);
    float32x4_t v6 = vld1q_f32(xb + 24), v7 = vld1q_f32(xb + 28);
    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
    float d = vmaxvq_f32(vmaxq_f32(m0, m1)) * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_s = d;
    int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v0, id), vmax_q), vmin_q));
    int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v1, id), vmax_q), vmin_q));
    int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v2, id), vmax_q), vmin_q));
    int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v3, id), vmax_q), vmin_q));
    int32x4_t q4 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v4, id), vmax_q), vmin_q));
    int32x4_t q5 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v5, id), vmax_q), vmin_q));
    int32x4_t q6 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v6, id), vmax_q), vmin_q));
    int32x4_t q7 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_n_f32(v7, id), vmax_q), vmin_q));
    *out_sum = vaddvq_s32(vaddq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)),
                                    vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7))));
    int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
    int16x8_t h2 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
    int16x8_t h3 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
    vst1q_s8(qout,      vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    vst1q_s8(qout + 16, vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3)));
#else
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
    float d = amax * (1.0f / 127.0f);
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_s = d;
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) {
        int v = (int)lrintf(xb[i] * id);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        qout[i] = (int8_t)v;
        s += v;
    }
    *out_sum = s;
#endif
}

static inline void rms_norm_quantize_q8(const float* __restrict__ x, const float* __restrict__ w, int n, float eps, ActQ8& act, bool need_sum64) {
    act.ensure(n);
    float ss = 0.0f;
#if defined(__AVX2__)
    __m256 vss = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); vss = _mm256_fmadd_ps(v, v, vss); }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vss), _mm256_extractf128_ps(vss, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    ss = _mm_cvtss_f32(s128);
#elif defined(__ARM_NEON)
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) { float32x4_t v = vld1q_f32(x + i); vss = vfmaq_f32(vss, v, v); }
    ss = vaddvq_f32(vss);
#else
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
#endif
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const int nb32 = n / 32;
    alignas(32) float tmp[32];
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        const float* wb = w + b * 32;
#if defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv);
        for (int i = 0; i < 32; i += 8) {
            _mm256_store_ps(tmp + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + i), vinv), _mm256_loadu_ps(wb + i)));
        }
#elif defined(__ARM_NEON)
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < 32; i += 4) {
            vst1q_f32(tmp + i, vmulq_f32(vmulq_f32(vld1q_f32(xb + i), vinv), vld1q_f32(wb + i)));
        }
#else
        for (int i = 0; i < 32; ++i) tmp[i] = xb[i] * inv * wb[i];
#endif
        quantize_block32_q8(tmp, act.q.data() + b * 32, &act.s32[b], &act.sum32[b]);
        if (need_sum64) {
            float bs = 0.0f;
            for (int i = 0; i < 32; ++i) bs += tmp[i];
            if ((b & 1) == 0) act.sum64[b >> 1] = bs;
            else act.sum64[b >> 1] += bs;
        }
    }
}

static inline void silu_mul_quantize_q8(const float* __restrict__ gate, const float* __restrict__ up, int n, ActQ8& act, bool need_sum64) {
    act.ensure(n);
    const int nb32 = n / 32;
    alignas(32) float tmp[32];
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
#elif defined(__ARM_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
#endif
    for (int b = 0; b < nb32; ++b) {
        const float* gb = gate + b * 32;
        const float* ub = up + b * 32;
#if defined(__AVX2__)
        for (int i = 0; i < 32; i += 8) {
            __m256 g = _mm256_loadu_ps(gb + i);
            __m256 u = _mm256_loadu_ps(ub + i);
            __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, g))));
            _mm256_store_ps(tmp + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < 32; i += 4) {
            float32x4_t g = vld1q_f32(gb + i);
            float32x4_t u = vld1q_f32(ub + i);
            float32x4_t sig = vdivq_f32(one, vaddq_f32(one, fast_exp_neon(vnegq_f32(g))));
            vst1q_f32(tmp + i, vmulq_f32(vmulq_f32(g, sig), u));
        }
#else
        for (int i = 0; i < 32; ++i) {
            float g = gb[i];
            tmp[i] = (g / (1.0f + expf(-g))) * ub[i];
        }
#endif
        quantize_block32_q8(tmp, act.q.data() + b * 32, &act.s32[b], &act.sum32[b]);
        if (need_sum64) {
            float bs = 0.0f;
            for (int i = 0; i < 32; ++i) bs += tmp[i];
            if ((b & 1) == 0) act.sum64[b >> 1] = bs;
            else act.sum64[b >> 1] += bs;
        }
    }
}

static inline void mqa_attention_token(
    const float* __restrict__ q_ptr,
    const LayerKV& lkv,
    int NH,
    int HD,
    int pos,
    int window_size,
    float* __restrict__ attn_out,
    float* __restrict__ /*scores_buf unused: single-pass online softmax*/
) {
    int start_pos = lkv.is_full ? 0 : std::max(0, pos - window_size + 1);
    int att_len = pos - start_pos + 1;
    float inv_sqrt_d = 1.0f / sqrtf((float)HD);

    int sl0 = start_pos % lkv.capacity;
    int len0 = std::min(att_len, lkv.capacity - sl0);
    int len1 = att_len - len0;

    int8_t q_q8[16 * 128];
    float  q_s[16];
    for (int hd = 0; hd < NH; ++hd) {
        quantize_vec_q8(q_ptr + hd * HD, HD, q_q8 + hd * HD, &q_s[hd]);
    }

    // Single-pass Online Softmax (FlashAttention-style) tiled 4 Q-heads at a time:
    // Zero reads/writes to scores_buf; K and V loaded once per 4 Q-heads!
    for (int hd0 = 0; hd0 < NH; hd0 += 4) {
        int nh_blk = std::min(4, NH - hd0);
        float max_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float sum_e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float* __restrict__ oh[4];
        for (int h = 0; h < nh_blk; ++h) {
            oh[h] = attn_out + (hd0 + h) * HD;
            memset(oh[h], 0, sizeof(float) * HD);
        }

        auto process_span = [&](int sl_base, int span_len) {
            for (int i = 0; i < span_len; ++i) {
                int sl = sl_base + i;
                const int8_t* __restrict__ kq = lkv.k_q.data() + (size_t)sl * HD;
                const int8_t* __restrict__ vq = lkv.v_q.data() + (size_t)sl * HD;
                float ks_invd = lkv.k_s[sl] * inv_sqrt_d;
                float vs = lkv.v_s[sl];

                float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int h = 0; h < nh_blk; ++h) {
                    const int8_t* __restrict__ qh = q_q8 + (hd0 + h) * HD;
                    int32_t dot = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
                    int32x4_t acc = vdupq_n_s32(0);
                    for (int d = 0; d < HD; d += 16) {
                        acc = vdotq_s32(acc, vld1q_s8(qh + d), vld1q_s8(kq + d));
                    }
                    dot = vaddvq_s32(acc);
#elif defined(__AVX2__)
                    const __m256i ones16 = _mm256_set1_epi16(1);
                    __m256i acc = _mm256_setzero_si256();
                    for (int d = 0; d < HD; d += 32) {
                        __m256i qv = _mm256_loadu_si256((const __m256i*)(qh + d));
                        __m256i kv = _mm256_loadu_si256((const __m256i*)(kq + d));
                        __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(kv, kv), _mm256_sign_epi8(qv, kv));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
                    }
                    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
                    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
                    dot = _mm_cvtsi128_si32(s128);
#else
                    for (int d = 0; d < HD; ++d) dot += (int)qh[d] * (int)kq[d];
#endif
                    float sc = (float)dot * q_s[hd0 + h] * ks_invd;
                    if (sc > max_s[h]) {
                        float alpha = (sum_e[h] > 0.0f) ? expf(max_s[h] - sc) : 0.0f;
                        max_s[h] = sc;
                        sum_e[h] = sum_e[h] * alpha + 1.0f;
                        if (alpha > 0.0f) {
                            float* o = oh[h];
#if defined(__AVX2__)
                            __m256 va = _mm256_set1_ps(alpha);
                            for (int d = 0; d < HD; d += 8) _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(o + d), va));
#elif defined(__ARM_NEON)
                            float32x4_t va = vdupq_n_f32(alpha);
                            for (int d = 0; d < HD; d += 4) vst1q_f32(o + d, vmulq_f32(vld1q_f32(o + d), va));
#else
                            for (int d = 0; d < HD; ++d) o[d] *= alpha;
#endif
                        }
                        w[h] = vs;
                    } else {
                        float e = expf(sc - max_s[h]);
                        sum_e[h] += e;
                        w[h] = e * vs;
                    }
                }

#if defined(__AVX2__)
                __m256 vw0 = _mm256_set1_ps(w[0]);
                __m256 vw1 = _mm256_set1_ps(w[1]);
                __m256 vw2 = _mm256_set1_ps(w[2]);
                __m256 vw3 = _mm256_set1_ps(w[3]);
                for (int d = 0; d < HD; d += 8) {
                    __m128i vi8 = _mm_loadl_epi64((const __m128i*)(vq + d));
                    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi8));
                    _mm256_storeu_ps(oh[0] + d, _mm256_fmadd_ps(vw0, vf, _mm256_loadu_ps(oh[0] + d)));
                    if (nh_blk > 1) _mm256_storeu_ps(oh[1] + d, _mm256_fmadd_ps(vw1, vf, _mm256_loadu_ps(oh[1] + d)));
                    if (nh_blk > 2) _mm256_storeu_ps(oh[2] + d, _mm256_fmadd_ps(vw2, vf, _mm256_loadu_ps(oh[2] + d)));
                    if (nh_blk > 3) _mm256_storeu_ps(oh[3] + d, _mm256_fmadd_ps(vw3, vf, _mm256_loadu_ps(oh[3] + d)));
                }
#elif defined(__ARM_NEON)
                float32x4_t vw0 = vdupq_n_f32(w[0]);
                float32x4_t vw1 = vdupq_n_f32(w[1]);
                float32x4_t vw2 = vdupq_n_f32(w[2]);
                float32x4_t vw3 = vdupq_n_f32(w[3]);
                for (int d = 0; d < HD; d += 8) {
                    int16x8_t vi16 = vmovl_s8(vld1_s8(vq + d));
                    float32x4_t vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vi16)));
                    float32x4_t vf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vi16)));
                    vst1q_f32(oh[0] + d,     vfmaq_f32(vld1q_f32(oh[0] + d),     vw0, vf0));
                    vst1q_f32(oh[0] + d + 4, vfmaq_f32(vld1q_f32(oh[0] + d + 4), vw0, vf1));
                    if (nh_blk > 1) {
                        vst1q_f32(oh[1] + d,     vfmaq_f32(vld1q_f32(oh[1] + d),     vw1, vf0));
                        vst1q_f32(oh[1] + d + 4, vfmaq_f32(vld1q_f32(oh[1] + d + 4), vw1, vf1));
                    }
                    if (nh_blk > 2) {
                        vst1q_f32(oh[2] + d,     vfmaq_f32(vld1q_f32(oh[2] + d),     vw2, vf0));
                        vst1q_f32(oh[2] + d + 4, vfmaq_f32(vld1q_f32(oh[2] + d + 4), vw2, vf1));
                    }
                    if (nh_blk > 3) {
                        vst1q_f32(oh[3] + d,     vfmaq_f32(vld1q_f32(oh[3] + d),     vw3, vf0));
                        vst1q_f32(oh[3] + d + 4, vfmaq_f32(vld1q_f32(oh[3] + d + 4), vw3, vf1));
                    }
                }
#else
                for (int d = 0; d < HD; ++d) {
                    float vf = (float)vq[d];
                    oh[0][d] += w[0] * vf;
                    if (nh_blk > 1) oh[1][d] += w[1] * vf;
                    if (nh_blk > 2) oh[2][d] += w[2] * vf;
                    if (nh_blk > 3) oh[3][d] += w[3] * vf;
                }
#endif
            }
        };

        process_span(sl0, len0);
        if (len1 > 0) process_span(0, len1);

        for (int h = 0; h < nh_blk; ++h) {
            float inv_sum = (sum_e[h] > 0.0f) ? (1.0f / sum_e[h]) : 0.0f;
            float* o = oh[h];
#if defined(__AVX2__)
            __m256 vi = _mm256_set1_ps(inv_sum);
            for (int d = 0; d < HD; d += 8) _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(o + d), vi));
#elif defined(__ARM_NEON)
            float32x4_t vi = vdupq_n_f32(inv_sum);
            for (int d = 0; d < HD; d += 4) vst1q_f32(o + d, vmulq_f32(vld1q_f32(o + d), vi));
#else
            for (int d = 0; d < HD; ++d) o[d] *= inv_sum;
#endif
        }
    }
}

static inline int32_t fast_argmax(const float* __restrict__ logits, uint32_t n) {
    int32_t best_id = 0;
    float best_val = logits[0];
    uint32_t i = 1;
#if defined(__AVX2__)
    if (n >= 16) {
        __m256 vbest = _mm256_loadu_ps(logits);
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i vcur = vidx;
        const __m256i vstep = _mm256_set1_epi32(8);
        uint32_t lim = n & ~7u;
        for (i = 8; i < lim; i += 8) {
            vcur = _mm256_add_epi32(vcur, vstep);
            __m256 v = _mm256_loadu_ps(logits + i);
            __m256 cmp = _mm256_cmp_ps(v, vbest, _CMP_GT_OQ);
            vbest = _mm256_blendv_ps(vbest, v, cmp);
            vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(cmp));
        }
        float b_arr[8];
        int32_t i_arr[8];
        _mm256_storeu_ps(b_arr, vbest);
        _mm256_storeu_si256((__m256i*)i_arr, vidx);
        best_val = b_arr[0];
        best_id = i_arr[0];
        for (int k = 1; k < 8; ++k) {
            if (b_arr[k] > best_val || (b_arr[k] == best_val && i_arr[k] < best_id)) {
                best_val = b_arr[k];
                best_id = i_arr[k];
            }
        }
    }
#endif
    for (; i < n; ++i) {
        if (logits[i] > best_val) { best_val = logits[i]; best_id = (int32_t)i; }
    }
    return best_id;
}

} // namespace

/* ===================== Main Context ===================== */
struct Plamo3Ctx {
    int            fd = -1;
    uint8_t*       mmap_base = nullptr;
    size_t         file_size = 0;
    P3QHeader      hdr{};
    Tokenizer      tok;
    FastThreadPool pool;

    const uint8_t* embed_w = nullptr;
    const float*   final_norm = nullptr;
    const uint8_t* lm_head_w = nullptr;
    std::vector<LayerWeights> layers;

    int max_ctx = 2048;
    std::vector<LayerKV> kv;
    size_t kv_bytes = 0;

    // Precomputed RoPE inv_freq & concentration
    std::vector<float> inv_freq_local;
    std::vector<float> inv_freq_full;
    float              yarn_conc = 1.0f;

    // Scratch buffers (decode)
    std::vector<float> x, h, qkv, attn_out, mlp_h, mlp_act, logits, scores;
    std::vector<float> rope_cos_loc, rope_sin_loc, rope_cos_full, rope_sin_full;
    ActQ8 act_q8;

    // Batch prefill & speculative verification scratch buffers
    static constexpr int BATCH_MAX = 8;
    static constexpr int SPEC_MAX_DRAFT = 4;
    static constexpr int MAX_PAR_SLOTS = 4;
    std::vector<float> bx, bh, bqkv, battn, bmlp_h, bmlp_act, blogits;
    std::vector<ActQ8> bact_q8;
    int spec_drafted = 0;
    int spec_accepted = 0;
    int spec_verify_calls = 0;

    // Incremental Prefix Cache (system prompt + edit-diff KV reuse)
    std::vector<int32_t> last_kv_ids;
    int last_prefix_hit = 0;

    // Cross-paragraph Translation Memory (ring buffer of recent translated token IDs)
    std::vector<int32_t> tm_tokens;
    static constexpr size_t TM_MAX_TOKENS = 4096;

    // Translation Result LRU Cache (exact match for repeated PDF headers/footers/phrases)
    static constexpr size_t TRANS_CACHE_CAP = 256;
    std::unordered_map<std::string, std::string> trans_cache_map;
    std::deque<std::string> trans_cache_order;
    int last_cache_hit = 0;

    // Lazy multi-slot KV caches for plamo3_translate_batch (Continuous Batching)
    std::vector<std::vector<LayerKV>> batch_kv;

    void init_rope() {
        int dh = (int)hdr.head_dim / 2;
        inv_freq_local.resize(dh);
        inv_freq_full.resize(dh);
        for (int i = 0; i < dh; ++i) {
            float p = (float)(2 * i) / (float)hdr.head_dim;
            inv_freq_local[i] = 1.0f / powf(hdr.rope_local_theta, p);

            float freq = powf(hdr.rope_full_theta, p);
            float factor = hdr.rope_yarn_factor;
            float low  = (float)dh * logf(hdr.rope_yarn_orig_ctx / (hdr.rope_yarn_beta_fast * 2.0f * (float)M_PI)) / logf(hdr.rope_full_theta);
            float high = (float)dh * logf(hdr.rope_yarn_orig_ctx / (hdr.rope_yarn_beta_slow * 2.0f * (float)M_PI)) / logf(hdr.rope_full_theta);
            float ramp = ((float)i - low) / (high - low);
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            float mask = 1.0f - ramp;
            float interp = 1.0f / (factor * freq);
            float extrap = 1.0f / freq;
            inv_freq_full[i] = interp * (1.0f - mask) + extrap * mask;
        }
        yarn_conc = 0.1f * logf(hdr.rope_yarn_factor) + 1.0f;

        // Precompute full Static RoPE LUT [max_ctx, dh] once at open (0 runtime cosf/sinf!)
        size_t total = (size_t)max_ctx * (size_t)dh;
        rope_cos_loc.resize(total);
        rope_sin_loc.resize(total);
        rope_cos_full.resize(total);
        rope_sin_full.resize(total);
        for (int pos = 0; pos < max_ctx; ++pos) {
            size_t off = (size_t)pos * (size_t)dh;
            for (int i = 0; i < dh; ++i) {
                float al = (float)pos * inv_freq_local[i];
                rope_cos_loc[off + i] = cosf(al);
                rope_sin_loc[off + i] = sinf(al);
                float af = (float)pos * inv_freq_full[i];
                rope_cos_full[off + i] = cosf(af) * yarn_conc;
                rope_sin_full[off + i] = sinf(af) * yarn_conc;
            }
        }
    }

    inline void apply_rope_pos(float* __restrict__ v, int pos, bool is_full) const {
        int dh = (int)hdr.head_dim / 2;
        size_t off = (size_t)pos * (size_t)dh;
        const float* __restrict__ c = (is_full ? rope_cos_full.data() : rope_cos_loc.data()) + off;
        const float* __restrict__ s = (is_full ? rope_sin_full.data() : rope_sin_loc.data()) + off;
#if defined(__AVX2__)
        for (int i = 0; i < dh; i += 8) {
            __m256 x1 = _mm256_loadu_ps(v + i);
            __m256 x2 = _mm256_loadu_ps(v + i + dh);
            __m256 vc = _mm256_loadu_ps(c + i);
            __m256 vs = _mm256_loadu_ps(s + i);
            _mm256_storeu_ps(v + i,      _mm256_fmsub_ps(x1, vc, _mm256_mul_ps(x2, vs)));
            _mm256_storeu_ps(v + i + dh, _mm256_fmadd_ps(x2, vc, _mm256_mul_ps(x1, vs)));
        }
#elif defined(__ARM_NEON)
        for (int i = 0; i < dh; i += 4) {
            float32x4_t x1 = vld1q_f32(v + i);
            float32x4_t x2 = vld1q_f32(v + i + dh);
            float32x4_t vc = vld1q_f32(c + i);
            float32x4_t vs = vld1q_f32(s + i);
            vst1q_f32(v + i,      vfmsq_f32(vmulq_f32(x1, vc), x2, vs));
            vst1q_f32(v + i + dh, vfmaq_f32(vmulq_f32(x2, vc), x1, vs));
        }
#else
        for (int i = 0; i < dh; ++i) {
            float x1 = v[i], x2 = v[i + dh];
            v[i]      = x1 * c[i] - x2 * s[i];
            v[i + dh] = x2 * c[i] + x1 * s[i];
        }
#endif
    }

    void ensure_batch_buffers() {
        if (!bx.empty()) return;
        int H = (int)hdr.hidden_size;
        int I = (int)hdr.intermediate_size;
        int QDIM = (int)hdr.num_heads * (int)hdr.head_dim;
        int QKVDIM = QDIM + 2 * (int)hdr.head_dim;
        bx.resize((size_t)BATCH_MAX * H);
        bh.resize((size_t)BATCH_MAX * H);
        bqkv.resize((size_t)BATCH_MAX * QKVDIM);
        battn.resize((size_t)BATCH_MAX * QDIM);
        bmlp_h.resize((size_t)BATCH_MAX * I * 2);
        bmlp_act.resize((size_t)BATCH_MAX * I);
        bact_q8.resize(BATCH_MAX);
    }

    int32_t forward_token(int32_t token_id, int pos, bool compute_logits, bool fused_argmax = true) {
        int H = (int)hdr.hidden_size;
        int I = (int)hdr.intermediate_size;
        int NH = (int)hdr.num_heads;
        int HD = (int)hdr.head_dim;
        int QDIM = NH * HD;
        int QKVDIM = QDIM + 2 * HD;
        bool need_s64_attn = (hdr.qtype_attn == QT_Q2_A64);
        bool need_s64_mlp  = (hdr.qtype_mlp  == QT_Q2_A64);

        size_t emb_rb = row_bytes(H, hdr.qtype_embed);
        dequant_row(embed_w + (size_t)token_id * emb_rb, x.data(), H, hdr.qtype_embed);

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];
            auto& lkv = kv[l];

            rms_norm_quantize_q8(x.data(), lw.pre_mixer_norm, H, hdr.rms_norm_eps, act_q8, need_s64_attn);
            pool.matvec(lw.qkv_proj, act_q8, qkv.data(), QKVDIM, H, hdr.qtype_attn);

            float* q_ptr = qkv.data();
            float* k_ptr = q_ptr + QDIM;
            float* v_ptr = k_ptr + HD;

            for (int hd = 0; hd < NH; ++hd) {
                rms_norm(q_ptr + hd * HD, lw.q_norm, q_ptr + hd * HD, HD, hdr.rms_norm_eps);
                apply_rope_pos(q_ptr + hd * HD, pos, lkv.is_full);
            }
            rms_norm(k_ptr, lw.k_norm, k_ptr, HD, hdr.rms_norm_eps);
            apply_rope_pos(k_ptr, pos, lkv.is_full);

            int slot = pos % lkv.capacity;
            quantize_vec_q8(k_ptr, HD, lkv.k_q.data() + (size_t)slot * HD, &lkv.k_s[slot]);
            quantize_vec_q8(v_ptr, HD, lkv.v_q.data() + (size_t)slot * HD, &lkv.v_s[slot]);

            mqa_attention_token(q_ptr, lkv, NH, HD, pos, (int)hdr.window_size, attn_out.data(), scores.data());

            quantize_act_q8(attn_out.data(), QDIM, act_q8, need_s64_attn);
            pool.matvec(lw.o_proj, act_q8, h.data(), H, QDIM, hdr.qtype_attn);
            rms_norm(h.data(), lw.post_mixer_norm, h.data(), H, hdr.rms_norm_eps);
            vec_add(x.data(), h.data(), H);

            rms_norm_quantize_q8(x.data(), lw.pre_mlp_norm, H, hdr.rms_norm_eps, act_q8, need_s64_mlp);
            pool.matvec(lw.gate_up_proj, act_q8, mlp_h.data(), I * 2, H, hdr.qtype_mlp);
            silu_mul_quantize_q8(mlp_h.data(), mlp_h.data() + I, I, act_q8, need_s64_mlp);

            pool.matvec(lw.down_proj, act_q8, h.data(), H, I, hdr.qtype_mlp);
            rms_norm(h.data(), lw.post_mlp_norm, h.data(), H, hdr.rms_norm_eps);
            vec_add(x.data(), h.data(), H);
        }

        if (compute_logits) {
            rms_norm_quantize_q8(x.data(), final_norm, H, hdr.rms_norm_eps, act_q8, hdr.qtype_head == QT_Q2_A64);
            if (fused_argmax) {
                return pool.matvec_argmax(lm_head_w, act_q8, (int)hdr.vocab_size, H, hdr.qtype_head);
            }
            pool.matvec(lm_head_w, act_q8, logits.data(), (int)hdr.vocab_size, H, hdr.qtype_head);
            return fast_argmax(logits.data(), hdr.vocab_size);
        }
        return -1;
    }

    int32_t forward_batch(const int32_t* token_ids, int B, int start_pos, bool compute_last_logits, bool fused_argmax = true) {
        if (B == 1) {
            return forward_token(token_ids[0], start_pos, compute_last_logits, fused_argmax);
        }
        ensure_batch_buffers();
        int H = (int)hdr.hidden_size;
        int I = (int)hdr.intermediate_size;
        int NH = (int)hdr.num_heads;
        int HD = (int)hdr.head_dim;
        int QDIM = NH * HD;
        int QKVDIM = QDIM + 2 * HD;
        bool need_s64_attn = (hdr.qtype_attn == QT_Q2_A64);
        bool need_s64_mlp  = (hdr.qtype_mlp  == QT_Q2_A64);

        size_t emb_rb = row_bytes(H, hdr.qtype_embed);
        for (int b = 0; b < B; ++b) {
            dequant_row(embed_w + (size_t)token_ids[b] * emb_rb, bx.data() + (size_t)b * H, H, hdr.qtype_embed);
        }

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];
            auto& lkv = kv[l];

            for (int b = 0; b < B; ++b) {
                rms_norm_quantize_q8(bx.data() + (size_t)b * H, lw.pre_mixer_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_attn);
            }
            pool.matmul_batch(lw.qkv_proj, bact_q8.data(), B, bqkv.data(), QKVDIM, QKVDIM, H, hdr.qtype_attn);

            for (int b = 0; b < B; ++b) {
                int p = start_pos + b;
                float* q_ptr = bqkv.data() + (size_t)b * QKVDIM;
                float* k_ptr = q_ptr + QDIM;
                float* v_ptr = k_ptr + HD;
                for (int hd = 0; hd < NH; ++hd) {
                    rms_norm(q_ptr + hd * HD, lw.q_norm, q_ptr + hd * HD, HD, hdr.rms_norm_eps);
                    apply_rope_pos(q_ptr + hd * HD, p, lkv.is_full);
                }
                rms_norm(k_ptr, lw.k_norm, k_ptr, HD, hdr.rms_norm_eps);
                apply_rope_pos(k_ptr, p, lkv.is_full);
                int slot = p % lkv.capacity;
                quantize_vec_q8(k_ptr, HD, lkv.k_q.data() + (size_t)slot * HD, &lkv.k_s[slot]);
                quantize_vec_q8(v_ptr, HD, lkv.v_q.data() + (size_t)slot * HD, &lkv.v_s[slot]);
            }

            for (int b = 0; b < B; ++b) {
                float* q_ptr = bqkv.data() + (size_t)b * QKVDIM;
                float* a_out = battn.data() + (size_t)b * QDIM;
                mqa_attention_token(q_ptr, lkv, NH, HD, start_pos + b, (int)hdr.window_size, a_out, scores.data());
                quantize_act_q8(a_out, QDIM, bact_q8[b], need_s64_attn);
            }

            pool.matmul_batch(lw.o_proj, bact_q8.data(), B, bh.data(), H, H, QDIM, hdr.qtype_attn);

            for (int b = 0; b < B; ++b) {
                float* hb = bh.data() + (size_t)b * H;
                float* xb = bx.data() + (size_t)b * H;
                rms_norm(hb, lw.post_mixer_norm, hb, H, hdr.rms_norm_eps);
                vec_add(xb, hb, H);
                rms_norm_quantize_q8(xb, lw.pre_mlp_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_mlp);
            }

            pool.matmul_batch(lw.gate_up_proj, bact_q8.data(), B, bmlp_h.data(), I * 2, I * 2, H, hdr.qtype_mlp);

            for (int b = 0; b < B; ++b) {
                const float* gh = bmlp_h.data() + (size_t)b * (I * 2);
                silu_mul_quantize_q8(gh, gh + I, I, bact_q8[b], need_s64_mlp);
            }

            pool.matmul_batch(lw.down_proj, bact_q8.data(), B, bh.data(), H, H, I, hdr.qtype_mlp);

            for (int b = 0; b < B; ++b) {
                float* hb = bh.data() + (size_t)b * H;
                float* xb = bx.data() + (size_t)b * H;
                rms_norm(hb, lw.post_mlp_norm, hb, H, hdr.rms_norm_eps);
                vec_add(xb, hb, H);
            }
        }

        if (compute_last_logits) {
            const float* last_x = bx.data() + (size_t)(B - 1) * H;
            rms_norm_quantize_q8(last_x, final_norm, H, hdr.rms_norm_eps, act_q8, hdr.qtype_head == QT_Q2_A64);
            if (fused_argmax) {
                return pool.matvec_argmax(lm_head_w, act_q8, (int)hdr.vocab_size, H, hdr.qtype_head);
            }
            pool.matvec(lm_head_w, act_q8, logits.data(), (int)hdr.vocab_size, H, hdr.qtype_head);
            return fast_argmax(logits.data(), hdr.vocab_size);
        }
        return -1;
    }

    // Continuous-Batching multi-slot forward: advances B independent paragraphs in ONE weight sweep!
    void ensure_batch_kv(int num_slots) {
        if ((int)batch_kv.size() >= num_slots) return;
        int old_n = (int)batch_kv.size();
        batch_kv.resize(num_slots);
        for (int s = old_n; s < num_slots; ++s) {
            batch_kv[s].resize(hdr.num_layers);
            for (uint32_t l = 0; l < hdr.num_layers; ++l) {
                auto& lkv = batch_kv[s][l];
                lkv.is_full = ((l + 1) % hdr.swa_pattern == 0);
                lkv.capacity = lkv.is_full ? max_ctx : std::min(max_ctx, (int)hdr.window_size);
                lkv.k_q.resize((size_t)lkv.capacity * hdr.head_dim);
                lkv.k_s.resize(lkv.capacity);
                lkv.v_q.resize((size_t)lkv.capacity * hdr.head_dim);
                lkv.v_s.resize(lkv.capacity);
            }
        }
    }

    void forward_batch_slots(
        const int32_t* token_ids,
        const int* positions,
        const int* slot_ids,
        int B,
        float* out_logits
    ) {
        ensure_batch_buffers();
        int H = (int)hdr.hidden_size;
        int I = (int)hdr.intermediate_size;
        int NH = (int)hdr.num_heads;
        int HD = (int)hdr.head_dim;
        int QDIM = NH * HD;
        int QKVDIM = QDIM + 2 * HD;
        bool need_s64_attn = (hdr.qtype_attn == QT_Q2_A64);
        bool need_s64_mlp  = (hdr.qtype_mlp  == QT_Q2_A64);

        size_t emb_rb = row_bytes(H, hdr.qtype_embed);
        for (int b = 0; b < B; ++b) {
            dequant_row(embed_w + (size_t)token_ids[b] * emb_rb, bx.data() + (size_t)b * H, H, hdr.qtype_embed);
        }

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];

            for (int b = 0; b < B; ++b) {
                rms_norm_quantize_q8(bx.data() + (size_t)b * H, lw.pre_mixer_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_attn);
            }
            pool.matmul_batch(lw.qkv_proj, bact_q8.data(), B, bqkv.data(), QKVDIM, QKVDIM, H, hdr.qtype_attn);

            for (int b = 0; b < B; ++b) {
                auto& lkv = batch_kv[slot_ids[b]][l];
                int p = positions[b];
                float* q_ptr = bqkv.data() + (size_t)b * QKVDIM;
                float* k_ptr = q_ptr + QDIM;
                float* v_ptr = k_ptr + HD;
                for (int hd = 0; hd < NH; ++hd) {
                    rms_norm(q_ptr + hd * HD, lw.q_norm, q_ptr + hd * HD, HD, hdr.rms_norm_eps);
                    apply_rope_pos(q_ptr + hd * HD, p, lkv.is_full);
                }
                rms_norm(k_ptr, lw.k_norm, k_ptr, HD, hdr.rms_norm_eps);
                apply_rope_pos(k_ptr, p, lkv.is_full);
                int slot = p % lkv.capacity;
                quantize_vec_q8(k_ptr, HD, lkv.k_q.data() + (size_t)slot * HD, &lkv.k_s[slot]);
                quantize_vec_q8(v_ptr, HD, lkv.v_q.data() + (size_t)slot * HD, &lkv.v_s[slot]);

                float* a_out = battn.data() + (size_t)b * QDIM;
                mqa_attention_token(q_ptr, lkv, NH, HD, p, (int)hdr.window_size, a_out, scores.data());
                quantize_act_q8(a_out, QDIM, bact_q8[b], need_s64_attn);
            }

            pool.matmul_batch(lw.o_proj, bact_q8.data(), B, bh.data(), H, H, QDIM, hdr.qtype_attn);

            for (int b = 0; b < B; ++b) {
                float* hb = bh.data() + (size_t)b * H;
                float* xb = bx.data() + (size_t)b * H;
                rms_norm(hb, lw.post_mixer_norm, hb, H, hdr.rms_norm_eps);
                vec_add(xb, hb, H);
                rms_norm_quantize_q8(xb, lw.pre_mlp_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_mlp);
            }

            pool.matmul_batch(lw.gate_up_proj, bact_q8.data(), B, bmlp_h.data(), I * 2, I * 2, H, hdr.qtype_mlp);

            for (int b = 0; b < B; ++b) {
                const float* gh = bmlp_h.data() + (size_t)b * (I * 2);
                silu_mul_quantize_q8(gh, gh + I, I, bact_q8[b], need_s64_mlp);
            }

            pool.matmul_batch(lw.down_proj, bact_q8.data(), B, bh.data(), H, H, I, hdr.qtype_mlp);

            for (int b = 0; b < B; ++b) {
                float* hb = bh.data() + (size_t)b * H;
                float* xb = bx.data() + (size_t)b * H;
                rms_norm(hb, lw.post_mlp_norm, hb, H, hdr.rms_norm_eps);
                vec_add(xb, hb, H);
            }
        }

        if (out_logits) {
            bool need_s64_head = (hdr.qtype_head == QT_Q2_A64);
            for (int b = 0; b < B; ++b) {
                rms_norm_quantize_q8(bx.data() + (size_t)b * H, final_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_head);
            }
            pool.matmul_batch(lm_head_w, bact_q8.data(), B, out_logits, (int)hdr.vocab_size, (int)hdr.vocab_size, H, hdr.qtype_head);
        }
    }

    void ensure_spec_buffers() {
        size_t need = (size_t)(SPEC_MAX_DRAFT + 1) * (size_t)hdr.vocab_size;
        if (blogits.size() < need) blogits.resize(need);
    }

    void forward_batch_logits(const int32_t* token_ids, int B, int start_pos, float* out_logits) {
        if (B == 1) {
            forward_token(token_ids[0], start_pos, true, false);
            memcpy(out_logits, logits.data(), (size_t)hdr.vocab_size * sizeof(float));
            return;
        }
        forward_batch(token_ids, B, start_pos, false, false);
        int H = (int)hdr.hidden_size;
        bool need_s64_head = (hdr.qtype_head == QT_Q2_A64);
        for (int b = 0; b < B; ++b) {
            rms_norm_quantize_q8(bx.data() + (size_t)b * H, final_norm, H, hdr.rms_norm_eps, bact_q8[b], need_s64_head);
        }
        pool.matmul_batch(lm_head_w, bact_q8.data(), B, out_logits, (int)hdr.vocab_size, (int)hdr.vocab_size, H, hdr.qtype_head);
    }
};


extern "C" void plamo3_set_target_device(int target_device) {
    g_runtime_target_device.store(target_device, std::memory_order_relaxed);
}

extern "C" int plamo3_recommended_threads(void) {
    int td = effective_target_device();
    if (td == PLAMO3_TARGET_IPHONE) {
        int ap = detect_apple_pcores();
        return ap > 0 ? ap : 4;
    }
    if (td == PLAMO3_TARGET_ANDROID_NOTHING2) {
        // Snapdragon 8+ Gen 1: 1x Cortex-X2 + 3x Cortex-A710 = 4 P-cores
        return 4;
    }
    if (td == PLAMO3_TARGET_ANDROID_GENERIC) {
        auto pc = detect_p_cores();
        if (!pc.empty()) return (int)std::min<size_t>(pc.size(), 4);
        return 4;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) return 4;
    return (int)(n > 8 ? 8 : n);
}

extern "C" const char* plamo3_get_device_profile(void) {
    static char buf[256];
    int td = effective_target_device();
    const char* td_name =
        td == PLAMO3_TARGET_ANDROID_NOTHING2 ? "android-nothing2 (Snapdragon 8+ Gen 1)" :
        td == PLAMO3_TARGET_ANDROID_GENERIC  ? "android-generic" :
        td == PLAMO3_TARGET_IPHONE           ? "iphone (Apple Silicon)" :
                                               "desktop";
    const char* simd =
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        has_arm_i8mm() ? "ARM64 NEON+dotprod+fp16+i8mm(smmla)" : "ARM64 NEON+dotprod+fp16(sdot fallback)";
#elif defined(__ARM_NEON)
        "ARM64 NEON(generic fallback)";
#elif defined(__AVX512F__) && defined(__AVX512VNNI__)
        "x86_64 AVX-512+VNNI";
#elif defined(__AVX2__)
        "x86_64 AVX2+FMA";
#else
        "Scalar Portable Fallback";
#endif
    const char* sched =
#if defined(__APPLE__)
        "Apple QoS(USER_INTERACTIVE)+16KB-page"
#if defined(PLAMO3_USE_ACCELERATE)
        "+Accelerate"
#endif
        ;
#elif defined(__linux__)
        "Linux sysfs-Pcore+sched_setaffinity+THP";
#else
        "OS Default Scheduler";
#endif
    snprintf(buf, sizeof(buf), "target=%s | simd=%s | sched=%s | rec_threads=%d",
             td_name, simd, sched, plamo3_recommended_threads());
    return buf;
}

extern "C" Plamo3Ctx* plamo3_open(const char* model_path, int max_ctx, int n_threads) {
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 192) { close(fd); return nullptr; }
    void* base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return nullptr; }
#if defined(__APPLE__) && defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#endif
    madvise(base, (size_t)st.st_size, MADV_WILLNEED);
#if defined(MADV_HUGEPAGE)
    if (effective_target_device() != PLAMO3_TARGET_IPHONE) {
        madvise(base, (size_t)st.st_size, MADV_HUGEPAGE);
    }
#endif

    auto* ctx = new Plamo3Ctx();
    ctx->fd = fd;
    ctx->mmap_base = (uint8_t*)base;
    ctx->file_size = (size_t)st.st_size;
    memcpy(&ctx->hdr, base, sizeof(P3QHeader));
    if (memcmp(ctx->hdr.magic, "PLAMO3N\0", 8) != 0 || ctx->hdr.version != 1) {
        plamo3_close(ctx);
        return nullptr;
    }

    if (!ctx->tok.load(ctx->mmap_base + ctx->hdr.tok_offset, (size_t)ctx->hdr.tok_size)) {
        plamo3_close(ctx);
        return nullptr;
    }

    size_t off = (size_t)ctx->hdr.weights_offset;
    auto take = [&](size_t bytes) -> const uint8_t* {
        off = align64(off);
        const uint8_t* p = ctx->mmap_base + off;
        off += bytes;
        return p;
    };

    uint32_t H = ctx->hdr.hidden_size;
    uint32_t I = ctx->hdr.intermediate_size;
    uint32_t QDIM = ctx->hdr.num_heads * ctx->hdr.head_dim;
    uint32_t QKVDIM = QDIM + 2 * ctx->hdr.head_dim;

    ctx->embed_w = take((size_t)ctx->hdr.vocab_size * row_bytes(H, ctx->hdr.qtype_embed));
    ctx->layers.resize(ctx->hdr.num_layers);
    for (uint32_t l = 0; l < ctx->hdr.num_layers; ++l) {
        auto& lw = ctx->layers[l];
        lw.pre_mixer_norm  = (const float*)take(H * sizeof(float));
        lw.q_norm          = (const float*)take(ctx->hdr.head_dim * sizeof(float));
        lw.k_norm          = (const float*)take(ctx->hdr.head_dim * sizeof(float));
        lw.qkv_proj        = take((size_t)QKVDIM * row_bytes(H, ctx->hdr.qtype_attn));
        lw.o_proj          = take((size_t)H * row_bytes(QDIM, ctx->hdr.qtype_attn));
        lw.post_mixer_norm = (const float*)take(H * sizeof(float));
        lw.pre_mlp_norm    = (const float*)take(H * sizeof(float));
        lw.gate_up_proj    = take((size_t)(I * 2) * row_bytes(H, ctx->hdr.qtype_mlp));
        lw.down_proj       = take((size_t)H * row_bytes(I, ctx->hdr.qtype_mlp));
        lw.post_mlp_norm   = (const float*)take(H * sizeof(float));
    }
    ctx->final_norm = (const float*)take(H * sizeof(float));
    ctx->lm_head_w  = take((size_t)ctx->hdr.vocab_size * row_bytes(H, ctx->hdr.qtype_head));

    ctx->max_ctx = max_ctx > 64 ? max_ctx : 2048;
    ctx->kv.resize(ctx->hdr.num_layers);
    ctx->kv_bytes = 0;
    for (uint32_t l = 0; l < ctx->hdr.num_layers; ++l) {
        auto& lkv = ctx->kv[l];
        lkv.is_full = ((l + 1) % ctx->hdr.swa_pattern == 0);
        lkv.capacity = lkv.is_full ? ctx->max_ctx : std::min(ctx->max_ctx, (int)ctx->hdr.window_size);
        lkv.k_q.resize((size_t)lkv.capacity * ctx->hdr.head_dim);
        lkv.k_s.resize(lkv.capacity);
        lkv.v_q.resize((size_t)lkv.capacity * ctx->hdr.head_dim);
        lkv.v_s.resize(lkv.capacity);
        ctx->kv_bytes += (lkv.k_q.size() + lkv.v_q.size()) + (lkv.k_s.size() + lkv.v_s.size()) * sizeof(float);
    }

    ctx->x.resize(H);
    ctx->h.resize(H);
    ctx->qkv.resize(QKVDIM);
    ctx->attn_out.resize(QDIM);
    ctx->mlp_h.resize(I * 2);
    ctx->mlp_act.resize(I);
    ctx->logits.resize(ctx->hdr.vocab_size);
    ctx->scores.resize((size_t)ctx->max_ctx * 4);

    ctx->init_rope();
    ctx->pool.init(n_threads > 0 ? n_threads : plamo3_recommended_threads());
    return ctx;
}

extern "C" void plamo3_close(Plamo3Ctx* ctx) {
    if (!ctx) return;
    ctx->pool.destroy();
    if (ctx->mmap_base) munmap(ctx->mmap_base, ctx->file_size);
    if (ctx->fd >= 0) close(ctx->fd);
    delete ctx;
}

static std::string build_plamo3_prompt(
    const char* text, const char* src_lang, const char* tgt_lang, const char* form
) {
    std::string prompt = "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input";
    if (src_lang && src_lang[0]) {
        prompt += "<|plamo:key|>lang<|plamo:val|>";
        prompt += src_lang;
    }
    prompt += "<|plamo:msg|>";
    prompt += text;
    prompt += "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>";
    prompt += tgt_lang;
    if (form && form[0] && strcmp(tgt_lang, "ja") == 0) {
        prompt += "<|plamo:key|>form<|plamo:val|>";
        prompt += form;
    }
    prompt += "<|plamo:msg|>";
    return prompt;
}

extern "C" int plamo3_translate(
    Plamo3Ctx* ctx,
    const char* text,
    const char* src_lang,
    const char* tgt_lang,
    const char* form,
    int max_new_tokens,
    Plamo3TokenCb cb,
    void* user_data,
    char* out_buf,
    size_t out_buf_cap,
    Plamo3Stats* stats
) {
    if (!ctx || !text || !tgt_lang) return -1;

    ctx->spec_drafted = 0;
    ctx->spec_accepted = 0;
    ctx->spec_verify_calls = 0;
    ctx->last_prefix_hit = 0;
    ctx->last_cache_hit = 0;

    const char* no_cache_env = getenv("PLAMO3_NO_CACHE");
    const bool use_cache = !(no_cache_env && no_cache_env[0] == '1');
    const char* no_prefix_env = getenv("PLAMO3_NO_PREFIX_CACHE");
    const bool use_prefix_cache = !(no_prefix_env && no_prefix_env[0] == '1');
    const char* no_spec_env = getenv("PLAMO3_NO_SPEC");
    const bool use_spec = !(no_spec_env && no_spec_env[0] == '1');
    const char* no_fuse_lm_env = getenv("PLAMO3_NO_FUSE_LM");
    const bool use_fuse_lm = !(no_fuse_lm_env && no_fuse_lm_env[0] == '1');

    // #11 Exact LRU Translation Result Cache (0ms on repeated headers/footers/phrases)
    std::string cache_key;
    if (use_cache) {
        cache_key.reserve(strlen(text) + 48);
        cache_key += (src_lang ? src_lang : "");
        cache_key.push_back('\x1f');
        cache_key += tgt_lang;
        cache_key.push_back('\x1f');
        cache_key += (form ? form : "");
        cache_key.push_back('\x1f');
        cache_key += std::to_string(max_new_tokens);
        cache_key.push_back('\x1f');
        cache_key += text;
        auto it = ctx->trans_cache_map.find(cache_key);
        if (it != ctx->trans_cache_map.end()) {
            ctx->last_cache_hit = 1;
            const std::string& cached = it->second;
            if (cb && !cached.empty()) cb(cached.c_str(), user_data);
            if (out_buf && out_buf_cap > 0) {
                size_t n = std::min(cached.size(), out_buf_cap - 1);
                memcpy(out_buf, cached.data(), n);
                out_buf[n] = '\0';
            }
            if (stats) {
                stats->prompt_tokens = 0;
                stats->gen_tokens = 0;
                stats->prefill_ms = 0.0;
                stats->decode_ms = 0.0;
                stats->tok_per_sec = 0.0;
                stats->model_bytes = ctx->file_size;
                stats->kv_cache_bytes = ctx->kv_bytes;
            }
            return 0;
        }
    }

    std::string prompt = build_plamo3_prompt(text, src_lang, tgt_lang, form);
    std::vector<int32_t> ids;
    ctx->tok.encode(prompt, ids);
    if ((int)ids.size() >= ctx->max_ctx - 2) return -2;

    double t0 = now_ms();
    int total_p = (int)ids.size();
    int pos = 0;

    // #8 + #9 Incremental Prefix Caching (System prompt + edit-diff KV reuse)
    // Safe only when previous KV never wrapped past window_size!
    if (use_prefix_cache && !ctx->last_kv_ids.empty() &&
        (int)ctx->last_kv_ids.size() <= (int)ctx->hdr.window_size) {
        int max_lcp = std::min(total_p - 1, (int)ctx->last_kv_ids.size());
        int lcp = 0;
        while (lcp < max_lcp && ids[lcp] == ctx->last_kv_ids[lcp]) lcp++;
        if (lcp > 0) {
            pos = lcp;
            ctx->last_prefix_hit = lcp;
        }
    }

    int32_t next_id = -1;
    while (pos < total_p) {
        int b = std::min(Plamo3Ctx::BATCH_MAX, total_p - pos);
        bool is_last = (pos + b == total_p);
        int32_t pred = ctx->forward_batch(ids.data() + pos, b, pos, is_last, use_fuse_lm);
        if (is_last) next_id = pred;
        pos += b;
    }
    double t1 = now_ms();

    std::string result;
    int gen = 0;
    if (max_new_tokens <= 0) max_new_tokens = ctx->max_ctx - pos;
    if (pos + max_new_tokens > ctx->max_ctx) max_new_tokens = ctx->max_ctx - pos;

    auto is_stop = [&](int32_t tid) -> bool {
        return tid == (int32_t)ctx->hdr.tag_id ||
               tid == (int32_t)ctx->hdr.eos_id ||
               tid == (int32_t)ctx->hdr.bos_id;
    };
    auto is_ctrl = [&](int32_t tid) -> bool {
        return is_stop(tid) || tid == (int32_t)ctx->hdr.pad_id;
    };

    // #2 O(1) Hash-Indexed Prompt Lookup + Cross-Paragraph Translation Memory (TM)
    // Maintain last-seen index for 2-gram hashes in history (and TM) for O(1) candidate lookup!
    std::vector<int32_t> history = ids;
    history.reserve(ids.size() + (size_t)max_new_tokens);
    std::vector<int32_t> gen_tokens_vec;
    gen_tokens_vec.reserve((size_t)max_new_tokens);

    auto hash2 = [](int32_t a, int32_t b) -> uint64_t {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    };
    std::unordered_map<uint64_t, int> last_pos_hist;
    last_pos_hist.reserve(ids.size() * 2 + 64);
    for (int i = 0; i + 2 < (int)ids.size(); ++i) {
        last_pos_hist[hash2(ids[i], ids[i + 1])] = i;
    }

    auto lookup_draft = [&](const std::vector<int32_t>& hist, int32_t* draft, int max_d) -> int {
        const int hlen = (int)hist.size();
        if (hlen < 3 || max_d <= 0) return 0;
        // Try 4-gram, 3-gram, 2-gram in current history first (most relevant)
        for (int n = 4; n >= 2; --n) {
            if (hlen < n + 1) continue;
            const int tail = hlen - n;
            auto it = last_pos_hist.find(hash2(hist[tail], hist[tail + 1]));
            if (it != last_pos_hist.end()) {
                int i = it->second;
                if (i < tail) {
                    bool match = true;
                    for (int j = 2; j < n; ++j) {
                        if (hist[i + j] != hist[tail + j]) { match = false; break; }
                    }
                    if (match) {
                        int k = 0;
                        while (k < max_d && (i + n + k) < hlen) {
                            int32_t cand = hist[i + n + k];
                            if (is_ctrl(cand)) break;
                            draft[k++] = cand;
                        }
                        if (k > 0) return k;
                    }
                }
            }
        }
        // Fallback: check cross-paragraph Translation Memory (3-gram / 2-gram) for repeated glossary/terms
        const int tmlen = (int)ctx->tm_tokens.size();
        if (tmlen >= 4 && hlen >= 3) {
            for (int n = 3; n >= 2; --n) {
                const int tail = hlen - n;
                for (int i = tmlen - n - 1; i >= std::max(0, tmlen - 512); --i) {
                    bool match = true;
                    for (int j = 0; j < n; ++j) {
                        if (ctx->tm_tokens[i + j] != hist[tail + j]) { match = false; break; }
                    }
                    if (match) {
                        int k = 0;
                        while (k < max_d && (i + n + k) < tmlen) {
                            int32_t cand = ctx->tm_tokens[i + n + k];
                            if (is_ctrl(cand)) break;
                            draft[k++] = cand;
                        }
                        if (k > 0) return k;
                    }
                }
            }
        }
        return 0;
    };

    int32_t draft[Plamo3Ctx::SPEC_MAX_DRAFT];
    int32_t verify_ids[Plamo3Ctx::SPEC_MAX_DRAFT + 1];
    bool aborted = false;

    while (gen < max_new_tokens) {
        if (is_stop(next_id)) break;
        std::string piece = ctx->tok.decode_token(next_id);
        result += piece;
        if (history.size() >= 2) {
            int idx = (int)history.size() - 2;
            last_pos_hist[hash2(history[idx], history[idx + 1])] = idx;
        }
        history.push_back(next_id);
        gen_tokens_vec.push_back(next_id);
        gen++;
        if (cb && cb(piece.c_str(), user_data) != 0) { aborted = true; break; }
        if (gen >= max_new_tokens) break;

        int max_d = std::min(Plamo3Ctx::SPEC_MAX_DRAFT, max_new_tokens - gen);
        int draft_k = 0;
        if (use_spec && max_d > 0 &&
            pos + 1 + max_d <= (int)ctx->hdr.window_size &&
            pos + 1 + max_d <= ctx->max_ctx) {
            draft_k = lookup_draft(history, draft, max_d);
        }

        if (draft_k == 0) {
            next_id = ctx->forward_token(next_id, pos++, true, use_fuse_lm);
        } else {
            verify_ids[0] = next_id;
            for (int k = 0; k < draft_k; ++k) verify_ids[1 + k] = draft[k];
            int B = 1 + draft_k;
            ctx->ensure_spec_buffers();
            ctx->forward_batch_logits(verify_ids, B, pos, ctx->blogits.data());
            ctx->spec_verify_calls++;
            ctx->spec_drafted += draft_k;

            int accepted = 0;
            int32_t verified_next = fast_argmax(ctx->blogits.data(), ctx->hdr.vocab_size);
            for (int k = 0; k < draft_k; ++k) {
                if (verified_next != draft[k]) break;
                accepted++;
                ctx->spec_accepted++;
                std::string dpiece = ctx->tok.decode_token(verified_next);
                result += dpiece;
                if (history.size() >= 2) {
                    int idx = (int)history.size() - 2;
                    last_pos_hist[hash2(history[idx], history[idx + 1])] = idx;
                }
                history.push_back(verified_next);
                gen_tokens_vec.push_back(verified_next);
                gen++;
                if (cb && cb(dpiece.c_str(), user_data) != 0) { aborted = true; break; }
                verified_next = fast_argmax(
                    ctx->blogits.data() + (size_t)(k + 1) * ctx->hdr.vocab_size,
                    ctx->hdr.vocab_size
                );
                if (gen >= max_new_tokens) break;
            }
            pos += (1 + accepted);
            next_id = verified_next;
            if (aborted) break;
        }
    }
    double t2 = now_ms();

    // Update Incremental Prefix Cache record (exact tokens currently valid in ctx->kv[0..pos-1])
    if (pos <= (int)ctx->hdr.window_size && pos <= (int)history.size()) {
        ctx->last_kv_ids.assign(history.begin(), history.begin() + pos);
    } else {
        ctx->last_kv_ids.clear();
    }

    // Append generated tokens to Translation Memory ring buffer
    if (!gen_tokens_vec.empty()) {
        ctx->tm_tokens.insert(ctx->tm_tokens.end(), gen_tokens_vec.begin(), gen_tokens_vec.end());
        if (ctx->tm_tokens.size() > Plamo3Ctx::TM_MAX_TOKENS) {
            ctx->tm_tokens.erase(ctx->tm_tokens.begin(), ctx->tm_tokens.end() - Plamo3Ctx::TM_MAX_TOKENS);
        }
    }

    // Store completed translation in LRU cache
    if (use_cache && !aborted && !cache_key.empty() && !result.empty()) {
        if (ctx->trans_cache_map.size() >= Plamo3Ctx::TRANS_CACHE_CAP && !ctx->trans_cache_order.empty()) {
            ctx->trans_cache_map.erase(ctx->trans_cache_order.front());
            ctx->trans_cache_order.pop_front();
        }
        ctx->trans_cache_map[cache_key] = result;
        ctx->trans_cache_order.push_back(cache_key);
    }

    if (out_buf && out_buf_cap > 0) {
        size_t n = std::min(result.size(), out_buf_cap - 1);
        memcpy(out_buf, result.data(), n);
        out_buf[n] = '\0';
    }
    if (stats) {
        stats->prompt_tokens = total_p;
        stats->gen_tokens = gen;
        stats->prefill_ms = t1 - t0;
        stats->decode_ms = t2 - t1;
        stats->tok_per_sec = (gen > 0 && (t2 - t1) > 0) ? (gen * 1000.0 / (t2 - t1)) : 0.0;
        stats->model_bytes = ctx->file_size;
        stats->kv_cache_bytes = ctx->kv_bytes;
    }
    return gen;
}

extern "C" int plamo3_translate_batch(
    Plamo3Ctx* ctx,
    const char* const* texts,
    int count,
    const char* src_lang,
    const char* tgt_lang,
    const char* form,
    int max_new_tokens,
    char** out_bufs,
    const size_t* out_caps,
    Plamo3Stats* stats
) {
    if (!ctx || !texts || count <= 0 || !tgt_lang) return -1;
    if (count == 1) {
        return plamo3_translate(
            ctx, texts[0], src_lang, tgt_lang, form, max_new_tokens,
            nullptr, nullptr,
            out_bufs ? out_bufs[0] : nullptr,
            out_caps ? out_caps[0] : 0,
            stats
        );
    }

    double total_prefill_ms = 0.0;
    double total_decode_ms = 0.0;
    int total_prompt_tok = 0;
    int total_gen_tok = 0;

    auto is_stop = [&](int32_t tid) -> bool {
        return tid == (int32_t)ctx->hdr.tag_id ||
               tid == (int32_t)ctx->hdr.eos_id ||
               tid == (int32_t)ctx->hdr.bos_id;
    };

    // Process in waves of up to MAX_PAR_SLOTS (4) paragraphs simultaneously
    for (int base_i = 0; base_i < count; base_i += Plamo3Ctx::MAX_PAR_SLOTS) {
        int wave = std::min(Plamo3Ctx::MAX_PAR_SLOTS, count - base_i);
        ctx->ensure_batch_kv(wave);
        ctx->ensure_spec_buffers();

        std::vector<std::vector<int32_t>> pids(wave);
        std::vector<int> pos(wave, 0);
        std::vector<int32_t> next_id(wave, -1);
        std::vector<std::string> results(wave);
        std::vector<int> gens(wave, 0);
        std::vector<int> max_g(wave, 0);
        std::vector<bool> done(wave, false);

        for (int s = 0; s < wave; ++s) {
            std::string prompt = build_plamo3_prompt(texts[base_i + s], src_lang, tgt_lang, form);
            ctx->tok.encode(prompt, pids[s]);
            if ((int)pids[s].size() >= ctx->max_ctx - 2) {
                done[s] = true;
                continue;
            }
            total_prompt_tok += (int)pids[s].size();
            int mg = max_new_tokens > 0 ? max_new_tokens : (ctx->max_ctx - (int)pids[s].size());
            if ((int)pids[s].size() + mg > ctx->max_ctx) mg = ctx->max_ctx - (int)pids[s].size();
            max_g[s] = mg;
        }

        // Phase 1: Batched Prefill across active slots (lock-step by token position)
        double tp0 = now_ms();
        for (;;) {
            int32_t step_ids[Plamo3Ctx::MAX_PAR_SLOTS];
            int step_pos[Plamo3Ctx::MAX_PAR_SLOTS];
            int step_slots[Plamo3Ctx::MAX_PAR_SLOTS];
            int active = 0;
            bool any_last = false;
            for (int s = 0; s < wave; ++s) {
                if (done[s] || pos[s] >= (int)pids[s].size()) continue;
                step_ids[active] = pids[s][pos[s]];
                step_pos[active] = pos[s];
                step_slots[active] = s;
                if (pos[s] + 1 == (int)pids[s].size()) any_last = true;
                active++;
            }
            if (active == 0) break;

            ctx->forward_batch_slots(
                step_ids, step_pos, step_slots, active,
                any_last ? ctx->blogits.data() : nullptr
            );
            for (int a = 0; a < active; ++a) {
                int s = step_slots[a];
                pos[s]++;
                if (pos[s] == (int)pids[s].size()) {
                    next_id[s] = fast_argmax(
                        ctx->blogits.data() + (size_t)a * ctx->hdr.vocab_size,
                        ctx->hdr.vocab_size
                    );
                }
            }
        }
        double tp1 = now_ms();
        total_prefill_ms += (tp1 - tp0);

        // Phase 2: Continuous-Batching Lock-Step Decode (1 weight sweep advances up to 4 paragraphs!)
        double td0 = now_ms();
        for (;;) {
            int32_t step_ids[Plamo3Ctx::MAX_PAR_SLOTS];
            int step_pos[Plamo3Ctx::MAX_PAR_SLOTS];
            int step_slots[Plamo3Ctx::MAX_PAR_SLOTS];
            int active = 0;
            for (int s = 0; s < wave; ++s) {
                if (done[s]) continue;
                if (gens[s] >= max_g[s] || is_stop(next_id[s])) {
                    done[s] = true;
                    continue;
                }
                results[s] += ctx->tok.decode_token(next_id[s]);
                gens[s]++;
                total_gen_tok++;
                if (gens[s] >= max_g[s]) {
                    done[s] = true;
                    continue;
                }
                step_ids[active] = next_id[s];
                step_pos[active] = pos[s]++;
                step_slots[active] = s;
                active++;
            }
            if (active == 0) break;

            ctx->forward_batch_slots(step_ids, step_pos, step_slots, active, ctx->blogits.data());
            for (int a = 0; a < active; ++a) {
                int s = step_slots[a];
                next_id[s] = fast_argmax(
                    ctx->blogits.data() + (size_t)a * ctx->hdr.vocab_size,
                    ctx->hdr.vocab_size
                );
            }
        }
        double td1 = now_ms();
        total_decode_ms += (td1 - td0);

        for (int s = 0; s < wave; ++s) {
            int idx = base_i + s;
            if (out_bufs && out_bufs[idx] && out_caps && out_caps[idx] > 0) {
                size_t n = std::min(results[s].size(), out_caps[idx] - 1);
                memcpy(out_bufs[idx], results[s].data(), n);
                out_bufs[idx][n] = '\0';
            }
        }
    }

    if (stats) {
        stats->prompt_tokens = total_prompt_tok;
        stats->gen_tokens = total_gen_tok;
        stats->prefill_ms = total_prefill_ms;
        stats->decode_ms = total_decode_ms;
        stats->tok_per_sec = (total_gen_tok > 0 && total_decode_ms > 0)
            ? (total_gen_tok * 1000.0 / total_decode_ms) : 0.0;
        stats->model_bytes = ctx->file_size;
        stats->kv_cache_bytes = ctx->kv_bytes;
    }
    return total_gen_tok;
}

extern "C" void plamo3_get_spec_stats(
    Plamo3Ctx* ctx,
    int* out_drafted,
    int* out_accepted,
    int* out_verify_calls
) {
    if (!ctx) return;
    if (out_drafted)      *out_drafted      = ctx->spec_drafted;
    if (out_accepted)     *out_accepted     = ctx->spec_accepted;
    if (out_verify_calls) *out_verify_calls = ctx->spec_verify_calls;
}

static void repack_q4_0_to_r4_block(const uint8_t* src_rows, uint8_t* dst_tile, int nb) {
    const size_t rb = (size_t)nb * 18;
    for (int b = 0; b < nb; ++b) {
        uint8_t* dst = dst_tile + (size_t)b * 72;
        for (int k = 0; k < 4; ++k) {
            const uint8_t* sb = src_rows + (size_t)k * rb + (size_t)b * 18;
            memcpy(dst + k * 2, sb, 2);
            memcpy(dst + 8 + k * 16, sb + 2, 16);
        }
    }
}

extern "C" int plamo3_repack_p3q(const char* in_p3q_path, const char* out_p3q_path) {
    if (!in_p3q_path || !out_p3q_path) return -1;
    int fd = open(in_p3q_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 192) { close(fd); return -3; }
    uint8_t* base = (uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -4; }

    P3QHeader hdr{};
    memcpy(&hdr, base, sizeof(P3QHeader));
    if (memcmp(hdr.magic, "PLAMO3N\0", 8) != 0 || hdr.version != 1) {
        munmap(base, (size_t)st.st_size); close(fd); return -5;
    }

    FILE* out_f = fopen(out_p3q_path, "wb");
    if (!out_f) { munmap(base, (size_t)st.st_size); close(fd); return -6; }

    // Copy everything before weights_offset (header + tokenizer + padding)
    P3QHeader new_hdr = hdr;
    if (new_hdr.qtype_attn == QT_Q4_0) new_hdr.qtype_attn = QT_Q4_0_R4;
    if (new_hdr.qtype_mlp  == QT_Q4_0) new_hdr.qtype_mlp  = QT_Q4_0_R4;
    if (new_hdr.qtype_head == QT_Q4_0) new_hdr.qtype_head = QT_Q4_0_R4;

    fwrite(&new_hdr, 1, sizeof(P3QHeader), out_f);
    if (hdr.weights_offset > sizeof(P3QHeader)) {
        fwrite(base + sizeof(P3QHeader), 1, (size_t)hdr.weights_offset - sizeof(P3QHeader), out_f);
    }

    size_t off = (size_t)hdr.weights_offset;
    auto write_pad = [&](size_t target_off) {
        size_t cur = (size_t)ftell(out_f);
        if (target_off > cur) {
            std::vector<uint8_t> z(target_off - cur, 0);
            fwrite(z.data(), 1, z.size(), out_f);
        }
    };
    auto copy_raw = [&](size_t bytes) {
        off = align64(off);
        write_pad(off);
        fwrite(base + off, 1, bytes, out_f);
        off += bytes;
    };
    auto process_mat = [&](uint32_t rows, uint32_t cols, uint32_t old_qt, uint32_t new_qt) {
        size_t rb = row_bytes(cols, old_qt);
        size_t total = (size_t)rows * rb;
        off = align64(off);
        write_pad(off);
        if (old_qt == QT_Q4_0 && new_qt == QT_Q4_0_R4) {
            int nb = (int)(cols / 32);
            std::vector<uint8_t> tile(4 * rb);
            uint32_t r = 0;
            for (; r + 3 < rows; r += 4) {
                repack_q4_0_to_r4_block(base + off + (size_t)r * rb, tile.data(), nb);
                fwrite(tile.data(), 1, 4 * rb, out_f);
            }
            if (r < rows) {
                fwrite(base + off + (size_t)r * rb, 1, (size_t)(rows - r) * rb, out_f);
            }
        } else {
            fwrite(base + off, 1, total, out_f);
        }
        off += total;
    };

    uint32_t H = hdr.hidden_size;
    uint32_t I = hdr.intermediate_size;
    uint32_t QDIM = hdr.num_heads * hdr.head_dim;
    uint32_t QKVDIM = QDIM + 2 * hdr.head_dim;

    // Keep embed as QT_Q4_0 (single-row lookup)
    copy_raw((size_t)hdr.vocab_size * row_bytes(H, hdr.qtype_embed));
    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        copy_raw(H * sizeof(float));
        copy_raw(hdr.head_dim * sizeof(float));
        copy_raw(hdr.head_dim * sizeof(float));
        process_mat(QKVDIM, H, hdr.qtype_attn, new_hdr.qtype_attn);
        process_mat(H, QDIM, hdr.qtype_attn, new_hdr.qtype_attn);
        copy_raw(H * sizeof(float));
        copy_raw(H * sizeof(float));
        process_mat(I * 2, H, hdr.qtype_mlp, new_hdr.qtype_mlp);
        process_mat(H, I, hdr.qtype_mlp, new_hdr.qtype_mlp);
        copy_raw(H * sizeof(float));
    }
    copy_raw(H * sizeof(float));
    process_mat(hdr.vocab_size, H, hdr.qtype_head, new_hdr.qtype_head);

    int io_err = (fflush(out_f) != 0 || ferror(out_f) != 0);
    fclose(out_f);
    munmap(base, (size_t)st.st_size);
    close(fd);
    if (io_err) { remove(out_p3q_path); return -7; }
    return 0;
}

#ifdef PLAMO3_MAIN
static int stream_stdout(const char* piece, void*) {
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* src   = "";
    const char* tgt   = "ja";
    const char* form  = "";
    const char* text  = nullptr;
    int threads = 4;
    int max_tok = 0;
    int max_ctx = 2048;

    const char* repack_in = nullptr;
    const char* repack_out = nullptr;
    const char* batch_arg = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) src = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) tgt = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) form = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(argv[i], "-B") && i + 1 < argc) batch_arg = argv[++i];
        else if (!strcmp(argv[i], "-j") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-spec")) setenv("PLAMO3_NO_SPEC", "1", 1);
        else if (!strcmp(argv[i], "--no-prefix")) setenv("PLAMO3_NO_PREFIX_CACHE", "1", 1);
        else if (!strcmp(argv[i], "--no-cache")) setenv("PLAMO3_NO_CACHE", "1", 1);
        else if (!strcmp(argv[i], "--no-fuse-lm")) setenv("PLAMO3_NO_FUSE_LM", "1", 1);
        else if (!strcmp(argv[i], "--target-device") && i + 1 < argc) plamo3_set_target_device(parse_target_device_str(argv[++i]));
        else if (!strncmp(argv[i], "--target-device=", 16)) plamo3_set_target_device(parse_target_device_str(argv[i] + 16));
        else if (!strcmp(argv[i], "--show-profile")) { printf("%s\n", plamo3_get_device_profile()); return 0; }
        else if (!strcmp(argv[i], "-R") && i + 2 < argc) { repack_in = argv[++i]; repack_out = argv[++i]; }
    }
    if (repack_in && repack_out) {
        double tr0 = now_ms();
        int rc = plamo3_repack_p3q(repack_in, repack_out);
        double tr1 = now_ms();
        if (rc != 0) { fprintf(stderr, "Repack failed: %d\n", rc); return 1; }
        fprintf(stderr, "[plamo3-nano] repacked %s -> %s (Q4_0_R4) in %.1fms\n", repack_in, repack_out, tr1 - tr0);
        return 0;
    }
    if (!model || (!text && !batch_arg)) {
        fprintf(stderr, "Usage: %s -m model.p3q -s en -t ja [-f polite|plain] [-j 4] -p \"text\"\n", argv[0]);
        fprintf(stderr, "       %s -m model.p3q -s en -t ja -B \"p1|||p2|||p3|||p4\"\n", argv[0]);
        fprintf(stderr, "       %s -R in.p3q out.p3q  (lossless Q4_0 -> Q4_0_R4 repack)\n", argv[0]);
        return 1;
    }

    double t_load0 = now_ms();
    Plamo3Ctx* ctx = plamo3_open(model, max_ctx, threads);
    if (!ctx) { fprintf(stderr, "Failed to open %s\n", model); return 1; }
    double t_load1 = now_ms();

    Plamo3Stats st{};
    if (batch_arg) {
        std::vector<std::string> parts;
        std::string s(batch_arg);
        size_t p0 = 0;
        while (true) {
            size_t p1 = s.find("|||", p0);
            if (p1 == std::string::npos) { parts.push_back(s.substr(p0)); break; }
            parts.push_back(s.substr(p0, p1 - p0));
            p0 = p1 + 3;
        }
        int cnt = (int)parts.size();
        std::vector<const char*> ptrs(cnt);
        std::vector<std::vector<char>> bufs(cnt, std::vector<char>(65536, 0));
        std::vector<char*> outp(cnt);
        std::vector<size_t> caps(cnt, 65536);
        for (int i = 0; i < cnt; ++i) { ptrs[i] = parts[i].c_str(); outp[i] = bufs[i].data(); }
        int rc = plamo3_translate_batch(ctx, ptrs.data(), cnt, src, tgt, form, max_tok, outp.data(), caps.data(), &st);
        if (rc < 0) { fprintf(stderr, "Batch error: %d\n", rc); plamo3_close(ctx); return 1; }
        for (int i = 0; i < cnt; ++i) {
            if (i > 0) fputs("|||", stdout);
            fputs(outp[i], stdout);
        }
        fputc('\n', stdout);
    } else {
        int rc = plamo3_translate(ctx, text, src, tgt, form, max_tok, stream_stdout, nullptr, nullptr, 0, &st);
        fputc('\n', stdout);
        if (rc < 0) { fprintf(stderr, "Translate error: %d\n", rc); plamo3_close(ctx); return 1; }
    }

    int sd = 0, sa = 0, sv = 0;
    plamo3_get_spec_stats(ctx, &sd, &sa, &sv);
    fprintf(stderr,
        "[plamo3-nano] load=%.1fms | prompt=%d tok (%.1fms) | gen=%d tok (%.1fms, %.2f tok/s) | spec=%d/%d (%d calls) | model=%.1f MiB | kv=%.2f MiB\n",
        t_load1 - t_load0, st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec,
        sa, sd, sv, st.model_bytes / (1024.0 * 1024.0), st.kv_cache_bytes / (1024.0 * 1024.0));
    plamo3_close(ctx);
    return 0;
}
#endif
