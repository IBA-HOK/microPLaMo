/*
 * plamo3_nano.cpp - Ultra-Minimal Single-File Inference Engine for PLaMo 3 Translate 0.8B
 *
 * Target: Nothing Phone (2) (Snapdragon 8+ Gen 1, ARMv9 Cortex-X2 + 3x Cortex-A710, NEON dotprod)
 * Also compiles with AVX2 on x86_64 Linux/macOS for instant verification.
 *
 * Zero external dependencies (only libc / libm / pthread).
 * Build (Android/Termux ARM64):
 *   clang++ -Os -flto -fno-exceptions -fno-rtti -march=armv8-a \
 *     -ffunction-sections -fdata-sections -Wl,--gc-sections -DPLAMO3_MAIN \
 *     plamo3_nano.cpp -o plamo3-nano -lpthread -lm && strip -s plamo3-nano
 * Build (Linux x86_64):
 *   g++ -O3 -march=native -flto -fno-exceptions -fno-rtti -DPLAMO3_MAIN \
 *     plamo3_nano.cpp -o plamo3-nano -lpthread -lm && strip -s plamo3-nano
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
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Linux/Android AArch64 exposes per-process CPU capabilities through auxv.
// Never enable dotprod globally: only this isolated kernel may contain SDOT.
#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#define PLAMO3_RUNTIME_DOTPROD 1
#if defined(__clang__)
#define PLAMO3_DOTPROD_ATTR __attribute__((target("dotprod"), noinline))
#elif defined(__GNUC__)
#define PLAMO3_DOTPROD_ATTR __attribute__((target("+dotprod"), noinline))
#endif
#endif

namespace {

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static inline float fp16_to_fp32(uint16_t h) {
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

static inline size_t align64(size_t x) { return (x + 63u) & ~63u; }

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

enum QType : uint32_t { QT_Q4_0 = 0, QT_Q3_0 = 1, QT_Q2_A64 = 2 };

static inline size_t row_bytes(uint32_t cols, uint32_t qtype) {
    if (qtype == QT_Q4_0)   return (cols / 32) * 18;
    if (qtype == QT_Q3_0)   return (cols / 32) * 14;
    if (qtype == QT_Q2_A64) return (cols / 64) * 20;
    return 0;
}

/* ===================== Quantized Activation Buffer (Q8_0) ===================== */
struct ActQ8 {
    std::vector<int8_t> q;     // len = cols
    std::vector<float>  s32;   // len = cols / 32
    std::vector<float>  s64;   // len = cols / 64
    std::vector<float>  sum64; // sum of float x per 64-block (for Q2_A64 offset)
};

static void quantize_act_q8(const float* x, int cols, ActQ8& act) {
    if ((int)act.q.size() < cols) {
        act.q.resize(cols);
        act.s32.resize(cols / 32);
        act.s64.resize(cols / 64);
        act.sum64.resize(cols / 64);
    }
    int nb32 = cols / 32;
    for (int b = 0; b < nb32; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        act.s32[b] = d;
        int8_t* qb = act.q.data() + b * 32;
        for (int i = 0; i < 32; ++i) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
    int nb64 = cols / 64;
    for (int b = 0; b < nb64; ++b) {
        const float* xb = x + b * 64;
        float s = 0.0f;
        for (int i = 0; i < 64; ++i) s += xb[i];
        act.sum64[b] = s;
    }
}

/* ===================== Fast Dot Products (runtime ARM64 SDOT / baseline NEON / x86 AVX2 / Scalar) ===================== */
#if defined(PLAMO3_RUNTIME_DOTPROD)
static bool cpu_has_dotprod() {
    static const bool available = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return available;
}
static PLAMO3_DOTPROD_ATTR float dot_q4_0_q8_sdot(const uint8_t* wrow, const ActQ8& act, int cols) {
    int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* qx = act.q.data();
    const float*  sx = act.s32.data();

    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = fp16_to_fp32(dh);
        uint8x16_t packed = vld1q_u8(blk + 2);
        int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), sub8);
        int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), sub8);
        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w0, x0);
        acc = vdotq_s32(acc, w1, x1);
        int32_t s = vaddvq_s32(acc);
        sumf += (dw * sx[b]) * (float)s;
    }
    return sumf;
}
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
static float dot_q4_0_q8_neon(const uint8_t* wrow, const ActQ8& act, int cols) {
    int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* qx = act.q.data();
    const float*  sx = act.s32.data();

    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t  sub8    = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = fp16_to_fp32(dh);
        uint8x16_t packed = vld1q_u8(blk + 2);
        int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), sub8);
        int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), sub8);
        int8x16_t x0 = vld1q_s8(qx + b * 32);
        int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
        // Four signed eight-lane products fit comfortably in int16 lanes.
        // ARMv8-A NEON widening multiply/accumulate, no SDOT required.
        int16x8_t acc = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        acc = vmlal_s8(acc, vget_high_s8(w0), vget_high_s8(x0));
        acc = vmlal_s8(acc, vget_low_s8(w1), vget_low_s8(x1));
        acc = vmlal_s8(acc, vget_high_s8(w1), vget_high_s8(x1));
        int32_t s = vaddlvq_s16(acc);
        sumf += (dw * sx[b]) * (float)s;
    }
    return sumf;
}
#endif
static inline float dot_q4_0_q8(const uint8_t* wrow, const ActQ8& act, int cols) {
    int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* qx = act.q.data();
    const float*  sx = act.s32.data();

#if defined(PLAMO3_RUNTIME_DOTPROD)
    using DotKernel = float (*)(const uint8_t*, const ActQ8&, int);
    static const DotKernel kernel = cpu_has_dotprod() ? dot_q4_0_q8_sdot : dot_q4_0_q8_neon;
    return kernel(wrow, act, cols);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return dot_q4_0_q8_neon(wrow, act, cols);
#elif defined(__AVX2__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i sub8    = _mm256_set1_epi8(8);
    const __m256i ones16  = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = fp16_to_fp32(dh);
        __m128i p = _mm_loadu_si128((const __m128i*)(blk + 2));
        __m128i lo = _mm_and_si128(p, mask_lo);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask_lo);
        __m256i w  = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), sub8);
        __m256i x  = _mm256_loadu_si256((const __m256i*)(qx + b * 32));
        // Signed x Signed via sign-abs trick: maddubs(abs(w), sign(x, w))
        __m256i aw = _mm256_sign_epi8(w, w);
        __m256i sxw = _mm256_sign_epi8(x, w);
        __m256i prod16 = _mm256_maddubs_epi16(aw, sxw);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m128i lo128 = _mm256_castsi256_si128(prod32);
        __m128i hi128 = _mm256_extracti128_si256(prod32, 1);
        __m128i sum128 = _mm_add_epi32(lo128, hi128);
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
        int32_t s = _mm_cvtsi128_si32(sum128);
        sumf += (dw * sx[b]) * (float)s;
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        const int8_t* xb = qx + b * 32;
        int32_t s = 0;
        for (int j = 0; j < 16; ++j) {
            int w0 = (int)(qs[j] & 0x0F) - 8;
            int w1 = (int)(qs[j] >> 4) - 8;
            s += w0 * xb[j] + w1 * xb[j + 16];
        }
        sumf += (dw * sx[b]) * (float)s;
    }
#endif
    return sumf;
}

static inline float dot_q3_0_q8(const uint8_t* wrow, const ActQ8& act, int cols) {
    int nb = cols / 32;
    float sumf = 0.0f;
    const int8_t* qx = act.q.data();
    const float*  sx = act.s32.data();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 14;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        const int8_t* xb = qx + b * 32;
        int32_t s = 0;
        for (int g = 0; g < 4; ++g) {
            uint32_t bits = (uint32_t)qs[g * 3]
                          | ((uint32_t)qs[g * 3 + 1] << 8)
                          | ((uint32_t)qs[g * 3 + 2] << 16);
            const int8_t* xg = xb + g * 8;
            s += ((int)((bits >>  0) & 7) - 4) * xg[0];
            s += ((int)((bits >>  3) & 7) - 4) * xg[1];
            s += ((int)((bits >>  6) & 7) - 4) * xg[2];
            s += ((int)((bits >>  9) & 7) - 4) * xg[3];
            s += ((int)((bits >> 12) & 7) - 4) * xg[4];
            s += ((int)((bits >> 15) & 7) - 4) * xg[5];
            s += ((int)((bits >> 18) & 7) - 4) * xg[6];
            s += ((int)((bits >> 21) & 7) - 4) * xg[7];
        }
        sumf += (dw * sx[b]) * (float)s;
    }
    return sumf;
}

static inline float dot_q2_a64_q8(const uint8_t* wrow, const ActQ8& act, int cols) {
    int nb = cols / 64;
    float sumf = 0.0f;
    const int8_t* qx = act.q.data();
    const float*  sx = act.s32.data();
    const float*  sum64 = act.sum64.data();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + b * 20;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        float dw = fp16_to_fp32(dh);
        float mw = fp16_to_fp32(mh);
        const uint8_t* qs = blk + 4;
        const int8_t* xb0 = qx + b * 64;
        const int8_t* xb1 = xb0 + 32;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 8; ++i) {
            uint8_t p = qs[i];
            s0 += (int)( p       & 3) * xb0[i * 4 + 0];
            s0 += (int)((p >> 2) & 3) * xb0[i * 4 + 1];
            s0 += (int)((p >> 4) & 3) * xb0[i * 4 + 2];
            s0 += (int)((p >> 6) & 3) * xb0[i * 4 + 3];
        }
        for (int i = 0; i < 8; ++i) {
            uint8_t p = qs[i + 8];
            s1 += (int)( p       & 3) * xb1[i * 4 + 0];
            s1 += (int)((p >> 2) & 3) * xb1[i * 4 + 1];
            s1 += (int)((p >> 4) & 3) * xb1[i * 4 + 2];
            s1 += (int)((p >> 6) & 3) * xb1[i * 4 + 3];
        }
        sumf += mw * sum64[b] + dw * (sx[b * 2] * (float)s0 + sx[b * 2 + 1] * (float)s1);
    }
    return sumf;
}

static void dequant_row(const uint8_t* wrow, float* out, int cols, uint32_t qtype) {
    if (qtype == QT_Q4_0) {
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 18;
            uint16_t dh; memcpy(&dh, blk, 2);
            float d = fp16_to_fp32(dh);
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
            uint16_t dh; memcpy(&dh, blk, 2);
            float d = fp16_to_fp32(dh);
            const uint8_t* qs = blk + 2;
            float* o = out + b * 32;
            for (int g = 0; g < 4; ++g) {
                uint32_t bits = (uint32_t)qs[g * 3]
                              | ((uint32_t)qs[g * 3 + 1] << 8)
                              | ((uint32_t)qs[g * 3 + 2] << 16);
                for (int k = 0; k < 8; ++k) {
                    o[g * 8 + k] = d * ((int)((bits >> (3 * k)) & 7) - 4);
                }
            }
        }
    } else {
        int nb = cols / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 20;
            uint16_t dh, mh;
            memcpy(&dh, blk, 2);
            memcpy(&mh, blk + 2, 2);
            float d = fp16_to_fp32(dh);
            float m = fp16_to_fp32(mh);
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

/* ===================== Minimal Persistent Thread Pool ===================== */
struct MatVecJob {
    const uint8_t* w;
    const ActQ8*   act;
    float*         out;
    int            rows;
    int            cols;
    uint32_t       qtype;
    size_t         rb;
};

struct ThreadPool {
    int n_threads = 1;
    std::vector<pthread_t> threads;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  cv_work = PTHREAD_COND_INITIALIZER;
    pthread_cond_t  cv_done = PTHREAD_COND_INITIALIZER;
    bool stop = false;
    uint64_t epoch = 0;
    int active = 0;
    MatVecJob job{};

    static void run_slice(const MatVecJob& j, int tid, int nt) {
        int r0 = (j.rows * tid) / nt;
        int r1 = (j.rows * (tid + 1)) / nt;
        if (j.qtype == QT_Q4_0) {
            for (int r = r0; r < r1; ++r)
                j.out[r] = dot_q4_0_q8(j.w + (size_t)r * j.rb, *j.act, j.cols);
        } else if (j.qtype == QT_Q3_0) {
            for (int r = r0; r < r1; ++r)
                j.out[r] = dot_q3_0_q8(j.w + (size_t)r * j.rb, *j.act, j.cols);
        } else {
            for (int r = r0; r < r1; ++r)
                j.out[r] = dot_q2_a64_q8(j.w + (size_t)r * j.rb, *j.act, j.cols);
        }
    }

    struct WorkerArg { ThreadPool* pool; int tid; };
    std::vector<WorkerArg> args;

    static void* worker_fn(void* p) {
        auto* wa = (WorkerArg*)p;
        ThreadPool* pool = wa->pool;
        int tid = wa->tid;
        uint64_t seen = 0;
        for (;;) {
            pthread_mutex_lock(&pool->mu);
            while (!pool->stop && pool->epoch == seen) {
                pthread_cond_wait(&pool->cv_work, &pool->mu);
            }
            if (pool->stop) {
                pthread_mutex_unlock(&pool->mu);
                return nullptr;
            }
            seen = pool->epoch;
            MatVecJob j = pool->job;
            pthread_mutex_unlock(&pool->mu);

            run_slice(j, tid, pool->n_threads);

            pthread_mutex_lock(&pool->mu);
            if (--pool->active == 0) pthread_cond_signal(&pool->cv_done);
            pthread_mutex_unlock(&pool->mu);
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
        stop = true;
        pthread_cond_broadcast(&cv_work);
        pthread_mutex_unlock(&mu);
        for (auto& t : threads) pthread_join(t, nullptr);
        threads.clear();
    }

    void matvec(const uint8_t* w, const ActQ8& act, float* out, int rows, int cols, uint32_t qtype) {
        MatVecJob j{w, &act, out, rows, cols, qtype, row_bytes(cols, qtype)};
        if (n_threads <= 1 || rows < 256) {
            run_slice(j, 0, 1);
            return;
        }
        pthread_mutex_lock(&mu);
        job = j;
        active = n_threads - 1;
        epoch++;
        pthread_cond_broadcast(&cv_work);
        pthread_mutex_unlock(&mu);

        run_slice(j, 0, n_threads);

        pthread_mutex_lock(&mu);
        while (active > 0) pthread_cond_wait(&cv_done, &mu);
        pthread_mutex_unlock(&mu);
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

    // Compact byte-level prefix trie for fast Viterbi DP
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

        // Build temporary adjacency trie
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

        // Flatten trie for cache locality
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
        const int64_t UNK_COST = 10000000LL; // -UNKNOWN_SCORE
        std::vector<int64_t> dp(n + 1, INF);
        std::vector<int32_t> best_id(n + 1, -1);
        std::vector<int32_t> best_len(n + 1, 1);
        dp[n] = 0;

        for (int i = (int)n - 1; i >= 0; --i) {
            // Byte fallback (1 UTF-8 character)
            int clen = utf8_char_len((uint8_t)s[i]);
            if (i + clen > (int)n) clen = 1;
            dp[i] = dp[i + clen] + UNK_COST;
            best_id[i] = -1;
            best_len[i] = clen;

            // Prefix trie walk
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

    // Split on repeated spaces (>=2) and repeated chars (>=4), then encode each piece
    void encode_plain(const std::string& text, std::vector<int32_t>& out) const {
        size_t i = 0, n = text.size();
        size_t seg_start = 0;
        while (i < n) {
            // Check >=2 spaces
            if (text[i] == ' ') {
                size_t j = i;
                while (j < n && text[j] == ' ') j++;
                if (j - i >= 2) {
                    encode_segment(text.data() + seg_start, i - seg_start, out);
                    encode_segment(text.data() + i, j - i, out);
                    seg_start = j;
                    i = j;
                    continue;
                }
            }
            // Check >=4 identical UTF-8 chars
            int clen = utf8_char_len((uint8_t)text[i]);
            if (i + clen <= n) {
                size_t j = i + clen;
                int count = 1;
                while (j + clen <= n && memcmp(text.data() + i, text.data() + j, clen) == 0) {
                    j += clen;
                    count++;
                }
                if (count >= 4) {
                    encode_segment(text.data() + seg_start, i - seg_start, out);
                    encode_segment(text.data() + i, j - i, out);
                    seg_start = j;
                    i = j;
                    continue;
                }
            }
            i += (size_t)clen;
        }
        if (seg_start < n) {
            encode_segment(text.data() + seg_start, n - seg_start, out);
        }
    }

    void encode(const std::string& text, std::vector<int32_t>& out) const {
        // Split around <|plamo:...|> special tokens
        size_t pos = 0;
        while (pos < text.size()) {
            size_t st = text.find("<|plamo:", pos);
            if (st == std::string::npos) {
                encode_plain(text.substr(pos), out);
                break;
            }
            size_t en = text.find("|>", st + 8);
            if (en == std::string::npos || en - st > 72) {
                encode_plain(text.substr(pos), out);
                break;
            }
            if (st > pos) encode_plain(text.substr(pos, st - pos), out);
            std::string sp = text.substr(st, en + 2 - st);
            auto it = special_map.find(sp);
            if (it != special_map.end()) out.push_back(it->second);
            else encode_plain(sp, out);
            pos = en + 2;
        }
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= pieces.size()) return "";
        if (flags[id] == 2) {
            // "<0xXX>"
            unsigned int b = 0;
            sscanf(pieces[id].c_str() + 3, "%2x", &b);
            char c = (char)b;
            return std::string(&c, 1);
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
    int  capacity = 0; // window_size for SWA, max_ctx for full
    std::vector<int8_t> k_q;   // [capacity, head_dim]
    std::vector<float>  k_s;   // [capacity]
    std::vector<int8_t> v_q;   // [capacity, head_dim]
    std::vector<float>  v_s;   // [capacity]
};

static inline void quantize_vec_q8(const float* src, int n, int8_t* dst, float* out_scale) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *out_scale = d;
    for (int i = 0; i < n; ++i) {
        int v = (int)lrintf(src[i] * id);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        dst[i] = (int8_t)v;
    }
}

static inline void rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

} // namespace

/* ===================== Main Context ===================== */
struct Plamo3Ctx {
    int            fd = -1;
    uint8_t*       mmap_base = nullptr;
    size_t         file_size = 0;
    P3QHeader      hdr{};
    Tokenizer      tok;
    ThreadPool     pool;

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

    // Scratch buffers
    std::vector<float> x, h, qkv, attn_out, mlp_h, mlp_act, logits, scores;
    ActQ8 act_q8;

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
    }

    inline void apply_rope(float* v, int pos, bool is_full) const {
        int dh = (int)hdr.head_dim / 2;
        const float* invf = is_full ? inv_freq_full.data() : inv_freq_local.data();
        float conc = is_full ? yarn_conc : 1.0f;
        for (int i = 0; i < dh; ++i) {
            float ang = (float)pos * invf[i];
            float c = cosf(ang) * conc;
            float s = sinf(ang) * conc;
            float x1 = v[i];
            float x2 = v[i + dh];
            v[i]      = x1 * c - x2 * s;
            v[i + dh] = x2 * c + x1 * s;
        }
    }

    void forward_token(int32_t token_id, int pos, bool compute_logits) {
        int H = (int)hdr.hidden_size;
        int I = (int)hdr.intermediate_size;
        int NH = (int)hdr.num_heads;
        int HD = (int)hdr.head_dim;
        int QDIM = NH * HD;
        int QKVDIM = QDIM + 2 * HD; // num_kv_heads == 1

        // 1. Embedding lookup
        size_t emb_rb = row_bytes(H, hdr.qtype_embed);
        dequant_row(embed_w + (size_t)token_id * emb_rb, x.data(), H, hdr.qtype_embed);

        // 2. Transformer layers
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            const auto& lw = layers[l];
            auto& lkv = kv[l];

            // Pre-attention RMSNorm
            rms_norm(x.data(), lw.pre_mixer_norm, h.data(), H, hdr.rms_norm_eps);

            // QKV projection
            quantize_act_q8(h.data(), H, act_q8);
            pool.matvec(lw.qkv_proj, act_q8, qkv.data(), QKVDIM, H, hdr.qtype_attn);

            float* q_ptr = qkv.data();
            float* k_ptr = q_ptr + QDIM;
            float* v_ptr = k_ptr + HD;

            // Q/K RMSNorm + RoPE
            for (int hd = 0; hd < NH; ++hd) {
                rms_norm(q_ptr + hd * HD, lw.q_norm, q_ptr + hd * HD, HD, hdr.rms_norm_eps);
                apply_rope(q_ptr + hd * HD, pos, lkv.is_full);
            }
            rms_norm(k_ptr, lw.k_norm, k_ptr, HD, hdr.rms_norm_eps);
            apply_rope(k_ptr, pos, lkv.is_full);

            // Store quantized K, V into ring buffer
            int slot = pos % lkv.capacity;
            quantize_vec_q8(k_ptr, HD, lkv.k_q.data() + (size_t)slot * HD, &lkv.k_s[slot]);
            quantize_vec_q8(v_ptr, HD, lkv.v_q.data() + (size_t)slot * HD, &lkv.v_s[slot]);

            // MQA Attention (16 Q heads -> 1 KV head)
            int start_pos = lkv.is_full ? 0 : std::max(0, pos - (int)hdr.window_size + 1);
            int att_len = pos - start_pos + 1;
            float inv_sqrt_d = 1.0f / sqrtf((float)HD);

            for (int hd = 0; hd < NH; ++hd) {
                const float* qh = q_ptr + hd * HD;
                float max_s = -1e30f;
                for (int t = 0; t < att_len; ++t) {
                    int p = start_pos + t;
                    int sl = p % lkv.capacity;
                    const int8_t* kq = lkv.k_q.data() + (size_t)sl * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qh[d] * (float)kq[d];
                    float sc = dot * lkv.k_s[sl] * inv_sqrt_d;
                    scores[t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < att_len; ++t) {
                    scores[t] = expf(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_sum = 1.0f / sum_e;
                float* oh = attn_out.data() + hd * HD;
                memset(oh, 0, sizeof(float) * HD);
                for (int t = 0; t < att_len; ++t) {
                    int p = start_pos + t;
                    int sl = p % lkv.capacity;
                    float w = (scores[t] * inv_sum) * lkv.v_s[sl];
                    const int8_t* vq = lkv.v_q.data() + (size_t)sl * HD;
                    for (int d = 0; d < HD; ++d) oh[d] += w * (float)vq[d];
                }
            }

            // O projection + post_mixer_norm + residual
            quantize_act_q8(attn_out.data(), QDIM, act_q8);
            pool.matvec(lw.o_proj, act_q8, h.data(), H, QDIM, hdr.qtype_attn);
            rms_norm(h.data(), lw.post_mixer_norm, h.data(), H, hdr.rms_norm_eps);
            for (int i = 0; i < H; ++i) x[i] += h[i];

            // Pre-MLP RMSNorm + gate_up_proj + SwiGLU
            rms_norm(x.data(), lw.pre_mlp_norm, h.data(), H, hdr.rms_norm_eps);
            quantize_act_q8(h.data(), H, act_q8);
            pool.matvec(lw.gate_up_proj, act_q8, mlp_h.data(), I * 2, H, hdr.qtype_mlp);
            for (int i = 0; i < I; ++i) {
                float g = mlp_h[i];
                float u = mlp_h[i + I];
                mlp_act[i] = (g / (1.0f + expf(-g))) * u;
            }

            // down_proj + post_mlp_norm + residual
            quantize_act_q8(mlp_act.data(), I, act_q8);
            pool.matvec(lw.down_proj, act_q8, h.data(), H, I, hdr.qtype_mlp);
            rms_norm(h.data(), lw.post_mlp_norm, h.data(), H, hdr.rms_norm_eps);
            for (int i = 0; i < H; ++i) x[i] += h[i];
        }

        if (compute_logits) {
            rms_norm(x.data(), final_norm, h.data(), H, hdr.rms_norm_eps);
            quantize_act_q8(h.data(), H, act_q8);
            pool.matvec(lm_head_w, act_q8, logits.data(), (int)hdr.vocab_size, H, hdr.qtype_head);
        }
    }
};

extern "C" const char* plamo3_cpu_kernel(void) {
#if defined(PLAMO3_RUNTIME_DOTPROD)
    return cpu_has_dotprod() ? "SDOT" : "NEON";
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return "NEON";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

extern "C" Plamo3Ctx* plamo3_open(const char* model_path, int max_ctx, int n_threads) {
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 192) { close(fd); return nullptr; }
    void* base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return nullptr; }
    madvise(base, (size_t)st.st_size, MADV_WILLNEED);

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

    // Bind tensor pointers directly into mmap (zero-copy!)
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
    ctx->scores.resize(ctx->max_ctx);

    ctx->init_rope();
    ctx->pool.init(n_threads > 0 ? n_threads : 4);
    return ctx;
}

extern "C" void plamo3_close(Plamo3Ctx* ctx) {
    if (!ctx) return;
    ctx->pool.destroy();
    if (ctx->mmap_base) munmap(ctx->mmap_base, ctx->file_size);
    if (ctx->fd >= 0) close(ctx->fd);
    delete ctx;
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
    // Build exact PFML3 translation prompt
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

    std::vector<int32_t> ids;
    ctx->tok.encode(prompt, ids);
    if ((int)ids.size() >= ctx->max_ctx - 2) return -2;

    double t0 = now_ms();
    int pos = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        bool last = (i + 1 == ids.size());
        ctx->forward_token(ids[i], pos++, last);
    }
    double t1 = now_ms();

    std::string result;
    int gen = 0;
    if (max_new_tokens <= 0) max_new_tokens = ctx->max_ctx - pos;
    if (pos + max_new_tokens > ctx->max_ctx) max_new_tokens = ctx->max_ctx - pos;

    for (int step = 0; step < max_new_tokens; ++step) {
        // Greedy argmax (temperature=0.0 is optimal for PLaMo 3 Translate)
        int32_t next_id = 0;
        float best = ctx->logits[0];
        for (uint32_t v = 1; v < ctx->hdr.vocab_size; ++v) {
            if (ctx->logits[v] > best) { best = ctx->logits[v]; next_id = (int32_t)v; }
        }
        // Active Early-Stop on <|plamo:tag|>, <|plamo:eos|>, <|plamo:bos|>
        if (next_id == (int32_t)ctx->hdr.tag_id ||
            next_id == (int32_t)ctx->hdr.eos_id ||
            next_id == (int32_t)ctx->hdr.bos_id) {
            break;
        }
        std::string piece = ctx->tok.decode_token(next_id);
        result += piece;
        gen++;
        if (cb && cb(piece.c_str(), user_data) != 0) break;
        if (step + 1 < max_new_tokens) {
            ctx->forward_token(next_id, pos++, true);
        }
    }
    double t2 = now_ms();

    if (out_buf && out_buf_cap > 0) {
        size_t n = std::min(result.size(), out_buf_cap - 1);
        memcpy(out_buf, result.data(), n);
        out_buf[n] = '\0';
    }
    if (stats) {
        stats->prompt_tokens = (int)ids.size();
        stats->gen_tokens = gen;
        stats->prefill_ms = t1 - t0;
        stats->decode_ms = t2 - t1;
        stats->tok_per_sec = (gen > 0 && (t2 - t1) > 0) ? (gen * 1000.0 / (t2 - t1)) : 0.0;
        stats->model_bytes = ctx->file_size;
        stats->kv_cache_bytes = ctx->kv_bytes;
    }
    return gen;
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

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) src = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) tgt = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) form = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(argv[i], "-j") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) max_ctx = atoi(argv[++i]);
    }
    if (!model || !text) {
        fprintf(stderr, "Usage: %s -m model.p3q -s en -t ja [-f polite|plain] [-j 4] -p \"text\"\n", argv[0]);
        return 1;
    }

    double t_load0 = now_ms();
    Plamo3Ctx* ctx = plamo3_open(model, max_ctx, threads);
    if (!ctx) { fprintf(stderr, "Failed to open %s\n", model); return 1; }
    double t_load1 = now_ms();

    Plamo3Stats st{};
    int rc = plamo3_translate(ctx, text, src, tgt, form, max_tok, stream_stdout, nullptr, nullptr, 0, &st);
    fputc('\n', stdout);
    if (rc < 0) { fprintf(stderr, "Translate error: %d\n", rc); plamo3_close(ctx); return 1; }

    fprintf(stderr,
        "[plamo3-nano] load=%.1fms | prompt=%d tok (%.1fms) | gen=%d tok (%.1fms, %.2f tok/s) | model=%.1f MiB | kv=%.2f MiB\n",
        t_load1 - t_load0, st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec,
        st.model_bytes / (1024.0 * 1024.0), st.kv_cache_bytes / (1024.0 * 1024.0));
    plamo3_close(ctx);
    return 0;
}
#endif
