#ifndef PLAMO3_NANO_H
#define PLAMO3_NANO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Plamo3Ctx Plamo3Ctx;

typedef struct Plamo3Stats {
    int prompt_tokens;
    int gen_tokens;
    double prefill_ms;
    double decode_ms;
    double tok_per_sec;
    size_t model_bytes;
    size_t kv_cache_bytes;
} Plamo3Stats;

/* Token streaming callback. Return non-zero to abort generation early. */
typedef int (*Plamo3TokenCb)(const char* utf8_piece, void* user_data);

/* Conversion progress callback: pct in [0, 100], msg is short status string. */
typedef void (*Plamo3ProgressCb)(int pct, const char* msg, void* user_data);

/* Target device optimization profiles (compile-time or runtime --target-device) */
#define PLAMO3_TARGET_AUTO             0
#define PLAMO3_TARGET_ANDROID_NOTHING2 1
#define PLAMO3_TARGET_ANDROID_GENERIC  2
#define PLAMO3_TARGET_IPHONE           3
#define PLAMO3_TARGET_DESKTOP          4

/* Returns a human-readable summary of the active target device & hardware acceleration profile. */
const char* plamo3_get_device_profile(void);

/* Returns the recommended P-core worker thread count for the active target device. */
int plamo3_recommended_threads(void);

/* Override runtime target device profile (PLAMO3_TARGET_*). Pass before plamo3_open(). */
void plamo3_set_target_device(int target_device);

Plamo3Ctx* plamo3_open(const char* model_path, int max_ctx, int n_threads);
void       plamo3_close(Plamo3Ctx* ctx);

/* Translate text from src_lang (or NULL/"" for auto) to tgt_lang (e.g. "ja", "en").
 * form: NULL/"" (default), "polite", or "plain" (only valid when tgt_lang=="ja").
 * Writes full translation into out_buf (NUL-terminated) if out_buf != NULL.
 * Returns number of generated tokens, or < 0 on error.
 */
int plamo3_translate(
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
);

/* Lossless Continuous-Batching parallel translation of up to 4 texts simultaneously.
 * Shares a single weight sweep per decode step across all active texts (2-3x total throughput
 * for multi-paragraph PDF translation with mathematically identical outputs).
 * Returns total generated tokens across all texts, or < 0 on error.
 */
int plamo3_translate_batch(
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
);

/* Retrieve Prompt Lookup Speculative Decoding & cache stats from the last translation. */
void plamo3_get_spec_stats(
    Plamo3Ctx* ctx,
    int* out_drafted,
    int* out_accepted,
    int* out_verify_calls
);

/* Losslessly repack an existing QT_Q4_0 .p3q file into 4-row interleaved QT_Q4_0_R4 layout
 * for sequential ARM64 sdot/i8mm & x86 AVX2 memory access (0 bytes overhead, bit-exact weights).
 * Returns 0 on success, < 0 on error.
 */
int plamo3_repack_p3q(const char* in_p3q_path, const char* out_p3q_path);

/* Convert HuggingFace safetensors + tokenizer.jsonl + config.json directly to .p3q (Q4_0_R4 MSE-opt).
 * Streaming row-by-row (< 4 MiB RAM), suitable for on-device conversion on Android.
 * Returns 0 on success, < 0 on error.
 */
int plamo3_convert_safetensors(
    const char* safetensors_path,
    const char* tokenizer_jsonl_path,
    const char* config_json_path,
    const char* out_p3q_path,
    Plamo3ProgressCb cb,
    void* user_data
);

#ifdef __cplusplus
}
#endif

#endif /* PLAMO3_NANO_H */
