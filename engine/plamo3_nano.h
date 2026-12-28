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

/* Active Q4 kernel selected for this process. */
const char* plamo3_cpu_kernel(void);

Plamo3Ctx* plamo3_open(const char* model_path, int max_ctx, int n_threads);
void       plamo3_close(Plamo3Ctx* ctx);

/* Configure Looped Transformer execution schedule & per-step KV cache.
 * Returns effective layer count, or < 0 on error.
 */
int plamo3_set_loop(
    Plamo3Ctx* ctx,
    int loop_start,
    int loop_end,
    int loop_count,
    float loop_alpha,
    const char* custom_map,
    int trace
);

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
