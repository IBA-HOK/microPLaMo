/*
 * plamo3_convert.cpp - On-Device Streaming Safetensors -> .p3q (Q4_0 MSE-opt) Converter
 * Zero dependencies (pure C++17 + libc/libm). Peak RAM < 4 MiB.
 */

#include "plamo3_nano.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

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

struct TensorMeta {
    int dtype = 0; // 0=BF16, 1=F16, 2=F32
    std::vector<uint64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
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
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

static int hex4(const char* p, uint32_t& out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned char c = (unsigned char)p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (c - '0');
        else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
        else return -1;
    }
    out = v;
    return 0;
}

static bool parse_json_string(const char*& p, const char* end, std::string& out) {
    while (p < end && isspace((unsigned char)*p)) p++;
    if (p >= end || *p != '"') return false;
    p++;
    out.clear();
    while (p < end) {
        char c = *p++;
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= end) return false;
            char e = *p++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > end) return false;
                    uint32_t cp = 0;
                    if (hex4(p, cp) != 0) return false;
                    p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo = 0;
                        if (hex4(p + 2, lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            p += 6;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static bool build_tokenizer_blob(const char* path, std::vector<uint8_t>& blob, uint32_t& out_vocab_size) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;

    int32_t byte_ids[256];
    for (int i = 0; i < 256; ++i) byte_ids[i] = -1;

    struct Entry { float score; uint8_t flags; std::string tok; };
    std::vector<Entry> entries;
    entries.reserve(110000);

    std::vector<char> linebuf(65536);
    std::string tok, ttype;
    while (fgets(linebuf.data(), (int)linebuf.size(), f)) {
        const char* p = linebuf.data();
        const char* end = p + strlen(p);
        while (p < end && isspace((unsigned char)*p)) p++;
        if (p >= end || *p != '[') continue;
        p++;
        if (!parse_json_string(p, end, tok)) continue;
        while (p < end && *p != ',') p++;
        if (p < end) p++;
        while (p < end && isspace((unsigned char)*p)) p++;
        char* num_end = nullptr;
        float score = strtof(p, &num_end);
        p = num_end ? num_end : p;
        ttype.clear();
        while (p < end && *p != ',' && *p != ']') p++;
        if (p < end && *p == ',') {
            p++;
            parse_json_string(p, end, ttype);
        }

        uint8_t flags = 0;
        if (ttype == "CONTROL" || ttype == "UNKNOWN" || tok.rfind("<|plamo:", 0) == 0) {
            flags = 1;
        } else if (ttype == "BYTE" || (tok.size() == 6 && tok.rfind("<0x", 0) == 0 && tok.back() == '>')) {
            flags = 2;
            unsigned int bval = 0;
            if (sscanf(tok.c_str() + 3, "%2x", &bval) == 1 && bval < 256) {
                byte_ids[bval] = (int32_t)entries.size();
            }
        }
        entries.push_back({score, flags, tok});
    }
    fclose(f);

    if (entries.empty()) return false;
    for (int i = 0; i < 256; ++i) {
        if (byte_ids[i] < 0) return false;
    }

    out_vocab_size = (uint32_t)entries.size();
    blob.clear();
    blob.reserve(4 + 256 * 4 + entries.size() * 14);
    auto push_bytes = [&](const void* data, size_t n) {
        const uint8_t* b = (const uint8_t*)data;
        blob.insert(blob.end(), b, b + n);
    };
    push_bytes(&out_vocab_size, 4);
    push_bytes(byte_ids, 256 * 4);
    for (const auto& e : entries) {
        uint16_t len = (uint16_t)e.tok.size();
        uint8_t pad = 0;
        push_bytes(&e.score, 4);
        push_bytes(&len, 2);
        push_bytes(&e.flags, 1);
        push_bytes(&pad, 1);
        push_bytes(e.tok.data(), len);
    }
    return true;
}

static bool parse_safetensors_header(FILE* f, std::unordered_map<std::string, TensorMeta>& map, uint64_t& data_base) {
    uint64_t hlen = 0;
    if (fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > 16u * 1024u * 1024u) return false;
    std::string hdr(hlen, '\0');
    if (fread(&hdr[0], 1, hlen, f) != hlen) return false;
    data_base = 8 + hlen;

    const char* p = hdr.data();
    const char* end = p + hdr.size();
    while (p < end && *p != '{') p++;
    if (p >= end) return false;
    p++;

    std::string key, val;
    while (p < end) {
        while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (p >= end || *p == '}') break;
        if (!parse_json_string(p, end, key)) return false;
        while (p < end && *p != ':') p++;
        if (p < end) p++;
        while (p < end && isspace((unsigned char)*p)) p++;
        if (p >= end || *p != '{') return false;
        p++;

        // Parse object fields until '}'
        TensorMeta tm;
        int depth = 1;
        while (p < end && depth > 0) {
            while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
            if (p >= end) break;
            if (*p == '}') { p++; depth--; break; }
            if (*p == '"') {
                std::string fk;
                if (!parse_json_string(p, end, fk)) return false;
                while (p < end && *p != ':') p++;
                if (p < end) p++;
                while (p < end && isspace((unsigned char)*p)) p++;
                if (fk == "dtype") {
                    parse_json_string(p, end, val);
                    if (val == "BF16") tm.dtype = 0;
                    else if (val == "F16") tm.dtype = 1;
                    else if (val == "F32") tm.dtype = 2;
                } else if (fk == "shape") {
                    if (p < end && *p == '[') {
                        p++;
                        while (p < end && *p != ']') {
                            while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
                            if (p < end && *p == ']') break;
                            char* ne = nullptr;
                            uint64_t dim = strtoull(p, &ne, 10);
                            p = ne;
                            tm.shape.push_back(dim);
                        }
                        if (p < end && *p == ']') p++;
                    }
                } else if (fk == "data_offsets") {
                    if (p < end && *p == '[') {
                        p++;
                        char* ne = nullptr;
                        tm.start = strtoull(p, &ne, 10);
                        p = ne;
                        while (p < end && *p != ',') p++;
                        if (p < end) p++;
                        tm.end = strtoull(p, &ne, 10);
                        p = ne;
                        while (p < end && *p != ']') p++;
                        if (p < end && *p == ']') p++;
                    }
                } else {
                    // Skip unknown nested value (e.g. __metadata__)
                    int d2 = 0;
                    bool in_str = false;
                    while (p < end) {
                        char ch = *p;
                        if (ch == '"' && (p == hdr.data() || p[-1] != '\\')) in_str = !in_str;
                        else if (!in_str) {
                            if (ch == '{' || ch == '[') d2++;
                            else if (ch == '}' || ch == ']') {
                                if (d2 == 0) break;
                                d2--;
                            } else if (ch == ',' && d2 == 0) break;
                        }
                        p++;
                    }
                }
            } else {
                p++;
            }
        }
        if (key != "__metadata__" && !tm.shape.empty()) {
            map[key] = std::move(tm);
        }
    }
    return !map.empty();
}

static void write_aligned(FILE* out_f, const void* data, size_t nbytes) {
    long pos = ftell(out_f);
    size_t pad = (64 - ((size_t)pos % 64)) % 64;
    if (pad) {
        uint8_t zeros[64] = {0};
        fwrite(zeros, 1, pad, out_f);
    }
    fwrite(data, 1, nbytes, out_f);
}

static void read_row_f32(const uint8_t* raw_row, int dtype, float* dst, int cols) {
    if (dtype == 0) {
        const uint16_t* u = (const uint16_t*)raw_row;
        for (int i = 0; i < cols; ++i) dst[i] = bf16_to_f32(u[i]);
    } else if (dtype == 1) {
        const uint16_t* u = (const uint16_t*)raw_row;
        for (int i = 0; i < cols; ++i) dst[i] = fp16_to_f32(u[i]);
    } else {
        memcpy(dst, raw_row, (size_t)cols * 4);
    }
}

static void quantize_row_q4_0_mse(const float* w, int cols, uint8_t* out_row) {
    static const float alphas[5] = {1.0f, 0.94f, 0.88f, 0.82f, 0.76f};
    int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* wb = w + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(wb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-12f) amax = 1e-12f;

        float best_d = amax / 7.5f;
        float best_err = 1e30f;
        for (int ai = 0; ai < 5; ++ai) {
            float d = (amax * alphas[ai]) / 7.5f;
            float id = 1.0f / d;
            float err = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float q = roundf(wb[i] * id);
                if (q < -8.0f) q = -8.0f;
                if (q > 7.0f)  q = 7.0f;
                float diff = wb[i] - q * d;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_d = d;
            }
        }

        uint8_t* blk = out_row + b * 18;
        uint16_t dh = f32_to_fp16(best_d);
        memcpy(blk, &dh, 2);
        float id = 1.0f / best_d;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)lrintf(wb[j] * id);
            int q1 = (int)lrintf(wb[j + 16] * id);
            if (q0 < -8) q0 = -8; if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; if (q1 > 7) q1 = 7;
            blk[2 + j] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

static bool write_norm_tensor(FILE* sf, uint64_t data_base, const TensorMeta& tm, float offset, FILE* out_f) {
    int n = (int)tm.shape[0];
    size_t elem_sz = (tm.dtype == 2) ? 4 : 2;
    std::vector<uint8_t> raw((size_t)n * elem_sz);
    std::vector<float> f32(n);
    fseeko(sf, (off_t)(data_base + tm.start), SEEK_SET);
    if (fread(raw.data(), 1, raw.size(), sf) != raw.size()) return false;
    read_row_f32(raw.data(), tm.dtype, f32.data(), n);
    for (int i = 0; i < n; ++i) f32[i] += offset;
    write_aligned(out_f, f32.data(), (size_t)n * sizeof(float));
    return true;
}

static bool write_q4_tensor(FILE* sf, uint64_t data_base, const TensorMeta& tm, FILE* out_f, bool repack_r4 = false) {
    int rows = (int)tm.shape[0];
    int cols = (int)tm.shape[1];
    int nb = cols / 32;
    size_t elem_sz = (tm.dtype == 2) ? 4 : 2;
    size_t in_rb = (size_t)cols * elem_sz;
    size_t out_rb = (size_t)nb * 18;

    // Align output once, then stream in 128-row chunks (< 2 MiB RAM)
    long pos = ftell(out_f);
    size_t pad = (64 - ((size_t)pos % 64)) % 64;
    if (pad) {
        uint8_t zeros[64] = {0};
        fwrite(zeros, 1, pad, out_f);
    }

    const int CHUNK = 128; // multiple of 4
    std::vector<uint8_t> raw_chunk(CHUNK * in_rb);
    std::vector<uint8_t> q_chunk(CHUNK * out_rb);
    std::vector<uint8_t> r4_tile(repack_r4 ? (4 * out_rb) : 1);
    std::vector<float> row_f32(cols);

    fseeko(sf, (off_t)(data_base + tm.start), SEEK_SET);
    for (int r0 = 0; r0 < rows; r0 += CHUNK) {
        int n = std::min(CHUNK, rows - r0);
        if (fread(raw_chunk.data(), in_rb, (size_t)n, sf) != (size_t)n) return false;
        for (int i = 0; i < n; ++i) {
            read_row_f32(raw_chunk.data() + (size_t)i * in_rb, tm.dtype, row_f32.data(), cols);
            quantize_row_q4_0_mse(row_f32.data(), cols, q_chunk.data() + (size_t)i * out_rb);
        }
        if (!repack_r4) {
            fwrite(q_chunk.data(), out_rb, (size_t)n, out_f);
        } else {
            int i = 0;
            for (; i + 3 < n; i += 4) {
                const uint8_t* src4 = q_chunk.data() + (size_t)i * out_rb;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* dst = r4_tile.data() + (size_t)b * 72;
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t* sb = src4 + (size_t)k * out_rb + (size_t)b * 18;
                        memcpy(dst + k * 2, sb, 2);
                        memcpy(dst + 8 + k * 16, sb + 2, 16);
                    }
                }
                fwrite(r4_tile.data(), 1, 4 * out_rb, out_f);
            }
            if (i < n) {
                fwrite(q_chunk.data() + (size_t)i * out_rb, out_rb, (size_t)(n - i), out_f);
            }
        }
    }
    return true;
}

} // namespace

extern "C" int plamo3_convert_safetensors(
    const char* safetensors_path,
    const char* tokenizer_jsonl_path,
    const char* config_json_path,
    const char* out_p3q_path,
    Plamo3ProgressCb cb,
    void* user_data
) {
    (void)config_json_path; // Architecture params fixed for PLaMo 3 0.8B
    if (!safetensors_path || !tokenizer_jsonl_path || !out_p3q_path) return -1;

    if (cb) cb(2, "トークナイザを構築中...", user_data);
    std::vector<uint8_t> tok_blob;
    uint32_t vocab_size = 0;
    if (!build_tokenizer_blob(tokenizer_jsonl_path, tok_blob, vocab_size)) return -2;

    FILE* sf = fopen(safetensors_path, "rb");
    if (!sf) return -3;

    std::unordered_map<std::string, TensorMeta> tmap;
    uint64_t data_base = 0;
    if (!parse_safetensors_header(sf, tmap, data_base)) {
        fclose(sf);
        return -4;
    }

    std::string tmp_path = std::string(out_p3q_path) + ".tmp";
    FILE* out_f = fopen(tmp_path.c_str(), "wb");
    if (!out_f) { fclose(sf); return -5; }

    uint8_t hdr_pad[192] = {0};
    fwrite(hdr_pad, 1, sizeof(hdr_pad), out_f);
    uint64_t tok_offset = (uint64_t)ftell(out_f);
    fwrite(tok_blob.data(), 1, tok_blob.size(), out_f);

    long pos_after_tok = ftell(out_f);
    size_t pad = (64 - ((size_t)pos_after_tok % 64)) % 64;
    if (pad) fwrite(hdr_pad, 1, pad, out_f);
    uint64_t weights_offset = (uint64_t)ftell(out_f);

    auto need = [&](const std::string& name) -> const TensorMeta* {
        auto it = tmap.find(name);
        return it == tmap.end() ? nullptr : &it->second;
    };

    if (cb) cb(6, "Embedding 層を量子化中...", user_data);
    const TensorMeta* emb = need("model.embed_tokens.weight");
    if (!emb || !write_q4_tensor(sf, data_base, *emb, out_f)) { fclose(sf); fclose(out_f); remove(tmp_path.c_str()); return -6; }

    const int n_layers = 16;
    for (int l = 0; l < n_layers; ++l) {
        char msg[64];
        snprintf(msg, sizeof(msg), "Q4_0 MSE最適化量子化中 (%d / %d 層)...", l + 1, n_layers);
        if (cb) cb(12 + (l * 76) / n_layers, msg, user_data);

        std::string p = "model.layers.layers." + std::to_string(l);
        const TensorMeta* pre_m   = need(p + ".pre_mixer_norm.weight");
        const TensorMeta* qn      = need(p + ".mixer.q_norm.weight");
        const TensorMeta* kn      = need(p + ".mixer.k_norm.weight");
        const TensorMeta* qkv     = need(p + ".mixer.qkv_proj.weight");
        const TensorMeta* oproj   = need(p + ".mixer.o_proj.weight");
        const TensorMeta* post_m  = need(p + ".post_mixer_norm.weight");
        const TensorMeta* pre_mlp = need(p + ".pre_mlp_norm.weight");
        const TensorMeta* gu      = need(p + ".mlp.gate_up_proj.weight");
        const TensorMeta* down    = need(p + ".mlp.down_proj.weight");
        const TensorMeta* pmlp    = need(p + ".post_mlp_norm.weight");

        if (!pre_m || !qn || !kn || !qkv || !oproj || !post_m || !pre_mlp || !gu || !down || !pmlp) {
            fclose(sf); fclose(out_f); remove(tmp_path.c_str()); return -7;
        }
        if (!write_norm_tensor(sf, data_base, *pre_m, 1.0f, out_f) ||
            !write_norm_tensor(sf, data_base, *qn, 1.0f, out_f) ||
            !write_norm_tensor(sf, data_base, *kn, 1.0f, out_f) ||
            !write_q4_tensor(sf, data_base, *qkv, out_f, true) ||
            !write_q4_tensor(sf, data_base, *oproj, out_f, true) ||
            !write_norm_tensor(sf, data_base, *post_m, 0.2f, out_f) ||
            !write_norm_tensor(sf, data_base, *pre_mlp, 1.0f, out_f) ||
            !write_q4_tensor(sf, data_base, *gu, out_f, true) ||
            !write_q4_tensor(sf, data_base, *down, out_f, true) ||
            !write_norm_tensor(sf, data_base, *pmlp, 1.0f / powf(5.0f, 1.5f), out_f)) {
            fclose(sf); fclose(out_f); remove(tmp_path.c_str()); return -8;
        }
    }

    if (cb) cb(92, "出力層 (lm_head) を量子化中...", user_data);
    const TensorMeta* fnorm = need("model.norm.weight");
    const TensorMeta* lmh   = need("lm_head.weight");
    if (!fnorm || !lmh ||
        !write_norm_tensor(sf, data_base, *fnorm, 1.0f, out_f) ||
        !write_q4_tensor(sf, data_base, *lmh, out_f, true)) {
        fclose(sf); fclose(out_f); remove(tmp_path.c_str()); return -9;
    }

    P3QHeader hdr{};
    memcpy(hdr.magic, "PLAMO3N\0", 8);
    hdr.version = 1;
    hdr.vocab_size = vocab_size;
    hdr.hidden_size = 1536;
    hdr.intermediate_size = 6144;
    hdr.num_layers = 16;
    hdr.num_heads = 16;
    hdr.num_kv_heads = 1;
    hdr.head_dim = 128;
    hdr.window_size = 2048;
    hdr.swa_pattern = 8;
    hdr.rms_norm_eps = 1e-6f;
    hdr.rope_local_theta = 10000.0f;
    hdr.rope_full_theta = 1000000.0f;
    hdr.rope_yarn_factor = 256.0f;
    hdr.rope_yarn_orig_ctx = 4096.0f;
    hdr.rope_yarn_beta_fast = 32.0f;
    hdr.rope_yarn_beta_slow = 1.0f;
    hdr.bos_id = 1;
    hdr.eos_id = 2;
    hdr.tag_id = 16;
    hdr.pad_id = 3;
    hdr.qtype_embed = 0;
    hdr.qtype_attn = 3;
    hdr.qtype_mlp = 3;
    hdr.qtype_head = 3;
    hdr.tok_offset = tok_offset;
    hdr.tok_size = tok_blob.size();
    hdr.weights_offset = weights_offset;

    fseeko(out_f, 0, SEEK_SET);
    fwrite(&hdr, 1, sizeof(hdr), out_f);
    fclose(out_f);
    fclose(sf);

    if (rename(tmp_path.c_str(), out_p3q_path) != 0) {
        remove(tmp_path.c_str());
        return -10;
    }
    if (cb) cb(100, "変換完了", user_data);
    return 0;
}
