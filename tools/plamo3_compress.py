#!/usr/bin/env python3
"""
PLaMo 3 Translate 0.8B Ultra-Lightweight Compressor & Packer (.p3q)
- Zero PyTorch / safetensors dependency (pure Python + NumPy streaming)
- Offline RMSNorm offset folding (+1.0, +1/5, +1/5^1.5)
- MSE-optimal clipping & Lloyd-Max group quantization (Q4_0 / Q3_0 / Q2_A64)
- Optional JA/EN-preserving Unigram vocabulary pruning (cuts untied embed+lm_head up to 70%)
- Embeds compact binary tokenizer directly into the .p3q file
"""

import argparse
import json
import math
import os
import struct
import time
import numpy as np

QTYPE_MAP = {"q4": 0, "q3": 1, "q2": 2, "q4r4": 3}

PRESETS = {
    # High-quality baseline: all 53 langs, Q4_0 everywhere (~478 MiB)
    "q4_full": dict(embed="q4", attn="q4", mlp="q4", head="q4", vocab_limit=0),
    # Optimal Nothing Phone (2) sweet spot: 64K JA/EN vocab + full Q4_0 SIMD (~404 MiB)
    "q4_jaen64": dict(embed="q4", attn="q4", mlp="q4", head="q4", vocab_limit=64000),
    # Practical sweet spot: all 53 langs, Q4 attn/embed/head + Q3 MLP (~424 MiB)
    "balanced": dict(embed="q4", attn="q4", mlp="q3", head="q4", vocab_limit=0),
    # JA/EN Pruned + High-Quality Q4/Q3: 48K vocab, Q4 attn/embed/head + Q3 MLP (~326 MiB)
    "jaen_balanced": dict(embed="q4", attn="q4", mlp="q3", head="q4", vocab_limit=48000),
    # JA/EN Ultra: 36K vocab, Q4 attn + Q3 head/embed + Q2_A64 MLP (~241 MiB)
    "jaen_ultra": dict(embed="q3", attn="q4", mlp="q2", head="q3", vocab_limit=36000),
    # Absolute Limit: 32K vocab, Q3 attn/head + Q2_A64 embed/MLP (~208 MiB)
    "jaen_limit": dict(embed="q2", attn="q3", mlp="q2", head="q3", vocab_limit=32000),
}


def read_safetensors_header(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + hlen


def load_tensor_f32(f, data_base, info):
    dtype = info["dtype"]
    shape = info["shape"]
    start, end = info["data_offsets"]
    f.seek(data_base + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).reshape(shape)
        return arr
    elif dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    elif dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def is_ja_en_core(tok, row):
    """True if token is special, byte fallback, single char, or JA/EN/ASCII/punctuation."""
    if len(row) > 2 and row[2] in ("CONTROL", "BYTE", "UNKNOWN", "USER_DEFINED", "UNUSED"):
        return True
    if tok.startswith("<|plamo:") or (tok.startswith("<0x") and tok.endswith(">")):
        return True
    for ch in tok:
        cp = ord(ch)
        if cp <= 0x007F:
            continue
        if 0x00A0 <= cp <= 0x00FF:
            continue
        if 0x2000 <= cp <= 0x2BFF:
            continue
        if 0x3000 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0x3200 <= cp <= 0x33FF:
            continue
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
            continue
        if 0xFF00 <= cp <= 0xFFEF:
            continue
        return False
    return True


def select_vocab(vocab, vocab_limit):
    """
    Prunes rare / non-JA-EN Unigram tokens while preserving:
    1. All CONTROL / UNKNOWN / BYTE / <|plamo:*|> tokens
    2. All 1-character JA/EN/ASCII/Kanji tokens (guarantees clean tokenization without byte fallback)
    3. Highest-score JA/EN subwords up to vocab_limit
    """
    if vocab_limit <= 0 or vocab_limit >= len(vocab):
        return list(range(len(vocab)))

    mandatory = []
    candidates = []
    for idx, row in enumerate(vocab):
        tok = row[0]
        score = float(row[1])
        ttype = row[2] if len(row) > 2 else "NORMAL"
        if ttype in ("CONTROL", "BYTE", "UNKNOWN", "USER_DEFINED") or tok.startswith("<|plamo:") or (
            tok.startswith("<0x") and tok.endswith(">")
        ):
            mandatory.append(idx)
        elif is_ja_en_core(tok, row):
            if len(tok) == 1:
                mandatory.append(idx)
            else:
                candidates.append((score, idx))

    # Keep highest Unigram log-probability JA/EN subwords
    candidates.sort(key=lambda x: x[0], reverse=True)
    slots = max(0, vocab_limit - len(mandatory))
    chosen = mandatory + [idx for _, idx in candidates[:slots]]
    chosen.sort()
    return chosen


def pack_tokenizer(vocab, kept_indices):
    """Serialize compact binary tokenizer blob."""
    old_to_new = {old: new for new, old in enumerate(kept_indices)}
    byte_ids = [-1] * 256
    entries = []
    for new_id, old_id in enumerate(kept_indices):
        row = vocab[old_id]
        tok = row[0]
        score = float(row[1])
        ttype = row[2] if len(row) > 2 else "NORMAL"
        flags = 0
        if ttype in ("CONTROL", "UNKNOWN") or tok.startswith("<|plamo:"):
            flags = 1
        elif ttype == "BYTE" or (len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")):
            flags = 2
            bval = int(tok[3:5], 16)
            byte_ids[bval] = new_id
        tb = tok.encode("utf-8")
        entries.append((score, flags, tb))

    assert all(b >= 0 for b in byte_ids), "Missing byte fallback token!"

    out = bytearray()
    out += struct.pack("<I", len(entries))
    out += struct.pack("<256i", *byte_ids)
    for score, flags, tb in entries:
        out += struct.pack("<fHBB", score, len(tb), flags, 0)
        out += tb
    return bytes(out), old_to_new


def quantize_q4_0(w_f32, mse_opt=True):
    """
    Symmetric 4-bit quantization (group size 32) with MSE-optimal clipping.
    Block layout (18 bytes): [fp16 scale][16 bytes nibbles: lo=q[0..15]+8, hi=q[16..31]+8]
    """
    rows, cols = w_f32.shape
    assert cols % 32 == 0
    nb = cols // 32
    w = w_f32.reshape(rows * nb, 32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    amax = np.maximum(amax, 1e-12)

    if mse_opt:
        # 5-point clipping search (AutoRound/AWQ-inspired offline MSE minimization)
        best_d = amax / 7.5
        best_err = np.full((w.shape[0], 1), np.inf, dtype=np.float32)
        for alpha in (1.0, 0.94, 0.88, 0.82, 0.76):
            d = (amax * alpha) / 7.5
            q = np.clip(np.round(w / d), -8, 7)
            err = np.mean((w - q * d) ** 2, axis=1, keepdims=True)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_d = np.where(mask, d, best_d)
        d = best_d
    else:
        d = amax / 7.5

    q = np.clip(np.round(w / d), -8, 7).astype(np.int16) + 8  # 0..15
    q = q.astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)  # (N, 16)
    d_f16 = d.reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_f16, packed], axis=1)  # (N, 18)
    return out.tobytes()


def quantize_q4_0_r4(w_f32, mse_opt=True):
    """
    Lossless 4-row interleaved Q4_0_R4 layout for ARM64 sdot / x86 AVX2 sequential access.
    Tile per 4 rows x 32 cols (72 bytes): [4 x fp16 scales (8B)][4 x 16B packed nibbles (64B)].
    """
    rows, cols = w_f32.shape
    nb = cols // 32
    raw = np.frombuffer(quantize_q4_0(w_f32, mse_opt=mse_opt), dtype=np.uint8).reshape(rows, nb, 18)
    r_al = (rows // 4) * 4
    parts = []
    if r_al > 0:
        g = raw[:r_al].reshape(r_al // 4, 4, nb, 18)
        scales = g[:, :, :, :2].transpose(0, 2, 1, 3).reshape(r_al // 4, nb, 8)
        qs = g[:, :, :, 2:].transpose(0, 2, 1, 3).reshape(r_al // 4, nb, 64)
        tiles = np.concatenate([scales, qs], axis=2)
        parts.append(tiles.tobytes())
    if r_al < rows:
        parts.append(raw[r_al:].tobytes())
    return b"".join(parts)


def quantize_q3_0(w_f32, mse_opt=True):
    """
    Symmetric 3-bit quantization (group size 32) with MSE-optimal clipping.
    Block layout (14 bytes): [fp16 scale][12 bytes: 4 groups of 8x3-bit values packed in 3 bytes]
    """
    rows, cols = w_f32.shape
    assert cols % 32 == 0
    nb = cols // 32
    w = w_f32.reshape(rows * nb, 32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    amax = np.maximum(amax, 1e-12)

    if mse_opt:
        best_d = amax / 3.5
        best_err = np.full((w.shape[0], 1), np.inf, dtype=np.float32)
        for alpha in (1.0, 0.92, 0.85, 0.78, 0.70):
            d = (amax * alpha) / 3.5
            q = np.clip(np.round(w / d), -4, 3)
            err = np.mean((w - q * d) ** 2, axis=1, keepdims=True)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_d = np.where(mask, d, best_d)
        d = best_d
    else:
        d = amax / 3.5

    q = (np.clip(np.round(w / d), -4, 3).astype(np.int16) + 4).astype(np.uint32)  # 0..7
    # Pack 32 values into 4 chunks of 8 values -> 4 * 3 = 12 bytes
    q8 = q.reshape(-1, 4, 8)
    bits24 = (
        q8[:, :, 0]
        | (q8[:, :, 1] << 3)
        | (q8[:, :, 2] << 6)
        | (q8[:, :, 3] << 9)
        | (q8[:, :, 4] << 12)
        | (q8[:, :, 5] << 15)
        | (q8[:, :, 6] << 18)
        | (q8[:, :, 7] << 21)
    )
    b0 = (bits24 & 0xFF).astype(np.uint8)
    b1 = ((bits24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((bits24 >> 16) & 0xFF).astype(np.uint8)
    packed = np.stack([b0, b1, b2], axis=2).reshape(-1, 12)
    d_f16 = d.reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_f16, packed], axis=1)  # (N, 14)
    return out.tobytes()


def quantize_q2_a64(w_f32):
    """
    Asymmetric 2-bit quantization (group size 64) with iterative Lloyd-Max / linear-regression
    MSE refinement for (min_val, scale).
    Block layout (20 bytes): [fp16 scale][fp16 min][16 bytes: 4x2-bit per byte]
    """
    rows, cols = w_f32.shape
    assert cols % 64 == 0
    nb = cols // 64
    w = w_f32.reshape(rows * nb, 64)

    # Start from clipped range (robust to 2-bit outliers)
    w_min = np.percentile(w, 2.0, axis=1, keepdims=True).astype(np.float32)
    w_max = np.percentile(w, 98.0, axis=1, keepdims=True).astype(np.float32)
    d = np.maximum((w_max - w_min) / 3.0, 1e-8)
    m = w_min

    # 3 iterations of alternating projection (exact least-squares update for m, d given q)
    for _ in range(3):
        q = np.clip(np.round((w - m) / d), 0.0, 3.0)
        q_mean = np.mean(q, axis=1, keepdims=True)
        w_mean = np.mean(w, axis=1, keepdims=True)
        dq = q - q_mean
        denom = np.sum(dq * dq, axis=1, keepdims=True)
        numer = np.sum(dq * (w - w_mean), axis=1, keepdims=True)
        d_new = np.where(denom > 1e-6, numer / np.maximum(denom, 1e-6), d)
        d = np.maximum(d_new, 1e-8)
        m = w_mean - d * q_mean

    q = np.clip(np.round((w - m) / d), 0, 3).astype(np.uint8)
    q4 = q.reshape(-1, 16, 4)
    packed = (
        q4[:, :, 0]
        | (q4[:, :, 1] << 2)
        | (q4[:, :, 2] << 4)
        | (q4[:, :, 3] << 6)
    )
    d_f16 = d.reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    m_f16 = m.reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_f16, m_f16, packed], axis=1)  # (N, 20)
    return out.tobytes()


def quantize_matrix(w_f32, qname):
    # Chunk by rows to keep peak RAM tiny (<300MB)
    chunk = 4096
    parts = []
    for i in range(0, w_f32.shape[0], chunk):
        sub = w_f32[i : i + chunk]
        if qname == "q4":
            parts.append(quantize_q4_0(sub))
        elif qname == "q4r4":
            parts.append(quantize_q4_0_r4(sub))
        elif qname == "q3":
            parts.append(quantize_q3_0(sub))
        elif qname == "q2":
            parts.append(quantize_q2_a64(sub))
        else:
            raise ValueError(qname)
    return b"".join(parts)


def write_aligned(out_f, data, align=64):
    pos = out_f.tell()
    pad = (align - (pos % align)) % align
    if pad:
        out_f.write(b"\x00" * pad)
    out_f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="jaen_balanced")
    ap.add_argument("--no-repack", action="store_true", help="Disable Q4_0_R4 4-row repacking (use legacy Q4_0)")
    args = ap.parse_args()

    t0 = time.time()
    cfg_spec = dict(PRESETS[args.preset])
    if not args.no_repack:
        for k in ("attn", "mlp", "head"):
            if cfg_spec[k] == "q4":
                cfg_spec[k] = "q4r4"
    print(f"[compress] Preset={args.preset} -> {cfg_spec}")

    with open(os.path.join(args.model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(args.model_dir, "tokenizer.jsonl"), encoding="utf-8") as f:
        vocab = [json.loads(line) for line in f]

    kept_indices = select_vocab(vocab, cfg_spec["vocab_limit"])
    tok_blob, old_to_new = pack_tokenizer(vocab, kept_indices)
    vocab_size = len(kept_indices)
    kept_np = np.array(kept_indices, dtype=np.int64)
    print(f"[compress] Vocab: {len(vocab)} -> {vocab_size} ({vocab_size/len(vocab)*100:.1f}%), tok_blob={len(tok_blob)/1024:.1f} KiB")

    bos_id = old_to_new[cfg.get("bos_token_id", 1)]
    eos_id = old_to_new[2]  # <|plamo:eos|>
    pad_id = old_to_new[cfg.get("pad_token_id", 3)]
    tag_id = old_to_new[16]  # <|plamo:tag|>

    st_path = os.path.join(args.model_dir, "model.safetensors")
    header, data_base = read_safetensors_header(st_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(st_path, "rb") as sf, open(args.out, "wb") as out_f:
        # Reserve 128-byte header
        out_f.write(b"\x00" * 192)
        tok_offset = out_f.tell()
        out_f.write(tok_blob)
        # Align weights start to 64 bytes
        pad = (64 - (out_f.tell() % 64)) % 64
        if pad:
            out_f.write(b"\x00" * pad)
        weights_offset = out_f.tell()

        # 1. embed_tokens
        print("  packing embed_tokens...", flush=True)
        emb = load_tensor_f32(sf, data_base, header["model.embed_tokens.weight"])[kept_np]
        write_aligned(out_f, quantize_matrix(emb, cfg_spec["embed"]))
        del emb

        # 2. 16 decoder layers
        n_layers = cfg["num_hidden_layers"]
        for l in range(n_layers):
            p = f"model.layers.layers.{l}"
            print(f"  packing layer {l:02d}/{n_layers-1}...", flush=True)
            # Fold PLaMo 3 exact RMSNorm offsets offline!
            pre_m = load_tensor_f32(sf, data_base, header[f"{p}.pre_mixer_norm.weight"]) + 1.0
            qn = load_tensor_f32(sf, data_base, header[f"{p}.mixer.q_norm.weight"]) + 1.0
            kn = load_tensor_f32(sf, data_base, header[f"{p}.mixer.k_norm.weight"]) + 1.0
            qkv = load_tensor_f32(sf, data_base, header[f"{p}.mixer.qkv_proj.weight"])
            oproj = load_tensor_f32(sf, data_base, header[f"{p}.mixer.o_proj.weight"])
            post_m = load_tensor_f32(sf, data_base, header[f"{p}.post_mixer_norm.weight"]) + (1.0 / 5.0)
            pre_mlp = load_tensor_f32(sf, data_base, header[f"{p}.pre_mlp_norm.weight"]) + 1.0
            gate_up = load_tensor_f32(sf, data_base, header[f"{p}.mlp.gate_up_proj.weight"])
            down = load_tensor_f32(sf, data_base, header[f"{p}.mlp.down_proj.weight"])
            post_mlp = load_tensor_f32(sf, data_base, header[f"{p}.post_mlp_norm.weight"]) + (1.0 / (5.0 ** 1.5))

            write_aligned(out_f, pre_m.astype(np.float32).tobytes())
            write_aligned(out_f, qn.astype(np.float32).tobytes())
            write_aligned(out_f, kn.astype(np.float32).tobytes())
            write_aligned(out_f, quantize_matrix(qkv, cfg_spec["attn"]))
            write_aligned(out_f, quantize_matrix(oproj, cfg_spec["attn"]))
            write_aligned(out_f, post_m.astype(np.float32).tobytes())
            write_aligned(out_f, pre_mlp.astype(np.float32).tobytes())
            write_aligned(out_f, quantize_matrix(gate_up, cfg_spec["mlp"]))
            write_aligned(out_f, quantize_matrix(down, cfg_spec["mlp"]))
            write_aligned(out_f, post_mlp.astype(np.float32).tobytes())

        # 3. final_norm + lm_head
        print("  packing final_norm + lm_head...", flush=True)
        fnorm = load_tensor_f32(sf, data_base, header["model.norm.weight"]) + 1.0
        write_aligned(out_f, fnorm.astype(np.float32).tobytes())
        lmh = load_tensor_f32(sf, data_base, header["lm_head.weight"])[kept_np]
        write_aligned(out_f, quantize_matrix(lmh, cfg_spec["head"]))
        del lmh

        total_bytes = out_f.tell()

        # Write 128-byte header
        out_f.seek(0)
        hdr = struct.pack(
            "<8s10I7f8I3Q",
            b"PLAMO3N\x00",
            1,
            vocab_size,
            cfg["hidden_size"],
            cfg["intermediate_size"],
            cfg["num_hidden_layers"],
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
            cfg["window_size"],
            cfg["sliding_window_pattern"],
            float(cfg["rms_norm_eps"]),
            float(cfg["rope_local_theta"]),
            float(cfg["rope_theta"]),
            float(cfg["rope_scaling_factor"]),
            float(cfg["initial_context_length"]),
            32.0,
            1.0,
            bos_id,
            eos_id,
            tag_id,
            pad_id,
            QTYPE_MAP[cfg_spec["embed"]],
            QTYPE_MAP[cfg_spec["attn"]],
            QTYPE_MAP[cfg_spec["mlp"]],
            QTYPE_MAP[cfg_spec["head"]],
            tok_offset,
            len(tok_blob),
            weights_offset,
        )
        assert len(hdr) <= 192
        out_f.write(hdr + b"\x00" * (192 - len(hdr)))

    dt = time.time() - t0
    print(f"[compress] DONE: {args.out} = {total_bytes / (1024*1024):.2f} MiB ({dt:.1f}s)")


if __name__ == "__main__":
    main()
