#!/usr/bin/env python3
"""
PLaMo 3 Nano - Zero-Dependency Mobile-First Local Web Test App
Runs directly on Nothing Phone (2) via Termux (http://127.0.0.1:8080) or on Linux desktop.
Calls libplamo3_nano.so directly via ctypes (no Flask/FastAPI/Node needed).
Supports PDF translation using OSS PDF parsers (pypdfium2 -> PyMuPDF/fitz -> pypdf).
"""

import argparse
import base64
import ctypes
import io
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>PLaMo 3 NANO // 0.8B</title>
<style>
  :root { --bg:#0b0b0d; --card:#141418; --border:#26262e; --accent:#d71921; --fg:#f2f2f7; --muted:#8e8e98; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; padding:16px; max-width:720px; margin-inline:auto; }
  h1 { font-size:18px; letter-spacing:.12em; margin:0 0 4px; display:flex; align-items:center; gap:8px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--accent); display:inline-block; }
  .sub { font-size:12px; color:var(--muted); margin-bottom:14px; font-family:monospace; }
  .row { display:flex; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  select, button, input[type=file] { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:14px; }
  select { flex:1; min-width:120px; }
  textarea { width:100%; min-height:110px; background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:12px; padding:12px; font-size:15px; resize:vertical; outline:none; }
  textarea:focus { border-color:var(--accent); }
  .go { flex:1; background:var(--accent); border:none; color:#fff; font-weight:700; letter-spacing:.08em; padding:13px; border-radius:12px; cursor:pointer; }
  .pdfbtn { background:#2b3240; border:1px solid var(--border); color:#fff; font-weight:600; padding:13px 16px; border-radius:12px; cursor:pointer; }
  .go:disabled, .pdfbtn:disabled { opacity:.5; }
  .out { min-height:120px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; font-size:15px; line-height:1.65; white-space:pre-wrap; margin-top:10px; }
  .stats { margin-top:10px; font-size:12px; font-family:monospace; color:#88c0d0; }
</style>
</head>
<body>
  <h1><span class="dot"></span>PLaMo 3 NANO // 0.8B</h1>
  <div class="sub" id="info">Offline On-Device Engine (mmap + INT8 KV + SIMD + PDF)</div>
  <div class="row">
    <select id="dir">
      <option value="en:ja">EN → JA</option>
      <option value="ja:en">JA → EN</option>
      <option value=":ja">Auto → JA</option>
      <option value=":en">Auto → EN</option>
    </select>
    <select id="form">
      <option value="polite">丁寧語 (polite)</option>
      <option value="plain">常体 (plain)</option>
      <option value="">デフォルト</option>
    </select>
  </div>
  <textarea id="src" placeholder="翻訳したい英語または日本語を入力（または下の PDF翻訳 ボタンから PDF を選択）..."></textarea>
  <details style="margin-top:8px;">
    <summary style="font-size:12px;color:var(--muted);cursor:pointer;">カスタム辞書（原語=訳語、1行1件・自動保存）</summary>
    <textarea id="gloss" style="min-height:70px;margin-top:6px;font-size:13px;" placeholder="例:
PLaMo=PLaMo
ECU=電子制御ユニット" oninput="localStorage.setItem('plamo3_gloss',this.value)"></textarea>
  </details>
  <div class="row" style="margin-top:10px;">
    <button class="go" id="btn" onclick="run()">TRANSLATE</button>
    <button class="pdfbtn" id="pdfBtn" onclick="document.getElementById('pdfFile').click()">PDF翻訳</button>
    <input type="file" id="pdfFile" accept="application/pdf" style="display:none" onchange="runPdf(this)">
  </div>
  <div class="out" id="out"></div>
  <div class="stats" id="stats"></div>
<script>
window.addEventListener('DOMContentLoaded',()=>{const g=localStorage.getItem('plamo3_gloss');if(g)document.getElementById('gloss').value=g;});
async function run() {
  const text = document.getElementById('src').value.trim();
  if (!text) return;
  const [src, tgt] = document.getElementById('dir').value.split(':');
  const form = tgt === 'ja' ? document.getElementById('form').value : '';
  const btn = document.getElementById('btn');
  const pdfBtn = document.getElementById('pdfBtn');
  const out = document.getElementById('out');
  const stats = document.getElementById('stats');
  btn.disabled = true; pdfBtn.disabled = true; out.textContent = ''; stats.textContent = '推論中...';
  try {
    const res = await fetch('/api/translate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, src, tgt, form, glossary: document.getElementById('gloss').value})
    });
    const data = await res.json();
    out.textContent = data.translation || data.error || '';
    if (data.stats) {
      const s = data.stats;
      stats.textContent = `prompt=${s.prompt_tokens} tok (${s.prefill_ms.toFixed(0)}ms) | gen=${s.gen_tokens} tok (${s.decode_ms.toFixed(0)}ms, ${s.tok_per_sec.toFixed(1)} tok/s) | model=${(s.model_bytes/1048576).toFixed(1)} MiB | KV=${(s.kv_cache_bytes/1048576).toFixed(2)} MiB`;
    }
  } catch (e) {
    out.textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false; pdfBtn.disabled = false;
  }
}

async function runPdf(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  const [src, tgt] = document.getElementById('dir').value.split(':');
  const form = tgt === 'ja' ? document.getElementById('form').value : '';
  const btn = document.getElementById('btn');
  const pdfBtn = document.getElementById('pdfBtn');
  const out = document.getElementById('out');
  const stats = document.getElementById('stats');
  btn.disabled = true; pdfBtn.disabled = true;
  out.textContent = '';
  stats.textContent = `PDF翻訳中: ${file.name}...`;
  try {
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    const pdf_b64 = btoa(bin);
    const res = await fetch('/api/translate_pdf', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({pdf_b64, src, tgt, form, glossary: document.getElementById('gloss').value})
    });
    const data = await res.json();
    out.textContent = data.translation || data.error || '';
    if (data.stats) {
      const s = data.stats;
      stats.textContent = `PDF完了: ${s.pages}ページ / ${s.chunks}チャンク (${s.elapsed_s.toFixed(1)}s, avg ${s.tok_per_sec.toFixed(1)} tok/s) | parser=${s.parser}`;
    }
  } catch (e) {
    out.textContent = 'Error: ' + e;
  } finally {
    input.value = '';
    btn.disabled = false; pdfBtn.disabled = false;
  }
}
</script>
</body>
</html>
"""



def parse_glossary(raw: str):
    entries = []
    if not raw:
        return entries
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        for sep in ("=>", "=", "\t"):
            if sep in t:
                a, b = t.split(sep, 1)
                a, b = a.strip(), b.strip()
                if a and b:
                    entries.append((a, b))
                break
    entries.sort(key=lambda kv: len(kv[0]), reverse=True)
    return entries


def apply_glossary_mask(text: str, entries):
    if not text or not entries:
        return text, []
    cur = text
    mapping = []
    for idx, (src_term, tgt_term) in enumerate(entries):
        is_ascii = all(c.isascii() and (c.isalnum() or c in "_- ") for c in src_term)
        pat = (r"\b" + re.escape(src_term) + r"\b") if is_ascii else re.escape(src_term)
        flags = re.IGNORECASE if is_ascii else 0
        if re.search(pat, cur, flags=flags):
            ph = f"ZXQ{idx}Q"
            cur = re.sub(pat, lambda _: ph, cur, flags=flags)
            mapping.append((ph, tgt_term))
    return cur, mapping


def unmask_glossary(text: str, mapping):
    out = text
    for ph, tgt_term in mapping:
        out = re.sub(re.escape(ph), lambda _: tgt_term, out, flags=re.IGNORECASE)
    return out


def normalize_pdf_text(raw: str) -> str:
    if not raw:
        return ""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", s)
    paras, cur = [], []
    for line in s.split("\n"):
        t = line.strip()
        if not t:
            if cur:
                paras.append(" ".join(cur))
                cur = []
        else:
            cur.append(t)
    if cur:
        paras.append(" ".join(cur))
    return "\n\n".join(paras).strip()


def split_chunks(text: str, max_chars: int = 900):
    chunks = []
    cur = []
    cur_len = 0
    for para in re.split(r"\n\n+", text.strip()):
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_len = [], 0
            start = 0
            while start < len(p):
                end = min(len(p), start + max_chars)
                if end < len(p):
                    m = max(p.rfind("。", start, end), p.rfind(". ", start, end), p.rfind("? ", start, end), p.rfind("! ", start, end))
                    if m > start + max_chars // 3:
                        end = m + 1
                sub = p[start:end].strip()
                if sub:
                    chunks.append(sub)
                start = end
        elif cur_len + len(p) + 2 > max_chars:
            if cur:
                chunks.append("\n\n".join(cur))
            cur, cur_len = [p], len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def extract_pdf_pages(pdf_bytes: bytes):
    """Extract text per page using best available OSS PDF parser (pypdfium2 -> PyMuPDF -> pypdf)."""
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf_bytes)
        pages = []
        for i in range(len(doc)):
            tp = doc[i].get_textpage()
            pages.append(normalize_pdf_text(tp.get_text_range()))
            tp.close()
        doc.close()
        return pages, "pypdfium2 (PDFium)"
    except ImportError:
        pass

    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [normalize_pdf_text(page.get_text("text")) for page in doc]
        doc.close()
        return pages, "PyMuPDF (MuPDF)"
    except ImportError:
        pass

    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [normalize_pdf_text(page.extract_text() or "") for page in reader.pages]
        return pages, "pypdf"
    except ImportError:
        raise RuntimeError("PDF parser not installed. Run: pip install pypdfium2 (or pypdf)")


class Plamo3Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int),
        ("gen_tokens", ctypes.c_int),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("tok_per_sec", ctypes.c_double),
        ("model_bytes", ctypes.c_size_t),
        ("kv_cache_bytes", ctypes.c_size_t),
    ]


class Engine:
    def __init__(self, lib_path, model_path, max_ctx=2048, threads=4):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.plamo3_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self.lib.plamo3_open.restype = ctypes.c_void_p
        self.lib.plamo3_close.argtypes = [ctypes.c_void_p]
        self.lib.plamo3_translate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(Plamo3Stats),
        ]
        self.lib.plamo3_translate.restype = ctypes.c_int
        self.ctx = self.lib.plamo3_open(model_path.encode(), max_ctx, threads)
        if not self.ctx:
            raise RuntimeError(f"Failed to open model: {model_path}")
        self.lock = threading.Lock()

    def translate(self, text, src, tgt, form, max_new_tokens=0, glossary_entries=None):
        masked_text, gmap = apply_glossary_mask(text, glossary_entries or [])
        buf = ctypes.create_string_buffer(32768)
        st = Plamo3Stats()
        with self.lock:
            rc = self.lib.plamo3_translate(
                self.ctx,
                masked_text.encode("utf-8"),
                (src or "").encode("utf-8"),
                tgt.encode("utf-8"),
                (form or "").encode("utf-8"),
                max_new_tokens,
                None,
                None,
                buf,
                len(buf),
                ctypes.byref(st),
            )
        if rc < 0:
            return None, {"error": f"translate failed ({rc})"}
        return unmask_glossary(buf.value.decode("utf-8", errors="replace"), gmap), {
            "prompt_tokens": st.prompt_tokens,
            "gen_tokens": st.gen_tokens,
            "prefill_ms": st.prefill_ms,
            "decode_ms": st.decode_ms,
            "tok_per_sec": st.tok_per_sec,
            "model_bytes": st.model_bytes,
            "kv_cache_bytes": st.kv_cache_bytes,
        }

    def translate_pdf(self, pdf_bytes, src, tgt, form, glossary_entries=None):
        t0 = time.time()
        pages, parser_name = extract_pdf_pages(pdf_bytes)
        out_pages = []
        total_chunks = 0
        total_gen = 0
        total_dec_ms = 0.0
        for p_idx, page_text in enumerate(pages, start=1):
            chunks = split_chunks(page_text, 900)
            if not chunks:
                continue
            translated_chunks = []
            for ch in chunks:
                tr, st = self.translate(ch, src, tgt, form, glossary_entries=glossary_entries)
                if tr is None:
                    return None, st
                translated_chunks.append(tr)
                total_chunks += 1
                total_gen += st["gen_tokens"]
                total_dec_ms += st["decode_ms"]
            header = f"--- Page {p_idx} / {len(pages)} ---\n" if len(pages) > 1 else ""
            out_pages.append(header + "\n\n".join(translated_chunks))
        if not out_pages:
            return None, {"error": "PDFからテキストを抽出できませんでした（スキャン画像PDFの可能性があります）"}
        elapsed = time.time() - t0
        avg_tps = (total_gen * 1000.0 / total_dec_ms) if total_dec_ms > 0 else 0.0
        return "\n\n".join(out_pages), {
            "pages": len(pages),
            "chunks": total_chunks,
            "elapsed_s": elapsed,
            "tok_per_sec": avg_tps,
            "parser": parser_name,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .p3q model file")
    ap.add_argument("--lib", default="./libplamo3_nano.so", help="Path to libplamo3_nano.so")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()

    eng = Engine(os.path.abspath(args.lib), os.path.abspath(args.model), args.ctx, args.threads)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path not in ("/api/translate", "/api/translate_pdf"):
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            g_entries = parse_glossary(req.get("glossary", ""))
            if self.path == "/api/translate":
                tr, st = eng.translate(
                    req.get("text", ""),
                    req.get("src", ""),
                    req.get("tgt", "ja"),
                    req.get("form", ""),
                    glossary_entries=g_entries,
                )
            else:
                try:
                    pdf_bytes = base64.b64decode(req.get("pdf_b64", ""))
                    tr, st = eng.translate_pdf(
                        pdf_bytes,
                        req.get("src", ""),
                        req.get("tgt", "ja"),
                        req.get("form", ""),
                        glossary_entries=g_entries,
                    )
                except Exception as e:
                    tr, st = None, {"error": str(e)}

            payload = (
                json.dumps({"translation": tr, "stats": st}, ensure_ascii=False).encode("utf-8")
                if tr is not None
                else json.dumps(st, ensure_ascii=False).encode("utf-8")
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[plamo3-webui] Serving http://{args.host}:{args.port} (threads={args.threads}, ctx={args.ctx})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
