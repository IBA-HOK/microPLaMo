#!/usr/bin/env python3
"""
MicroPlamo - Zero-Dependency Mobile & Desktop Local Web App
Runs on Ubuntu/Linux desktop, macOS, or Nothing Phone (2) via Termux (http://127.0.0.1:8080).
Calls libplamo3_nano.so directly via ctypes (supports Continuous-Batching 4-paragraph parallel PDF translation).
Supports PDF translation in both Text Display mode and Translated Japanese PDF Export mode.
"""

import argparse
import base64
import ctypes
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>MicroPlamo // 0.8B</title>
<style>
  :root { --bg:#0b0b0d; --card:#141418; --border:#26262e; --accent:#d71921; --fg:#f2f2f7; --muted:#8e8e98; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; padding:16px; max-width:780px; margin-inline:auto; }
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
  .dlbtn { background:#1f4d3a; border:1px solid #2e6f54; color:#fff; font-weight:600; padding:13px 16px; border-radius:12px; cursor:pointer; display:none; }
  .go:disabled, .pdfbtn:disabled { opacity:.5; }
  .out { min-height:120px; max-height:420px; overflow-y:auto; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; font-size:15px; line-height:1.65; white-space:pre-wrap; margin-top:10px; }
  .stats { margin-top:10px; font-size:12px; font-family:monospace; color:#88c0d0; }
</style>
</head>
<body>
  <h1><span class="dot"></span>MicroPlamo // 0.8B</h1>
  <div class="sub" id="info">Offline On-Device Engine (Q4_0_R4 + Batch-4 + Glossary + Dual-Mode PDF)</div>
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
    <select id="pdfMode" title="PDF翻訳の出力モード">
      <option value="text">PDFモード: テキスト表示</option>
      <option value="pdf">PDFモード: レイアウト保持・日本語PDF（図表そのまま）</option>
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
    <button class="dlbtn" id="dlPdfBtn" onclick="downloadLastPdf()">翻訳PDF保存</button>
    <input type="file" id="pdfFile" accept="application/pdf" style="display:none" onchange="runPdf(this)">
  </div>
  <div class="out" id="out"></div>
  <div class="stats" id="stats"></div>
<script>
let lastPdfB64 = null;
let lastPdfName = 'MicroPlamo_translated.pdf';

window.addEventListener('DOMContentLoaded',()=>{
  const g=localStorage.getItem('plamo3_gloss');
  if(g) document.getElementById('gloss').value=g;
});

function downloadLastPdf() {
  if (!lastPdfB64) return;
  const bin = atob(lastPdfB64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], {type: 'application/pdf'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = lastPdfName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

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
  const mode = document.getElementById('pdfMode').value;
  const btn = document.getElementById('btn');
  const pdfBtn = document.getElementById('pdfBtn');
  const dlPdfBtn = document.getElementById('dlPdfBtn');
  const out = document.getElementById('out');
  const stats = document.getElementById('stats');
  btn.disabled = true; pdfBtn.disabled = true; dlPdfBtn.style.display = 'none';
  lastPdfB64 = null;
  lastPdfName = file.name.replace(/\.pdf$/i, '') + '_translated.pdf';
  out.textContent = '';
  stats.textContent = `PDF並列翻訳中 (${mode === 'pdf' ? 'PDF出力モード' : 'テキストモード'}): ${file.name}...`;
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
      body: JSON.stringify({pdf_b64, src, tgt, form, export_pdf: (mode === 'pdf'), glossary: document.getElementById('gloss').value})
    });
    const data = await res.json();
    out.textContent = data.translation || data.error || '';
    if (data.pdf_out_b64) {
      lastPdfB64 = data.pdf_out_b64;
      dlPdfBtn.style.display = 'inline-block';
      if (mode === 'pdf') downloadLastPdf();
    }
    if (data.stats) {
      const s = data.stats;
      stats.textContent = `PDF完了: ${s.pages}ページ / ${s.chunks}チャンク (${s.elapsed_s.toFixed(1)}s, avg ${s.tok_per_sec.toFixed(1)} tok/s) | parser=${s.parser} | writer=${s.writer || '-'}`;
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
    """Extract text per page using best available OSS PDF parser (pypdfium2 -> PyMuPDF -> pypdf -> pdftotext)."""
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
        pass

    # Fallback: poppler pdftotext CLI (commonly pre-installed on Ubuntu desktop)
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(pdf_bytes)
            tmp_path = tf.name
        try:
            proc = subprocess.run(["pdftotext", "-enc", "UTF-8", tmp_path, "-"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            raw = proc.stdout.decode("utf-8", errors="replace")
            pages = [normalize_pdf_text(p) for p in raw.split("\x0c")]
            while pages and not pages[-1]:
                pages.pop()
            if pages:
                return pages, "pdftotext (poppler)"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    except Exception:
        pass

    raise RuntimeError("PDFパーサーが見つかりません。Ubuntu では: sudo apt install poppler-utils または pip install pypdfium2 を実行してください")


def _wrap_cjk_lines(text: str, max_units: float = 82.0):
    """Wrap mixed Japanese/English text cleanly into lines fitting A4 body width."""
    lines = []
    for para in (text or "").replace("\r\n", "\n").split("\n"):
        if not para.strip():
            lines.append("")
            continue
        cur = []
        units = 0.0
        for ch in para:
            w = 1.0 if ord(ch) < 128 else 1.85
            if units + w > max_units and cur:
                lines.append("".join(cur))
                cur = [ch]
                units = w
            else:
                cur.append(ch)
                units += w
        if cur:
            lines.append("".join(cur))
    return lines


def extract_pdf_layout_blocks(pdf_bytes: bytes):
    """
    Extract text-only blocks with exact bounding boxes using PyMuPDF (fitz).
    Returns (pages_blocks, parser_name) where pages_blocks[p] is a list of
    (x0, y0, x1, y1, text). Images (block_type == 1) and vector graphics are untouched.
    Returns (None, None) if PyMuPDF is not installed.
    """
    try:
        import fitz
    except ImportError:
        return None, None

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_blocks = []
    try:
        for page in doc:
            raw_blocks = page.get_text("blocks", sort=True)
            p_blocks = []
            for b in raw_blocks:
                # b = (x0, y0, x1, y1, text, block_no, block_type); block_type 0 == text
                if len(b) < 7 or b[6] != 0:
                    continue
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                if (x1 - x0) < 4.0 or (y1 - y0) < 4.0:
                    continue
                txt = normalize_pdf_text(b[4] or "")
                if not txt:
                    continue
                p_blocks.append((x0, y0, x1, y1, txt))
            pages_blocks.append(p_blocks)
    finally:
        doc.close()
    return pages_blocks, "PyMuPDF-Layout (MuPDF)"


def generate_layout_preserving_pdf_bytes(pdf_bytes: bytes, pages_blocks, translated_blocks):
    """
    Preserve the original PDF layout, figures, charts, photos, tables, and vector graphics:
    redact ONLY the original text block rectangles (keeping images and line art intact),
    then insert auto-fitted translated Japanese text into each block's bounding box.
    """
    import fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        img_none = getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0)
        line_none = getattr(fitz, "PDF_REDACT_LINE_ART_NONE", None)
        for p_idx, page in enumerate(doc):
            if p_idx >= len(pages_blocks) or p_idx >= len(translated_blocks):
                continue
            p_blocks = pages_blocks[p_idx]
            p_trans = translated_blocks[p_idx]
            nb = min(len(p_blocks), len(p_trans))
            if nb == 0:
                continue

            # 1. Add white redaction annotations strictly over text blocks
            for b_idx in range(nb):
                jp = (p_trans[b_idx] or "").strip()
                if not jp:
                    continue
                x0, y0, x1, y1, _ = p_blocks[b_idx]
                rect = fitz.Rect(x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5)
                page.add_redact_annot(rect, fill=(1, 1, 1))

            # Apply redactions without touching embedded images or vector line art
            try:
                if line_none is not None:
                    page.apply_redactions(images=img_none, graphics=line_none)
                else:
                    page.apply_redactions(images=img_none)
            except TypeError:
                page.apply_redactions(images=img_none)

            # 2. Insert auto-fitted Japanese text inside each original text bounding box
            page_h = page.rect.height
            for b_idx in range(nb):
                jp = (p_trans[b_idx] or "").strip()
                if not jp:
                    continue
                x0, y0, x1, y1, _ = p_blocks[b_idx]
                box_h = max(10.0, y1 - y0)
                rect = fitz.Rect(x0, y0, max(x1, x0 + 24.0), max(y1, y0 + 10.0))
                max_fs = min(13.0, max(6.5, box_h * 0.72))
                placed = False
                fs = max_fs
                while fs >= 4.5:
                    rc = page.insert_textbox(
                        rect,
                        jp,
                        fontsize=fs,
                        fontname="japan",
                        color=(0.08, 0.08, 0.10),
                        align=fitz.TEXT_ALIGN_LEFT,
                    )
                    if rc >= 0:
                        placed = True
                        break
                    fs -= 0.75
                if not placed:
                    expanded = fitz.Rect(rect.x0, rect.y0, rect.x1, min(page_h - 6.0, rect.y1 + 28.0))
                    page.insert_textbox(
                        expanded,
                        jp,
                        fontsize=4.5,
                        fontname="japan",
                        color=(0.08, 0.08, 0.10),
                        align=fitz.TEXT_ALIGN_LEFT,
                    )

        data = doc.tobytes(deflate=True, garbage=3)
        return data, "PyMuPDF-LayoutPreserving"
    finally:
        doc.close()


def generate_translated_pdf_bytes(translated_pages):
    """
    Generate an A4 translated PDF containing Japanese/English text.
    Tries PyMuPDF (fitz) first for richest font shaping, then falls back to
    a zero-dependency pure-Python PDF 1.4 Type0/CIDFont (HeiseiKakuGo-W5) writer.
    """
    try:
        import fitz
        doc = fitz.open()
        total = max(1, len(translated_pages))
        for p_idx, page_txt in enumerate(translated_pages, start=1):
            body = (page_txt or "").strip() or "(空ページ)"
            lines = _wrap_cjk_lines(body, max_units=82.0)
            chunk_lines = 44
            for sub_i in range(0, max(1, len(lines)), chunk_lines):
                page = doc.new_page(width=595, height=842)
                hdr = f"MicroPlamo Translated PDF  |  Page {p_idx} / {total}" + (" (cont.)" if sub_i > 0 else "")
                page.insert_text((42, 32), hdr, fontsize=8.5, fontname="helv", color=(0.45, 0.45, 0.5))
                block = "\n".join(lines[sub_i:sub_i + chunk_lines])
                page.insert_text((42, 54), block, fontsize=10.5, fontname="japan", color=(0.1, 0.1, 0.12))
        data = doc.tobytes(deflate=True)
        doc.close()
        return data, "PyMuPDF"
    except Exception:
        pass

    # Zero-dependency pure-Python PDF 1.4 writer with Japanese Type0 CIDFont (HeiseiKakuGo-W5 / UniJIS-UTF16-H)
    total = max(1, len(translated_pages))
    page_streams = []
    for p_idx, page_txt in enumerate(translated_pages, start=1):
        body = (page_txt or "").strip() or "(空ページ)"
        lines = _wrap_cjk_lines(body, max_units=78.0)
        lines_per_page = 43
        for sub_i in range(0, max(1, len(lines)), lines_per_page):
            sub_lines = lines[sub_i:sub_i + lines_per_page]
            hdr = f"MicroPlamo Translated PDF  |  Page {p_idx} / {total}" + (" (cont.)" if sub_i > 0 else "")
            ops = [
                "BT",
                "/F2 8.5 Tf",
                "0.45 0.45 0.50 rg",
                "42 812 Td",
                f"<{hdr.encode('ascii', 'replace').hex()}> Tj",
                "ET",
                "BT",
                "/F1 10.5 Tf",
                "0.08 0.08 0.10 rg",
                "16 TL",
                "42 786 Td",
            ]
            for ln in sub_lines:
                hex_u16 = ln.encode("utf-16-be", errors="replace").hex()
                ops.append(f"<{hex_u16}> Tj T*")
            ops.append("ET")
            page_streams.append("\n".join(ops).encode("ascii"))

    # Build PDF objects
    # 1: Catalog, 2: Pages, 3: Type0 CJK Font, 4: CIDFont, 5: FontDescriptor, 6: Helvetica
    objs = {}
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[3] = b"<< /Type /Font /Subtype /Type0 /BaseFont /HeiseiKakuGo-W5 /Encoding /UniJIS-UTF16-H /DescendantFonts [4 0 R] >>"
    objs[4] = (
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /HeiseiKakuGo-W5 "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> "
        b"/FontDescriptor 5 0 R /DW 1000 >>"
    )
    objs[5] = (
        b"<< /Type /FontDescriptor /FontName /HeiseiKakuGo-W5 /Flags 4 "
        b"/FontBBox [-92 -250 1010 922] /ItalicAngle 0 /Ascent 752 /Descent -221 /CapHeight 737 /StemV 114 >>"
    )
    objs[6] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    page_obj_ids = []
    next_id = 7
    for raw_stream in page_streams:
        comp = zlib.compress(raw_stream)
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        objs[content_id] = f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream"
        objs[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 6 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_obj_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {}
    for oid in sorted(objs.keys()):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n".encode("ascii") + objs[oid] + b"\nendobj\n"
    xref_pos = len(out)
    max_oid = max(objs.keys())
    out += f"xref\n0 {max_oid + 1}\n0000000000 65535 f \n".encode("ascii")
    for oid in range(1, max_oid + 1):
        out += f"{offsets[oid]:010d} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {max_oid + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    return bytes(out), "Builtin-CIDFont-PDF"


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
    def __init__(self, lib_path, model_path, max_ctx=4096, threads=4):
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
        self.has_batch = hasattr(self.lib, "plamo3_translate_batch")
        if self.has_batch:
            self.lib.plamo3_translate_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(Plamo3Stats),
            ]
            self.lib.plamo3_translate_batch.restype = ctypes.c_int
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

    def translate_batch(self, texts, src, tgt, form, max_new_tokens=0, glossary_entries=None):
        count = len(texts)
        if not self.has_batch or count <= 1:
            outs = []
            tot_gen, tot_dec = 0, 0.0
            for t in texts:
                tr, st = self.translate(t, src, tgt, form, max_new_tokens, glossary_entries)
                if tr is None:
                    return None, st
                outs.append(tr)
                tot_gen += st["gen_tokens"]
                tot_dec += st["decode_ms"]
            return outs, {"gen_tokens": tot_gen, "decode_ms": tot_dec}

        masked_pairs = [apply_glossary_mask(t, glossary_entries or []) for t in texts]
        c_in = (ctypes.c_char_p * count)(*[mp[0].encode("utf-8") for mp in masked_pairs])
        raw_bufs = [ctypes.create_string_buffer(65536) for _ in range(count)]
        c_out = (ctypes.c_char_p * count)(*[ctypes.cast(b, ctypes.c_char_p) for b in raw_bufs])
        c_caps = (ctypes.c_size_t * count)(*[len(b) for b in raw_bufs])
        st = Plamo3Stats()
        with self.lock:
            rc = self.lib.plamo3_translate_batch(
                self.ctx,
                c_in,
                count,
                (src or "").encode("utf-8"),
                tgt.encode("utf-8"),
                (form or "").encode("utf-8"),
                max_new_tokens,
                c_out,
                c_caps,
                ctypes.byref(st),
            )
        if rc < 0:
            return None, {"error": f"translate_batch failed ({rc})"}
        outs = [
            unmask_glossary(raw_bufs[i].value.decode("utf-8", errors="replace"), masked_pairs[i][1])
            for i in range(count)
        ]
        return outs, {"gen_tokens": st.gen_tokens, "decode_ms": st.decode_ms}

    def translate_pdf(self, pdf_bytes, src, tgt, form, glossary_entries=None, export_pdf=False):
        t0 = time.time()

        # Layout-preserving PDF export mode via PyMuPDF (keeps figures/charts/tables intact)
        if export_pdf:
            pages_blocks, layout_parser = extract_pdf_layout_blocks(pdf_bytes)
            if pages_blocks is not None:
                block_meta = []
                for p_idx, p_blocks in enumerate(pages_blocks):
                    for b_idx, (_, _, _, _, txt) in enumerate(p_blocks):
                        for ch in split_chunks(txt, 900):
                            block_meta.append((p_idx, b_idx, ch))
                if block_meta:
                    block_bufs = [[[] for _ in p_blocks] for p_blocks in pages_blocks]
                    total_items = len(block_meta)
                    total_gen = 0
                    total_dec_ms = 0.0
                    idx = 0
                    while idx < total_items:
                        bsz = min(4, total_items - idx)
                        batch_texts = [block_meta[idx + b][2] for b in range(bsz)]
                        outs, st = self.translate_batch(batch_texts, src, tgt, form, glossary_entries=glossary_entries)
                        if outs is None:
                            return None, st
                        for b in range(bsz):
                            p_idx, b_idx, _ = block_meta[idx + b]
                            block_bufs[p_idx][b_idx].append(outs[b])
                        total_gen += st["gen_tokens"]
                        total_dec_ms += st["decode_ms"]
                        idx += bsz

                    translated_blocks = [
                        [" ".join(chunks) for chunks in p_buf] for p_buf in block_bufs
                    ]
                    per_page_texts = ["\n\n".join(t for t in p_tr if t) for p_tr in translated_blocks]
                    display_blocks = []
                    for p_idx, pt in enumerate(per_page_texts, start=1):
                        if not pt:
                            continue
                        header = f"--- Page {p_idx} / {len(pages_blocks)} ---\n" if len(pages_blocks) > 1 else ""
                        display_blocks.append(header + pt)

                    try:
                        pdf_out_bytes, writer_name = generate_layout_preserving_pdf_bytes(
                            pdf_bytes, pages_blocks, translated_blocks
                        )
                    except Exception:
                        pdf_out_bytes, writer_name = generate_translated_pdf_bytes(per_page_texts)

                    elapsed = time.time() - t0
                    avg_tps = (total_gen * 1000.0 / total_dec_ms) if total_dec_ms > 0 else 0.0
                    return {
                        "translation": "\n\n".join(display_blocks),
                        "pdf_out_b64": base64.b64encode(pdf_out_bytes).decode("ascii"),
                        "stats": {
                            "pages": len(pages_blocks),
                            "chunks": total_items,
                            "elapsed_s": elapsed,
                            "tok_per_sec": avg_tps,
                            "parser": layout_parser,
                            "writer": writer_name,
                        },
                    }, None

        pages, parser_name = extract_pdf_pages(pdf_bytes)
        meta = []
        for p_idx, page_text in enumerate(pages):
            for ch in split_chunks(page_text, 900):
                meta.append((p_idx, ch))
        if not meta:
            return None, {"error": "PDFからテキストを抽出できませんでした（スキャン画像PDFの可能性があります）"}

        page_bufs = [[] for _ in range(len(pages))]
        total_chunks = len(meta)
        total_gen = 0
        total_dec_ms = 0.0

        idx = 0
        while idx < total_chunks:
            bsz = min(4, total_chunks - idx)
            batch_texts = [meta[idx + b][1] for b in range(bsz)]
            outs, st = self.translate_batch(batch_texts, src, tgt, form, glossary_entries=glossary_entries)
            if outs is None:
                return None, st
            for b in range(bsz):
                p_idx = meta[idx + b][0]
                page_bufs[p_idx].append(outs[b])
            total_gen += st["gen_tokens"]
            total_dec_ms += st["decode_ms"]
            idx += bsz

        per_page_texts = ["\n\n".join(chunks) for chunks in page_bufs]
        display_blocks = []
        for p_idx, pt in enumerate(per_page_texts, start=1):
            if not pt:
                continue
            header = f"--- Page {p_idx} / {len(pages)} ---\n" if len(pages) > 1 else ""
            display_blocks.append(header + pt)

        pdf_out_b64 = None
        writer_name = "-"
        if export_pdf:
            pdf_out_bytes, writer_name = generate_translated_pdf_bytes(per_page_texts)
            pdf_out_b64 = base64.b64encode(pdf_out_bytes).decode("ascii")

        elapsed = time.time() - t0
        avg_tps = (total_gen * 1000.0 / total_dec_ms) if total_dec_ms > 0 else 0.0
        return {
            "translation": "\n\n".join(display_blocks),
            "pdf_out_b64": pdf_out_b64,
            "stats": {
                "pages": len(pages),
                "chunks": total_chunks,
                "elapsed_s": elapsed,
                "tok_per_sec": avg_tps,
                "parser": parser_name,
                "writer": writer_name,
            },
        }, None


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
                resp = json.dumps({"translation": tr, "stats": st} if tr is not None else st).encode("utf-8")
            else:
                try:
                    pdf_bytes = base64.b64decode(req.get("pdf_b64", ""))
                    res_obj, err_obj = eng.translate_pdf(
                        pdf_bytes,
                        req.get("src", ""),
                        req.get("tgt", "ja"),
                        req.get("form", ""),
                        glossary_entries=g_entries,
                        export_pdf=bool(req.get("export_pdf", False)),
                    )
                    resp = json.dumps(res_obj if res_obj is not None else err_obj).encode("utf-8")
                except Exception as e:
                    resp = json.dumps({"error": str(e)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    print(f"[MicroPlamo WebUI] Serving on http://{args.host}:{args.port} (threads={args.threads}, batch4={eng.has_batch})")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
