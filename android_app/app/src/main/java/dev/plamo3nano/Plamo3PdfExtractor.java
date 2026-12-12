package dev.plamo3nano;

import android.content.ContentResolver;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.pdf.PdfDocument;
import android.graphics.pdf.PdfRenderer;
import android.graphics.pdf.PdfRendererPreV;
import android.graphics.pdf.content.PdfPageTextContent;
import android.net.Uri;
import android.os.Build;
import android.os.ParcelFileDescriptor;
import android.os.ext.SdkExtensions;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.Inflater;

/**
 * Lightweight hybrid PDF text extractor for Android:
 *  1. Android 15+ (API 35+): OS built-in PDFium via PdfRenderer.Page.getTextContents() (0 KB APK overhead)
 *  2. Android 12-14 + SDK Extension 13+: OS built-in PDFium via PdfRendererPreV.Page.getTextContents()
 *  3. Fallback (older SDK extensions): zero-dependency pure-Java FlateDecode + ToUnicode + BT/ET parser
 */
public final class Plamo3PdfExtractor {

    public static final class PdfResult {
        public final List<String> pages;
        public final String engineName;

        public PdfResult(List<String> pages, String engineName) {
            this.pages = pages;
            this.engineName = engineName;
        }
    }

    public static PdfResult extractPages(ContentResolver cr, Uri uri) throws IOException {
        if (Build.VERSION.SDK_INT >= 35) {
            try (ParcelFileDescriptor pfd = cr.openFileDescriptor(uri, "r")) {
                if (pfd != null) {
                    return Api35Pdfium.extract(pfd);
                }
            } catch (Throwable ignored) {
                // Fall through to fallback parser if platform PDFium rejects the file
            }
        } else if (Build.VERSION.SDK_INT >= 31 && hasPdfPreVExtension()) {
            try (ParcelFileDescriptor pfd = cr.openFileDescriptor(uri, "r")) {
                if (pfd != null) {
                    return PreVPdfium.extract(pfd);
                }
            } catch (Throwable ignored) {
                // Fall through
            }
        }

        byte[] raw = readAllBytes(cr, uri);
        List<String> pages = FallbackPdfParser.extract(raw);
        return new PdfResult(pages, "Fallback-Java");
    }

    private static boolean hasPdfPreVExtension() {
        try {
            return SdkExtensions.getExtensionVersion(Build.VERSION_CODES.S) >= 13;
        } catch (Throwable t) {
            return false;
        }
    }

    /* Separate static helper classes prevent class-verification failures on older API levels. */
    private static final class Api35Pdfium {
        static PdfResult extract(ParcelFileDescriptor pfd) throws IOException {
            List<String> pages = new ArrayList<>();
            try (PdfRenderer renderer = new PdfRenderer(pfd)) {
                int count = renderer.getPageCount();
                for (int i = 0; i < count; ++i) {
                    try (PdfRenderer.Page page = renderer.openPage(i)) {
                        List<PdfPageTextContent> contents = page.getTextContents();
                        StringBuilder sb = new StringBuilder();
                        if (contents != null) {
                            for (PdfPageTextContent tc : contents) {
                                String t = tc.getText();
                                if (t != null && !t.isEmpty()) {
                                    if (sb.length() > 0) sb.append('\n');
                                    sb.append(t);
                                }
                            }
                        }
                        pages.add(normalizeExtractedText(sb.toString()));
                    }
                }
            }
            return new PdfResult(pages, "Android-PDFium (API 35+)");
        }
    }

    private static final class PreVPdfium {
        static PdfResult extract(ParcelFileDescriptor pfd) throws IOException {
            List<String> pages = new ArrayList<>();
            try (PdfRendererPreV renderer = new PdfRendererPreV(pfd)) {
                int count = renderer.getPageCount();
                for (int i = 0; i < count; ++i) {
                    try (PdfRendererPreV.Page page = renderer.openPage(i)) {
                        List<PdfPageTextContent> contents = page.getTextContents();
                        StringBuilder sb = new StringBuilder();
                        if (contents != null) {
                            for (PdfPageTextContent tc : contents) {
                                String t = tc.getText();
                                if (t != null && !t.isEmpty()) {
                                    if (sb.length() > 0) sb.append('\n');
                                    sb.append(t);
                                }
                            }
                        }
                        pages.add(normalizeExtractedText(sb.toString()));
                    }
                }
            }
            return new PdfResult(pages, "Android-PDFium (Ext 13+)");
        }
    }

    /**
     * Clean PDF line-wrapping artifacts while preserving paragraph breaks.
     */
    public static String normalizeExtractedText(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String s = raw.replace("\r\n", "\n").replace("\r", "\n");
        // Join hyphenated English line breaks: "transla-\ntion" -> "translation"
        s = s.replaceAll("([A-Za-z])-\\n([a-z])", "$1$2");
        String[] lines = s.split("\n", -1);
        StringBuilder out = new StringBuilder(s.length());
        StringBuilder para = new StringBuilder();
        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                if (para.length() > 0) {
                    if (out.length() > 0) out.append("\n\n");
                    out.append(para);
                    para.setLength(0);
                }
            } else {
                if (para.length() > 0) {
                    char prev = para.charAt(para.length() - 1);
                    char next = trimmed.charAt(0);
                    // Insert space between ASCII/Latin words, no extra space between CJK chars
                    if (isAsciiWordChar(prev) && isAsciiWordChar(next)) {
                        para.append(' ');
                    } else if ((prev == ',' || prev == '.' || prev == ';' || prev == ':' || prev == '?' || prev == '!')
                               && next < 128) {
                        para.append(' ');
                    }
                }
                para.append(trimmed);
            }
        }
        if (para.length() > 0) {
            if (out.length() > 0) out.append("\n\n");
            out.append(para);
        }
        return out.toString().trim();
    }

    private static boolean isAsciiWordChar(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ')' || c == ']' || c == '"';
    }

    /**
     * Split page text into translation-friendly chunks (~900 chars) so input+output
     * stays comfortably inside PLaMo 3's 2048-token sliding window.
     */
    public static List<String> splitIntoChunks(String text, int maxChars) {
        List<String> chunks = new ArrayList<>();
        if (text == null || text.trim().isEmpty()) return chunks;
        String[] paras = text.split("\n\n+");
        StringBuilder cur = new StringBuilder();
        for (String p : paras) {
            String pt = p.trim();
            if (pt.isEmpty()) continue;
            if (pt.length() > maxChars) {
                if (cur.length() > 0) {
                    chunks.add(cur.toString().trim());
                    cur.setLength(0);
                }
                splitLongParagraph(pt, maxChars, chunks);
            } else if (cur.length() + pt.length() + 2 > maxChars) {
                if (cur.length() > 0) {
                    chunks.add(cur.toString().trim());
                    cur.setLength(0);
                }
                cur.append(pt);
            } else {
                if (cur.length() > 0) cur.append("\n\n");
                cur.append(pt);
            }
        }
        if (cur.length() > 0) {
            chunks.add(cur.toString().trim());
        }
        return chunks;
    }

    private static void splitLongParagraph(String para, int maxChars, List<String> out) {
        int start = 0;
        int n = para.length();
        while (start < n) {
            int end = Math.min(n, start + maxChars);
            if (end < n) {
                int cut = findSentenceBreak(para, start, end);
                if (cut > start + maxChars / 3) {
                    end = cut;
                }
            }
            String sub = para.substring(start, end).trim();
            if (!sub.isEmpty()) out.add(sub);
            start = end;
            while (start < n && Character.isWhitespace(para.charAt(start))) start++;
        }
    }

    private static int findSentenceBreak(String s, int start, int limit) {
        for (int i = limit - 1; i > start; --i) {
            char c = s.charAt(i);
            if (c == '。' || c == '！' || c == '？' || c == '\n') return i + 1;
            if ((c == '.' || c == '!' || c == '?') && i + 1 < s.length() && Character.isWhitespace(s.charAt(i + 1))) {
                return i + 1;
            }
        }
        for (int i = limit - 1; i > start; --i) {
            if (Character.isWhitespace(s.charAt(i))) return i;
        }
        return limit;
    }


    /**
     * Render translated per-page text into a clean, readable A4 PDF document
     * using Android's built-in PdfDocument + StaticLayout (zero external dependencies).
     */
    public static void writeTranslatedPdf(List<String> translatedPages, OutputStream out) throws IOException {
        final int pageW = 595; // A4 width in pt
        final int pageH = 842; // A4 height in pt
        final int marginX = 42;
        final int marginTop = 48;
        final int marginBottom = 42;
        final int contentW = pageW - marginX * 2;
        final float maxBodyH = pageH - marginTop - marginBottom;

        TextPaint bodyPaint = new TextPaint();
        bodyPaint.setColor(Color.rgb(24, 24, 28));
        bodyPaint.setTextSize(10.5f);
        bodyPaint.setAntiAlias(true);

        TextPaint headerPaint = new TextPaint();
        headerPaint.setColor(Color.rgb(110, 110, 120));
        headerPaint.setTextSize(8.5f);
        headerPaint.setAntiAlias(true);

        PdfDocument doc = new PdfDocument();
        int totalOrigPages = Math.max(1, translatedPages.size());
        int pdfPageNum = 0;

        try {
            for (int origIdx = 0; origIdx < translatedPages.size(); ++origIdx) {
                String text = translatedPages.get(origIdx);
                if (text == null) text = "";
                text = text.trim();
                if (text.isEmpty()) text = "(空ページ)";

                StaticLayout layout = StaticLayout.Builder
                    .obtain(text, 0, text.length(), bodyPaint, contentW)
                    .setAlignment(Layout.Alignment.ALIGN_NORMAL)
                    .setLineSpacing(4.0f, 1.15f)
                    .setIncludePad(false)
                    .build();

                int lineCount = layout.getLineCount();
                int startLine = 0;
                int subIdx = 0;

                while (startLine < lineCount || (startLine == 0 && lineCount == 0)) {
                    pdfPageNum++;
                    PdfDocument.PageInfo pageInfo = new PdfDocument.PageInfo.Builder(pageW, pageH, pdfPageNum).create();
                    PdfDocument.Page page = doc.startPage(pageInfo);
                    Canvas canvas = page.getCanvas();
                    canvas.drawColor(Color.WHITE);

                    String hdr = (totalOrigPages > 1)
                        ? String.format(java.util.Locale.US, "MicroPlamo Translated PDF  |  Page %d / %d%s",
                            origIdx + 1, totalOrigPages, (subIdx > 0 ? " (cont.)" : ""))
                        : "MicroPlamo Translated PDF";
                    canvas.drawText(hdr, marginX, 30f, headerPaint);

                    int startTop = layout.getLineTop(startLine);
                    int endLine = startLine;
                    while (endLine < lineCount) {
                        int lineBottom = layout.getLineBottom(endLine) - startTop;
                        if (lineBottom > maxBodyH && endLine > startLine) {
                            break;
                        }
                        endLine++;
                    }
                    if (endLine == startLine && startLine < lineCount) {
                        endLine = startLine + 1;
                    }

                    canvas.save();
                    canvas.translate(marginX, marginTop - startTop);
                    canvas.clipRect(0, startTop, contentW,
                        (endLine > 0 ? layout.getLineBottom(endLine - 1) : startTop + (int) maxBodyH));
                    layout.draw(canvas);
                    canvas.restore();

                    doc.finishPage(page);
                    if (endLine >= lineCount) break;
                    startLine = endLine;
                    subIdx++;
                }
            }
            doc.writeTo(out);
        } finally {
            doc.close();
        }
    }

    private static byte[] readAllBytes(ContentResolver cr, Uri uri) throws IOException {
        try (InputStream ins = cr.openInputStream(uri);
             ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
            if (ins == null) throw new IOException("Cannot open PDF URI");
            byte[] buf = new byte[65536];
            int n;
            while ((n = ins.read(buf)) > 0) bos.write(buf, 0, n);
            return bos.toByteArray();
        }
    }

    /**
     * Zero-dependency pure-Java fallback parser for devices without Android PDFium text API.
     * Supports FlateDecode streams, ToUnicode CMap (bfchar/bfrange), and BT..ET Tj/TJ operators.
     */
    private static final class FallbackPdfParser {
        static List<String> extract(byte[] data) {
            String latin = new String(data, StandardCharsets.ISO_8859_1);
            Map<Integer, String> cmap = new HashMap<>();
            List<String> streams = new ArrayList<>();

            int pos = 0;
            while (pos < data.length) {
                int st = latin.indexOf("stream", pos);
                if (st < 0) break;
                int headerStart = Math.max(0, st - 512);
                String dict = latin.substring(headerStart, st);
                int dataStart = st + 6;
                if (dataStart < data.length && data[dataStart] == '\r') dataStart++;
                if (dataStart < data.length && data[dataStart] == '\n') dataStart++;
                int en = latin.indexOf("endstream", dataStart);
                if (en < 0) break;
                int dataEnd = en;
                while (dataEnd > dataStart && (data[dataEnd - 1] == '\n' || data[dataEnd - 1] == '\r')) {
                    dataEnd--;
                }

                byte[] content = null;
                if (dict.contains("/FlateDecode")) {
                    content = inflateQuiet(data, dataStart, dataEnd - dataStart);
                } else if (!dict.contains("/DCTDecode") && !dict.contains("/JPXDecode") && !dict.contains("/CCITTFaxDecode")) {
                    content = new byte[dataEnd - dataStart];
                    System.arraycopy(data, dataStart, content, 0, content.length);
                }

                if (content != null && content.length > 0) {
                    String s = new String(content, StandardCharsets.ISO_8859_1);
                    if (s.contains("begincmap") || s.contains("beginbfchar") || s.contains("beginbfrange")) {
                        parseCMap(s, cmap);
                    } else if (s.contains("BT") && (s.contains("Tj") || s.contains("TJ"))) {
                        streams.add(s);
                    }
                }
                pos = en + 9;
            }

            List<String> pages = new ArrayList<>();
            for (String s : streams) {
                String text = normalizeExtractedText(extractTextFromStream(s, cmap));
                if (!text.isEmpty()) pages.add(text);
            }
            return pages;
        }

        private static byte[] inflateQuiet(byte[] src, int off, int len) {
            if (len <= 0) return null;
            Inflater inf = new Inflater();
            inf.setInput(src, off, len);
            ByteArrayOutputStream out = new ByteArrayOutputStream(Math.min(len * 3, 262144));
            byte[] buf = new byte[16384];
            try {
                while (!inf.finished()) {
                    int n = inf.inflate(buf);
                    if (n == 0) {
                        if (inf.needsInput() || inf.needsDictionary()) break;
                    } else {
                        out.write(buf, 0, n);
                    }
                    if (out.size() > 8 * 1024 * 1024) break;
                }
                return out.toByteArray();
            } catch (Exception e) {
                return null;
            } finally {
                inf.end();
            }
        }

        private static void parseCMap(String s, Map<Integer, String> cmap) {
            int p = 0;
            while ((p = s.indexOf("beginbfchar", p)) >= 0) {
                int end = s.indexOf("endbfchar", p);
                if (end < 0) break;
                String blk = s.substring(p + 11, end);
                int i = 0;
                while (i < blk.length()) {
                    int a0 = blk.indexOf('<', i);
                    if (a0 < 0) break;
                    int a1 = blk.indexOf('>', a0 + 1);
                    int b0 = blk.indexOf('<', a1 + 1);
                    if (a1 < 0 || b0 < 0) break;
                    int b1 = blk.indexOf('>', b0 + 1);
                    if (b1 < 0) break;
                    int code = parseHexInt(blk.substring(a0 + 1, a1));
                    String val = decodeHexUtf16(blk.substring(b0 + 1, b1));
                    if (code >= 0 && !val.isEmpty()) cmap.put(code, val);
                    i = b1 + 1;
                }
                p = end + 9;
            }
            p = 0;
            while ((p = s.indexOf("beginbfrange", p)) >= 0) {
                int end = s.indexOf("endbfrange", p);
                if (end < 0) break;
                String blk = s.substring(p + 12, end);
                int i = 0;
                while (i < blk.length()) {
                    int a0 = blk.indexOf('<', i);
                    if (a0 < 0) break;
                    int a1 = blk.indexOf('>', a0 + 1);
                    int b0 = blk.indexOf('<', a1 + 1);
                    if (a1 < 0 || b0 < 0) break;
                    int b1 = blk.indexOf('>', b0 + 1);
                    if (b1 < 0) break;
                    int c0 = blk.indexOf('<', b1 + 1);
                    if (c0 < 0) break;
                    int c1 = blk.indexOf('>', c0 + 1);
                    if (c1 < 0) break;
                    int lo = parseHexInt(blk.substring(a0 + 1, a1));
                    int hi = parseHexInt(blk.substring(b0 + 1, b1));
                    int dst = parseHexInt(blk.substring(c0 + 1, c1));
                    if (lo >= 0 && hi >= lo && hi - lo < 4096 && dst >= 0) {
                        for (int k = 0; k <= hi - lo; ++k) {
                            cmap.put(lo + k, new String(Character.toChars(dst + k)));
                        }
                    }
                    i = c1 + 1;
                }
                p = end + 10;
            }
        }

        private static String extractTextFromStream(String s, Map<Integer, String> cmap) {
            StringBuilder out = new StringBuilder();
            int n = s.length();
            int i = 0;
            boolean inText = false;
            while (i < n) {
                if (!inText) {
                    int bt = s.indexOf("BT", i);
                    if (bt < 0) break;
                    inText = true;
                    i = bt + 2;
                    continue;
                }
                char c = s.charAt(i);
                if (c == 'E' && i + 1 < n && s.charAt(i + 1) == 'T') {
                    inText = false;
                    out.append('\n');
                    i += 2;
                    continue;
                }
                if (c == '(') {
                    StringBuilder lit = new StringBuilder();
                    int depth = 1;
                    i++;
                    while (i < n && depth > 0) {
                        char ch = s.charAt(i++);
                        if (ch == '\\' && i < n) {
                            char e = s.charAt(i++);
                            if (e == 'n') lit.append('\n');
                            else if (e == 'r') lit.append('\r');
                            else if (e == 't') lit.append('\t');
                            else if (e >= '0' && e <= '7') {
                                int oct = e - '0';
                                for (int k = 0; k < 2 && i < n && s.charAt(i) >= '0' && s.charAt(i) <= '7'; ++k) {
                                    oct = (oct << 3) + (s.charAt(i++) - '0');
                                }
                                lit.append((char) oct);
                            } else lit.append(e);
                        } else if (ch == '(') {
                            depth++;
                            lit.append(ch);
                        } else if (ch == ')') {
                            depth--;
                            if (depth > 0) lit.append(ch);
                        } else {
                            lit.append(ch);
                        }
                    }
                    out.append(lit);
                } else if (c == '<' && i + 1 < n && s.charAt(i + 1) != '<') {
                    int end = s.indexOf('>', i + 1);
                    if (end < 0) break;
                    String hex = s.substring(i + 1, end).replaceAll("\\s+", "");
                    out.append(decodeHexWithCMap(hex, cmap));
                    i = end + 1;
                } else if (c == 'T' && i + 1 < n && (s.charAt(i + 1) == '*' || s.charAt(i + 1) == 'd' || s.charAt(i + 1) == 'D')) {
                    out.append('\n');
                    i += 2;
                } else {
                    i++;
                }
            }
            return out.toString();
        }

        private static String decodeHexWithCMap(String hex, Map<Integer, String> cmap) {
            if (hex.isEmpty()) return "";
            StringBuilder sb = new StringBuilder();
            if (!cmap.isEmpty() && hex.length() % 4 == 0) {
                for (int i = 0; i + 4 <= hex.length(); i += 4) {
                    int code = parseHexInt(hex.substring(i, i + 4));
                    String mapped = cmap.get(code);
                    if (mapped != null) sb.append(mapped);
                    else if (code >= 32 && code < 0xFFFE) sb.append((char) code);
                }
                return sb.toString();
            }
            for (int i = 0; i + 2 <= hex.length(); i += 2) {
                int code = parseHexInt(hex.substring(i, i + 2));
                String mapped = cmap.get(code);
                if (mapped != null) sb.append(mapped);
                else if (code >= 32 && code < 127) sb.append((char) code);
            }
            return sb.toString();
        }

        private static int parseHexInt(String h) {
            try {
                return Integer.parseInt(h.trim(), 16);
            } catch (Exception e) {
                return -1;
            }
        }

        private static String decodeHexUtf16(String h) {
            String clean = h.replaceAll("\\s+", "");
            if (clean.length() < 2) return "";
            if (clean.length() % 2 != 0) clean = "0" + clean;
            byte[] b = new byte[clean.length() / 2];
            for (int i = 0; i < b.length; ++i) {
                b[i] = (byte) Integer.parseInt(clean.substring(i * 2, i * 2 + 2), 16);
            }
            if (b.length >= 2 && b.length % 2 == 0) {
                return new String(b, StandardCharsets.UTF_16BE);
            }
            return new String(b, StandardCharsets.ISO_8859_1);
        }
    }
}
