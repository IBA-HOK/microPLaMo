package dev.plamo3nano;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Lightweight glossary / custom dictionary manager with placeholder-masking protection.
 * Format: one entry per line, "source=target" (or "source => target" / tab-separated).
 * Lines starting with '#' are comments.
 */
public final class Plamo3Glossary {

    public static final class Entry {
        public final String src;
        public final String tgt;
        public Entry(String src, String tgt) {
            this.src = src;
            this.tgt = tgt;
        }
    }

    public static final class MaskedText {
        public final String text;
        public final List<String> placeholders;
        public final List<String> targets;
        public final List<String> sources;

        MaskedText(String text, List<String> placeholders, List<String> targets, List<String> sources) {
            this.text = text;
            this.placeholders = placeholders;
            this.targets = targets;
            this.sources = sources;
        }
    }

    public static String loadRaw(File file) {
        if (file == null || !file.exists()) return "";
        try (FileInputStream fis = new FileInputStream(file)) {
            byte[] data = new byte[(int) Math.min(file.length(), 1024 * 1024)];
            int read = 0;
            while (read < data.length) {
                int n = fis.read(data, read, data.length - read);
                if (n <= 0) break;
                read += n;
            }
            return new String(data, 0, read, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "";
        }
    }

    public static void saveRaw(File file, String raw) throws IOException {
        try (FileOutputStream fos = new FileOutputStream(file)) {
            fos.write((raw == null ? "" : raw).getBytes(StandardCharsets.UTF_8));
        }
    }

    public static List<Entry> parse(String raw) {
        List<Entry> list = new ArrayList<>();
        if (raw == null || raw.isEmpty()) return list;
        String[] lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n");
        for (String line : lines) {
            String t = line.trim();
            if (t.isEmpty() || t.startsWith("#")) continue;
            int sep = t.indexOf("=>");
            int sepLen = 2;
            if (sep < 0) {
                sep = t.indexOf('=');
                sepLen = 1;
            }
            if (sep < 0) {
                sep = t.indexOf('\t');
                sepLen = 1;
            }
            if (sep <= 0) continue;
            String s = t.substring(0, sep).trim();
            String d = t.substring(sep + sepLen).trim();
            if (!s.isEmpty() && !d.isEmpty()) {
                list.add(new Entry(s, d));
            }
        }
        // Longest source term first to avoid partial shadowing
        Collections.sort(list, new Comparator<Entry>() {
            @Override
            public int compare(Entry a, Entry b) {
                return Integer.compare(b.src.length(), a.src.length());
            }
        });
        return list;
    }

    private static boolean isAsciiWord(String s) {
        for (int i = 0; i < s.length(); ++i) {
            char c = s.charAt(i);
            boolean ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                      || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == ' ';
            if (!ok) return false;
        }
        return true;
    }

    /**
     * Replace registered source terms with model-safe alphanumeric placeholders before translation.
     */
    public static MaskedText mask(String input, List<Entry> entries) {
        List<String> phs = new ArrayList<>();
        List<String> tgts = new ArrayList<>();
        List<String> srcs = new ArrayList<>();
        if (input == null || input.isEmpty() || entries == null || entries.isEmpty()) {
            return new MaskedText(input == null ? "" : input, phs, tgts, srcs);
        }

        String cur = input;
        int idx = 0;
        for (Entry e : entries) {
            String patStr = Pattern.quote(e.src);
            int flags = 0;
            if (isAsciiWord(e.src)) {
                patStr = "\\b" + patStr + "\\b";
                flags = Pattern.CASE_INSENSITIVE;
            }
            Pattern p = Pattern.compile(patStr, flags);
            Matcher m = p.matcher(cur);
            if (m.find()) {
                String ph = "ZXQ" + idx + "Q";
                cur = m.replaceAll(Matcher.quoteReplacement(ph));
                phs.add(ph);
                tgts.add(e.tgt);
                srcs.add(e.src);
                idx++;
            }
        }
        return new MaskedText(cur, phs, tgts, srcs);
    }

    /**
     * Restore placeholders back to registered target terms in translated text.
     */
    public static String unmask(String translated, MaskedText masked) {
        if (translated == null || translated.isEmpty() || masked == null || masked.placeholders.isEmpty()) {
            return translated == null ? "" : translated;
        }
        String out = translated;
        for (int i = 0; i < masked.placeholders.size(); ++i) {
            String ph = masked.placeholders.get(i);
            String tgt = masked.targets.get(i);
            // Case-insensitive match in case model alters casing of placeholder
            Pattern p = Pattern.compile(Pattern.quote(ph), Pattern.CASE_INSENSITIVE);
            out = p.matcher(out).replaceAll(Matcher.quoteReplacement(tgt));
        }
        return out;
    }
}
