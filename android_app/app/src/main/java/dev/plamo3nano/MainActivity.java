package dev.plamo3nano;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ProgressBar;
import android.widget.Spinner;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final int REQ_PICK_MODEL = 1001;
    private static final String MODEL_BASE =
        "https://github.com/IBA-HOK/microPLaMo/releases/download/model-p3q-v1/";
    private static final String MODEL_ASSET = "PLaMo-3-Translate-0.8B-q4-full.p3q";
    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;

    // All 53 official PLaMo 3 Translate languages + ja-easy (Easy Japanese).
    // Frequently used languages are pinned at the top, followed by the rest alphabetically by code.
    private static final String[][] LANGS = new String[][]{
        {"ja",      "日本語"},
        {"en",      "English"},
        {"ja-easy", "やさしい日本語"},
        {"zh-hans", "简体中文"},
        {"zh-hant", "繁體中文"},
        {"ko",      "한국어"},
        {"fr",      "Français"},
        {"de",      "Deutsch"},
        {"es",      "Español"},
        {"it",      "Italiano"},
        {"ru",      "Русский"},
        {"ar",      "العربية"},
        {"id",      "Bahasa Indonesia"},
        {"th",      "ไทย"},
        {"vi",      "Tiếng Việt"},
        {"nl",      "Nederlands"},
        {"az",      "Azərbaycanca"},
        {"be",      "Беларуская"},
        {"bg",      "Български"},
        {"bn",      "বাংলা"},
        {"ca",      "Català"},
        {"ceb",     "Cebuano"},
        {"et",      "Eesti"},
        {"eu",      "Euskara"},
        {"fa",      "فارسی"},
        {"gu",      "ગુજરાતી"},
        {"he",      "עברית"},
        {"hi",      "हिन्दी"},
        {"hr",      "Hrvatski"},
        {"hu",      "Magyar"},
        {"hy",      "Հայերեն"},
        {"jv",      "Basa Jawa"},
        {"ka",      "ქართული"},
        {"kk",      "Қазақша"},
        {"km",      "ខ្មែរ"},
        {"lt",      "Lietuvių"},
        {"lv",      "Latviešu"},
        {"ml",      "മലയാളം"},
        {"mr",      "मराठी"},
        {"ms",      "Bahasa Melayu"},
        {"my",      "မြန်မာဘာသာ"},
        {"ne",      "नेपाली"},
        {"pa",      "ਪੰਜਾਬੀ"},
        {"pl",      "Polski"},
        {"si",      "සිංහල"},
        {"sk",      "Slovenčina"},
        {"sl",      "Slovenščina"},
        {"sr",      "Српски"},
        {"sw",      "Kiswahili"},
        {"ta",      "தமிழ்"},
        {"te",      "తెలుగు"},
        {"tl",      "Tagalog"},
        {"ur",      "اردو"},
        {"uz",      "Oʻzbekcha"}
    };

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean abortFlag = new AtomicBoolean(false);
    private volatile long modelHandle = 0L;

    private TextView tvStatus;
    private ProgressBar progressBar;
    private EditText etInput;
    private TextView tvOutput;
    private TextView tvStats;
    private Spinner spSource;
    private Spinner spTarget;
    private Spinner spForm;
    private Button btnSwap;
    private Button btnTranslate;
    private Button btnLoad;
    private Button btnDownload;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        tvStatus = findViewById(R.id.tvStatus);
        progressBar = findViewById(R.id.progressBar);
        etInput = findViewById(R.id.etInput);
        tvOutput = findViewById(R.id.tvOutput);
        tvStats = findViewById(R.id.tvStats);
        spSource = findViewById(R.id.spSource);
        spTarget = findViewById(R.id.spTarget);
        spForm = findViewById(R.id.spForm);
        btnSwap = findViewById(R.id.btnSwap);
        btnTranslate = findViewById(R.id.btnTranslate);
        btnLoad = findViewById(R.id.btnLoad);
        btnDownload = findViewById(R.id.btnDownload);
        findViewById(R.id.modelLicense).setOnClickListener(v -> openModelLicense());

        String[] srcLabels = new String[LANGS.length + 1];
        srcLabels[0] = "Auto detect";
        String[] tgtLabels = new String[LANGS.length];
        for (int i = 0; i < LANGS.length; ++i) {
            srcLabels[i + 1] = LANGS[i][1];
            tgtLabels[i] = LANGS[i][1];
        }

        spSource.setAdapter(new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item, srcLabels
        ));
        spTarget.setAdapter(new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item, tgtLabels
        ));
        spForm.setAdapter(new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item,
            new String[]{"Polite", "Plain", "Default"}
        ));

        // Default: Auto -> Japanese
        spSource.setSelection(0);
        spTarget.setSelection(0);

        spTarget.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int pos, long id) {
                boolean isJa = "ja".equals(LANGS[pos][0]);
                spForm.setEnabled(isJa);
                spForm.setAlpha(isJa ? 1.0f : 0.45f);
            }
            @Override
            public void onNothingSelected(AdapterView<?> parent) {}
        });

        btnSwap.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                int srcPos = spSource.getSelectedItemPosition();
                int tgtPos = spTarget.getSelectedItemPosition();
                if (srcPos == 0) {
                    // Auto -> Tgt becomes Tgt -> (EN if Tgt==JA else JA)
                    spSource.setSelection(tgtPos + 1);
                    spTarget.setSelection("ja".equals(LANGS[tgtPos][0]) ? 1 : 0);
                } else {
                    spSource.setSelection(tgtPos + 1);
                    spTarget.setSelection(srcPos - 1);
                }
            }
        });

        btnDownload.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                new AlertDialog.Builder(MainActivity.this)
                    .setTitle("Download PLaMo model")
                    .setMessage("Download the pre-quantized model (about 480 MiB). By continuing, you agree to the PLaMo Community License.")
                    .setNeutralButton("Read license", (dialog, which) -> openModelLicense())
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Agree and download", (dialog, which) -> startModelDownload())
                    .show();
            }
        });

        btnLoad.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                startActivityForResult(intent, REQ_PICK_MODEL);
            }
        });

        File cached = new File(getFilesDir(), "model.p3q");
        if (cached.exists()) {
            loadModelFile(cached.getAbsolutePath());
        }

        btnTranslate.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                final String text = etInput.getText().toString().trim();
                if (modelHandle == 0L) {
                    tvStatus.setText("Download a model or select a .p3q file first");
                    return;
                }
                if (text.isEmpty()) return;

                final int srcPos = spSource.getSelectedItemPosition();
                final int tgtPos = spTarget.getSelectedItemPosition();
                final String src = (srcPos == 0) ? "" : LANGS[srcPos - 1][0];
                final String tgt = LANGS[tgtPos][0];
                final int formPos = spForm.getSelectedItemPosition();
                final String form = "ja".equals(tgt)
                    ? (formPos == 0 ? "polite" : (formPos == 1 ? "plain" : ""))
                    : "";

                abortFlag.set(false);
                btnTranslate.setEnabled(false);
                tvOutput.setText("");
                tvStats.setText("Translating (" + (srcPos == 0 ? "Auto detect" : LANGS[srcPos - 1][1]) + " -> " + LANGS[tgtPos][1] + ")...");

                executor.execute(new Runnable() {
                    @Override
                    public void run() {
                        final StringBuilder sb = new StringBuilder();
                        final String summary = Plamo3Native.nativeTranslate(
                            modelHandle, text, src, tgt, form, 0,
                            new Plamo3Native.TokenCallback() {
                                @Override
                                public boolean onToken(String piece) {
                                    sb.append(piece);
                                    final String snap = sb.toString();
                                    runOnUiThread(new Runnable() {
                                        @Override
                                        public void run() {
                                            tvOutput.setText(snap);
                                        }
                                    });
                                    return abortFlag.get();
                                }
                            }
                        );
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                tvStats.setText(summary);
                                btnTranslate.setEnabled(true);
                            }
                        });
                    }
                });
            }
        });
    }

    private void setBusy(final boolean busy) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                btnDownload.setEnabled(!busy);
                btnLoad.setEnabled(!busy);
                btnTranslate.setEnabled(!busy);
                progressBar.setVisibility(busy ? View.VISIBLE : View.GONE);
            }
        });
    }

    private void updateProgress(final int pct, final String msg) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                progressBar.setProgress(pct);
                tvStatus.setText(msg);
            }
        });
    }

    private void downloadFile(String urlStr, File outFile, int pctBase, int pctSpan, String label) throws IOException {
        URL url = new URL(urlStr);
        HttpURLConnection conn = null;
        for (int hops = 0; hops < 8; ++hops) {
            conn = (HttpURLConnection) url.openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(30000);
            conn.setRequestProperty("User-Agent", "Plamo3Nano-Android/1.4");
            int code = conn.getResponseCode();
            if (code == HttpURLConnection.HTTP_MOVED_PERM ||
                code == HttpURLConnection.HTTP_MOVED_TEMP ||
                code == HttpURLConnection.HTTP_SEE_OTHER ||
                code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null) throw new IOException("Redirect without Location");
                url = new URL(url, loc);
                if (!"https".equals(url.getProtocol())) throw new IOException("Insecure redirect");
                conn = null;
                continue;
            }
            break;
        }
        if (conn == null) throw new IOException("Connection failed");
        int code = conn.getResponseCode();
        if (code < 200 || code >= 300) {
            conn.disconnect();
            throw new IOException("HTTP " + code + " for " + label);
        }
        long total = conn.getContentLengthLong();
        try (InputStream in = conn.getInputStream();
             FileOutputStream out = new FileOutputStream(outFile)) {
            byte[] buf = new byte[256 * 1024];
            long readSum = 0;
            long lastUi = 0;
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                readSum += n;
                long now = System.currentTimeMillis();
                if (now - lastUi >= 250) {
                    lastUi = now;
                    int p = total > 0 ? (int) (pctBase + (readSum * pctSpan) / total) : pctBase;
                    String msg = total > 0
                        ? String.format(Locale.US, "DL %s: %.1f / %.1f MB (%d%%)",
                            label, readSum / 1048576.0, total / 1048576.0, (int) (readSum * 100 / total))
                        : String.format(Locale.US, "DL %s: %.1f MB", label, readSum / 1048576.0);
                    updateProgress(p, msg);
                }
            }
            if (total >= 0 && readSum != total) throw new IOException("Incomplete download");
        } finally {
            conn.disconnect();
        }
    }

    private void openModelLicense() {
        Intent license = new Intent(Intent.ACTION_VIEW, Uri.parse(MODEL_BASE + "PLaMo-Community-LICENSE.txt"));
        try { startActivity(license); } catch (android.content.ActivityNotFoundException ignored) { }
    }

    private static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = Files.newInputStream(file.toPath())) {
            byte[] buf = new byte[256 * 1024];
            int n;
            while ((n = in.read(buf)) != -1) digest.update(buf, 0, n);
        }
        StringBuilder hex = new StringBuilder(64);
        for (byte b : digest.digest()) hex.append(String.format(Locale.US, "%02x", b & 0xff));
        return hex.toString();
    }

    private void startModelDownload() {
        setBusy(true);
        updateProgress(0, "Downloading pre-quantized PLaMo model...");
        executor.execute(() -> {
            File out = new File(getFilesDir(), "model.p3q");
            File tmp = new File(getFilesDir(), "model.p3q.download");
            File checksum = new File(getCacheDir(), "model.p3q.sha256");
            try {
                if (getFilesDir().getUsableSpace() < 520 * MIB) {
                    throw new IOException("At least 520 MiB of free storage is required");
                }
                downloadFile(MODEL_BASE + MODEL_ASSET + ".sha256", checksum, 0, 1, "checksum");
                String expected = new String(Files.readAllBytes(checksum.toPath()),
                    StandardCharsets.US_ASCII).trim().split("\\s+")[0];
                if (!expected.matches("[a-fA-F0-9]{64}")) throw new IOException("Invalid model checksum");
                downloadFile(MODEL_BASE + MODEL_ASSET, tmp, 1, 96, "PLaMo Q4 model");
                updateProgress(98, "Verifying model SHA-256...");
                if (!expected.equalsIgnoreCase(sha256(tmp))) throw new IOException("Model checksum mismatch");
                // Same directory, atomic replacement keeps a previously installed model intact on failure.
                Files.move(tmp.toPath(), out.toPath(), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
                updateProgress(100, "Model ready. Loading...");
                loadModelFile(out.getAbsolutePath());
            } catch (Exception e) {
                setBusy(false);
                runOnUiThread(() -> tvStatus.setText("Model download failed: " + e.getMessage()));
            } finally {
                tmp.delete();
                checksum.delete();
            }
        });
    }

    // Select a context budget on each model load using device RAM and current pressure.
    private int chooseMaxContext() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return 1024;
        ActivityManager.MemoryInfo mem = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mem);
        if (am.isLowRamDevice() || mem.lowMemory || mem.totalMem <= 4 * GIB ||
            mem.availMem < 1 * GIB) return 1024;
        if (mem.totalMem <= 6 * GIB || mem.availMem < 2 * GIB) return 2048;
        return 4096;
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_MODEL && resultCode == RESULT_OK && data != null) {
            final Uri uri = data.getData();
            if (uri != null) {
                copyAndLoad(uri);
            }
        }
    }

    private void copyAndLoad(final Uri uri) {
        tvStatus.setText("Copying model...");
        btnLoad.setEnabled(false);
        executor.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    File dst = new File(getFilesDir(), "model.p3q");
                    try (InputStream ins = getContentResolver().openInputStream(uri);
                         FileOutputStream outs = new FileOutputStream(dst)) {
                        byte[] buf = new byte[1024 * 1024];
                        int n;
                        while ((n = ins.read(buf)) > 0) {
                            outs.write(buf, 0, n);
                        }
                    }
                    loadModelFile(dst.getAbsolutePath());
                } catch (final Exception e) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("Load failed: " + e.getMessage());
                            btnLoad.setEnabled(true);
                        }
                    });
                }
            }
        });
    }

    private void loadModelFile(final String path) {
        executor.execute(new Runnable() {
            @Override
            public void run() {
                if (modelHandle != 0L) {
                    Plamo3Native.nativeClose(modelHandle);
                    modelHandle = 0L;
                }
                long t0 = System.nanoTime();
                final int maxCtx = chooseMaxContext();
                final long h = Plamo3Native.nativeOpen(path, maxCtx, 4);
                final double dtMs = (System.nanoTime() - t0) / 1e6;
                modelHandle = h;
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        btnLoad.setEnabled(true);
                        btnDownload.setEnabled(true);
                        btnTranslate.setEnabled(true);
                        progressBar.setVisibility(View.GONE);
                        if (h != 0L) {
                            tvStatus.setText(String.format(Locale.US,
                                "Ready (%.1f ms, ctx=%d, %s, 4 threads)", dtMs, maxCtx, Plamo3Native.nativeCpuKernel()));
                        } else {
                            tvStatus.setText("Failed to load model (check .p3q format)");
                        }
                    }
                });
            }
        });
    }

    @Override
    protected void onDestroy() {
        abortFlag.set(true);
        if (modelHandle != 0L) {
            Plamo3Native.nativeClose(modelHandle);
            modelHandle = 0L;
        }
        executor.shutdownNow();
        super.onDestroy();
    }
}
