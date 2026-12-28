package dev.plamo3nano;

import android.app.Activity;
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
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final int REQ_PICK_MODEL = 1001;
    private static final String HF_BASE =
        "https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/";

    // All 53 official PLaMo 3 Translate languages + ja-easy (Easy Japanese).
    // Frequently used languages are pinned at the top, followed by the rest alphabetically by code.
    private static final String[][] LANGS = new String[][]{
        {"ja",      "日本語 (ja)"},
        {"en",      "英語 / English (en)"},
        {"ja-easy", "やさしい日本語 (ja-easy)"},
        {"zh-hans", "中国語・簡体 (zh-hans)"},
        {"zh-hant", "中国語・繁体 (zh-hant)"},
        {"ko",      "韓国語 / 한국어 (ko)"},
        {"fr",      "フランス語 / Français (fr)"},
        {"de",      "ドイツ語 / Deutsch (de)"},
        {"es",      "スペイン語 / Español (es)"},
        {"it",      "イタリア語 / Italiano (it)"},
        {"ru",      "ロシア語 / Русский (ru)"},
        {"ar",      "アラビア語 / العربية (ar)"},
        {"id",      "インドネシア語 (id)"},
        {"th",      "タイ語 / ไทย (th)"},
        {"vi",      "ベトナム語 / Tiếng Việt (vi)"},
        {"nl",      "オランダ語 / Nederlands (nl)"},
        {"az",      "アゼルバイジャン語 (az)"},
        {"be",      "ベラルーシ語 (be)"},
        {"bg",      "ブルガリア語 (bg)"},
        {"bn",      "ベンガル語 (bn)"},
        {"ca",      "カタルーニャ語 (ca)"},
        {"ceb",     "セブアノ語 (ceb)"},
        {"et",      "エストニア語 (et)"},
        {"eu",      "バスク語 (eu)"},
        {"fa",      "ペルシア語 (fa)"},
        {"gu",      "グジャラート語 (gu)"},
        {"he",      "ヘブライ語 (he)"},
        {"hi",      "ヒンディー語 (hi)"},
        {"hr",      "クロアチア語 (hr)"},
        {"hu",      "ハンガリー語 (hu)"},
        {"hy",      "アルメニア語 (hy)"},
        {"jv",      "ジャワ語 (jv)"},
        {"ka",      "ジョージア語 (ka)"},
        {"kk",      "カザフ語 (kk)"},
        {"km",      "クメール語 (km)"},
        {"lt",      "リトアニア語 (lt)"},
        {"lv",      "ラトビア語 (lv)"},
        {"ml",      "マラヤーラム語 (ml)"},
        {"mr",      "マラーティー語 (mr)"},
        {"ms",      "マレー語 (ms)"},
        {"my",      "ビルマ語 (my)"},
        {"ne",      "ネパール語 (ne)"},
        {"pa",      "パンジャーブ語 (pa)"},
        {"pl",      "ポーランド語 (pl)"},
        {"si",      "シンハラ語 (si)"},
        {"sk",      "スロバキア語 (sk)"},
        {"sl",      "スロベニア語 (sl)"},
        {"sr",      "セルビア語 (sr)"},
        {"sw",      "スワヒリ語 (sw)"},
        {"ta",      "タミル語 (ta)"},
        {"te",      "テルグ語 (te)"},
        {"tl",      "タガログ語 (tl)"},
        {"ur",      "ウルドゥー語 (ur)"},
        {"uz",      "ウズベク語 (uz)"}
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

        String[] srcLabels = new String[LANGS.length + 1];
        srcLabels[0] = "Auto (自動判定)";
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
            new String[]{"polite (丁寧語)", "plain (常体)", "default"}
        ));

        // Default: Auto -> 日本語 (ja)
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
                startAutoDownloadAndConvert();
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
                    tvStatus.setText("「自動DL」または「.p3q」でモデルを準備してください");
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
                tvStats.setText("推論中 (" + (src.isEmpty() ? "auto" : src) + " -> " + tgt + ")...");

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
        } finally {
            conn.disconnect();
        }
    }

    private void startAutoDownloadAndConvert() {
        setBusy(true);
        updateProgress(0, "Hugging Face からモデルを取得中...");
        executor.execute(new Runnable() {
            @Override
            public void run() {
                File tmpDir = new File(getCacheDir(), "hf_dl");
                tmpDir.mkdirs();
                File fCfg = new File(tmpDir, "config.json");
                File fTok = new File(tmpDir, "tokenizer.jsonl");
                File fSf  = new File(tmpDir, "model.safetensors");
                File fOut = new File(getFilesDir(), "model.p3q");
                File fTmpOut = new File(getFilesDir(), "model.p3q.tmp");
                try {
                    downloadFile(HF_BASE + "config.json", fCfg, 0, 2, "config.json");
                    downloadFile(HF_BASE + "tokenizer.jsonl", fTok, 2, 3, "tokenizer.jsonl");
                    downloadFile(HF_BASE + "model.safetensors", fSf, 5, 55, "model.safetensors");

                    updateProgress(60, "端末内で Q4_0 量子化変換中...");
                    int rc = Plamo3Native.nativeConvertSafetensors(
                        fSf.getAbsolutePath(),
                        fTok.getAbsolutePath(),
                        fCfg.getAbsolutePath(),
                        fTmpOut.getAbsolutePath(),
                        new Plamo3Native.ProgressCallback() {
                            @Override
                            public void onProgress(int pct, String message) {
                                int mapped = 60 + (pct * 38) / 100;
                                updateProgress(mapped, "変換中 (" + pct + "%): " + message);
                            }
                        }
                    );
                    if (rc != 0) {
                        throw new IOException("変換エラー (code=" + rc + ")");
                    }
                    if (fOut.exists()) fOut.delete();
                    if (!fTmpOut.renameTo(fOut)) {
                        throw new IOException("model.p3q の保存に失敗");
                    }
                    fSf.delete();
                    fTok.delete();
                    fCfg.delete();

                    updateProgress(100, "変換完了・モデル読み込み中...");
                    setBusy(false);
                    loadModelFile(fOut.getAbsolutePath());
                } catch (final Exception e) {
                    fTmpOut.delete();
                    setBusy(false);
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("自動DL/変換失敗: " + e.getMessage());
                        }
                    });
                }
            }
        });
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
        tvStatus.setText("モデルをコピー中...");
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
                            tvStatus.setText("読み込み失敗: " + e.getMessage());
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
                final long h = Plamo3Native.nativeOpen(path, 4096, 4);
                final double dtMs = (System.nanoTime() - t0) / 1e6;
                modelHandle = h;
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        btnLoad.setEnabled(true);
                        btnDownload.setEnabled(true);
                        if (h != 0L) {
                            tvStatus.setText(String.format(Locale.US,
                                "準備完了 (%.1f ms, 53言語対応, 4 threads)", dtMs));
                        } else {
                            tvStatus.setText("モデル読み込み失敗 (.p3q 形式を確認)");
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
