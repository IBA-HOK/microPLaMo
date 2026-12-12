package dev.plamo3nano;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final int REQ_PICK_MODEL = 1001;
    private static final int REQ_PICK_PDF   = 1002;
    private static final int REQ_SAVE_TXT   = 1003;
    private static final int REQ_SAVE_PDF   = 1004;
    private static final int PDF_CHUNK_CHARS = 900;
    private static final long STREAM_UI_INTERVAL_MS = 100L;
    private static final String HF_BASE =
        "https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/";

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean abortFlag = new AtomicBoolean(false);
    private final AtomicBoolean isTranslating = new AtomicBoolean(false);
    private volatile long modelHandle = 0L;

    private volatile boolean userTouchingOutput = false;
    private volatile boolean autoFollowOutput = true;

    private volatile List<Plamo3Glossary.Entry> glossaryEntries = new ArrayList<>();
    private volatile boolean pdfExportMode = false;
    private volatile List<String> lastTranslatedPdfPages = null;
    private volatile Uri lastPdfSourceUri = null;
    private volatile List<Plamo3PdfExtractor.PdfPageLayout> lastPdfLayouts = null;
    private volatile List<List<String>> lastTranslatedBlockPages = null;
    private File glossaryFile;

    private TextView tvStatus;
    private ProgressBar progressBar;
    private EditText etInput;
    private ScrollView svOutput;
    private TextView tvOutput;
    private TextView tvStats;
    private Spinner spDirection;
    private Spinner spForm;
    private Button btnTranslate;
    private Button btnLoad;
    private Button btnDownload;
    private Button btnPdf;
    private Button btnGlossary;
    private Button btnSave;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        tvStatus = findViewById(R.id.tvStatus);
        progressBar = findViewById(R.id.progressBar);
        etInput = findViewById(R.id.etInput);
        svOutput = findViewById(R.id.svOutput);
        tvOutput = findViewById(R.id.tvOutput);
        tvStats = findViewById(R.id.tvStats);
        spDirection = findViewById(R.id.spDirection);
        spForm = findViewById(R.id.spForm);
        btnTranslate = findViewById(R.id.btnTranslate);
        btnLoad = findViewById(R.id.btnLoad);
        btnDownload = findViewById(R.id.btnDownload);
        btnPdf = findViewById(R.id.btnPdf);
        btnGlossary = findViewById(R.id.btnGlossary);
        btnSave = findViewById(R.id.btnSave);

        glossaryFile = new File(getFilesDir(), "glossary.txt");
        reloadGlossary();

        svOutput.setOnTouchListener(new View.OnTouchListener() {
            @Override
            public boolean onTouch(View v, MotionEvent event) {
                int act = event.getActionMasked();
                if (act == MotionEvent.ACTION_DOWN || act == MotionEvent.ACTION_MOVE) {
                    userTouchingOutput = true;
                    autoFollowOutput = false;
                } else if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
                    userTouchingOutput = false;
                    v.post(new Runnable() {
                        @Override
                        public void run() {
                            autoFollowOutput = isNearBottom();
                        }
                    });
                }
                return false;
            }
        });

        spDirection.setAdapter(new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item,
            new String[]{"EN -> JA", "JA -> EN", "Auto -> JA", "Auto -> EN"}
        ));
        spForm.setAdapter(new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item,
            new String[]{"polite (丁寧語)", "plain (常体)", "default"}
        ));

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

        btnPdf.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (modelHandle == 0L) {
                    tvStatus.setText("先に「自動DL」または「.p3q」でモデルを準備してください");
                    return;
                }
                if (isTranslating.get()) return;
                new AlertDialog.Builder(MainActivity.this)
                    .setTitle("PDF翻訳モードを選択")
                    .setItems(new String[]{
                        "テキスト表示モード（画面表示・テキスト保存）",
                        "レイアウト保持・日本語PDF出力モード（図表そのままPDFを保存）"
                    }, new DialogInterface.OnClickListener() {
                        @Override
                        public void onClick(DialogInterface dialog, int which) {
                            pdfExportMode = (which == 1);
                            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                            intent.addCategory(Intent.CATEGORY_OPENABLE);
                            intent.setType("application/pdf");
                            startActivityForResult(intent, REQ_PICK_PDF);
                        }
                    })
                    .setNegativeButton("キャンセル", null)
                    .show();
            }
        });

        btnGlossary.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showGlossaryDialog();
            }
        });

        btnSave.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                String out = tvOutput.getText().toString();
                if (out.isEmpty()) {
                    tvStatus.setText("保存する翻訳結果がありません");
                    return;
                }
                if (lastTranslatedPdfPages != null && !lastTranslatedPdfPages.isEmpty()) {
                    new AlertDialog.Builder(MainActivity.this)
                        .setTitle("保存形式を選択")
                        .setItems(new String[]{
                            "テキストファイル (.txt)",
                            "翻訳済みPDF (.pdf)"
                        }, new DialogInterface.OnClickListener() {
                            @Override
                            public void onClick(DialogInterface dialog, int which) {
                                if (which == 0) launchSaveTxtPicker();
                                else launchSavePdfPicker();
                            }
                        })
                        .setNegativeButton("キャンセル", null)
                        .show();
                } else {
                    launchSaveTxtPicker();
                }
            }
        });

        File cached = new File(getFilesDir(), "model.p3q");
        if (cached.exists()) {
            loadModelFile(cached.getAbsolutePath());
        }

        btnTranslate.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (isTranslating.get()) {
                    abortFlag.set(true);
                    tvStatus.setText("中断しています...");
                    return;
                }
                final String text = etInput.getText().toString().trim();
                if (modelHandle == 0L) {
                    tvStatus.setText("「自動DL」または「.p3q」でモデルを準備してください");
                    return;
                }
                if (text.isEmpty()) return;

                final String[] params = getSelectedParams();
                startTextTranslation(text, params[0], params[1], params[2]);
            }
        });
    }

    private void reloadGlossary() {
        String raw = Plamo3Glossary.loadRaw(glossaryFile);
        glossaryEntries = Plamo3Glossary.parse(raw);
        updateGlossaryButtonLabel();
    }

    private void updateGlossaryButtonLabel() {
        final int n = glossaryEntries.size();
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                btnGlossary.setText(n > 0 ? ("辞書(" + n + ")") : "辞書");
            }
        });
    }

    private void showGlossaryDialog() {
        final EditText editor = new EditText(this);
        editor.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        editor.setMinLines(8);
        editor.setMaxLines(14);
        editor.setGravity(Gravity.TOP | Gravity.START);
        editor.setHint("1行に1件「原語=訳語」で入力\n例:\nPLaMo=PLaMo\nNothing Phone=Nothing Phone\nECU=電子制御ユニット");
        editor.setText(Plamo3Glossary.loadRaw(glossaryFile));
        editor.setPadding(36, 24, 36, 24);
        editor.setTextSize(14f);

        new AlertDialog.Builder(this)
            .setTitle("カスタム辞書（用語集）")
            .setMessage("通常翻訳・PDF翻訳の両方に自動適用されます（#開始はコメント）")
            .setView(editor)
            .setPositiveButton("保存", new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    String raw = editor.getText().toString();
                    try {
                        Plamo3Glossary.saveRaw(glossaryFile, raw);
                        glossaryEntries = Plamo3Glossary.parse(raw);
                        updateGlossaryButtonLabel();
                        tvStatus.setText(String.format(Locale.US, "辞書を保存しました (%d件)", glossaryEntries.size()));
                    } catch (IOException e) {
                        tvStatus.setText("辞書保存失敗: " + e.getMessage());
                    }
                }
            })
            .setNeutralButton("クリア", new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    try {
                        Plamo3Glossary.saveRaw(glossaryFile, "");
                        glossaryEntries = new ArrayList<>();
                        updateGlossaryButtonLabel();
                        tvStatus.setText("辞書をクリアしました");
                    } catch (IOException e) {
                        tvStatus.setText("辞書クリア失敗: " + e.getMessage());
                    }
                }
            })
            .setNegativeButton("キャンセル", null)
            .show();
    }

    private boolean isNearBottom() {
        if (svOutput == null || svOutput.getChildCount() == 0) return true;
        View child = svOutput.getChildAt(0);
        int diff = child.getBottom() - (svOutput.getHeight() + svOutput.getScrollY());
        return diff <= 120;
    }

    private void appendOutputChunk(final String delta) {
        if (delta == null || delta.isEmpty()) return;
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                boolean shouldFollow = autoFollowOutput && !userTouchingOutput && isNearBottom();
                tvOutput.append(delta);
                if (shouldFollow) {
                    svOutput.post(new Runnable() {
                        @Override
                        public void run() {
                            if (autoFollowOutput && !userTouchingOutput) {
                                View child = svOutput.getChildAt(0);
                                if (child != null) {
                                    int target = Math.max(0, child.getBottom() - svOutput.getHeight());
                                    svOutput.scrollTo(0, target);
                                }
                            }
                        }
                    });
                }
            }
        });
    }

    /**
     * Flush buffered streaming tokens while keeping any incomplete trailing placeholder
     * (e.g. "ZXQ0") buffered until the closing "Q" arrives, so placeholders never flash on screen.
     */
    private void flushPendingWithGlossary(StringBuilder pending, Plamo3Glossary.MaskedText masked, boolean forceAll) {
        if (pending.length() == 0) return;
        String s = pending.toString();
        if (forceAll || masked == null || masked.placeholders.isEmpty()) {
            pending.setLength(0);
            appendOutputChunk(Plamo3Glossary.unmask(s, masked));
            return;
        }
        int safeLen = s.length();
        int scanFrom = Math.max(0, s.length() - 10);
        for (int i = scanFrom; i < s.length(); ++i) {
            char c = s.charAt(i);
            if (c == 'Z' || c == 'z') {
                String tail = s.substring(i);
                // If tail looks like a partial "ZXQ<digits>" without closing 'Q', hold it back
                if (tail.matches("(?i)Z(X(Q(\\d+)?)?)?")) {
                    safeLen = i;
                    break;
                }
            }
        }
        if (safeLen > 0) {
            String ready = s.substring(0, safeLen);
            String remain = s.substring(safeLen);
            pending.setLength(0);
            pending.append(remain);
            appendOutputChunk(Plamo3Glossary.unmask(ready, masked));
        }
    }

    private String[] getSelectedParams() {
        int dirPos = spDirection.getSelectedItemPosition();
        String src = (dirPos == 0) ? "en" : (dirPos == 1 ? "ja" : "");
        String tgt = (dirPos == 0 || dirPos == 2) ? "ja" : "en";
        int formPos = spForm.getSelectedItemPosition();
        String form = "ja".equals(tgt)
            ? (formPos == 0 ? "polite" : (formPos == 1 ? "plain" : ""))
            : "";
        return new String[]{src, tgt, form};
    }

    private void setTranslatingState(final boolean running) {
        isTranslating.set(running);
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                btnDownload.setEnabled(!running);
                btnLoad.setEnabled(!running);
                btnPdf.setEnabled(!running);
                btnGlossary.setEnabled(!running);
                btnSave.setEnabled(!running);
                btnTranslate.setEnabled(true);
                btnTranslate.setText(running ? "STOP (中断)" : "TRANSLATE");
                progressBar.setVisibility(running ? View.VISIBLE : View.GONE);
                if (running) {
                    svOutput.setDescendantFocusability(ViewGroup.FOCUS_BLOCK_DESCENDANTS);
                    tvOutput.setTextIsSelectable(false);
                    autoFollowOutput = true;
                    userTouchingOutput = false;
                } else {
                    int savedScrollY = svOutput.getScrollY();
                    svOutput.setDescendantFocusability(ViewGroup.FOCUS_AFTER_DESCENDANTS);
                    tvOutput.setTextIsSelectable(true);
                    svOutput.scrollTo(0, savedScrollY);
                }
            }
        });
    }

    private void startTextTranslation(final String text, final String src, final String tgt, final String form) {
        abortFlag.set(false);
        setTranslatingState(true);
        tvOutput.setText("");
        svOutput.scrollTo(0, 0);
        tvStats.setText("推論中...");
        progressBar.setIndeterminate(true);

        final List<Plamo3Glossary.Entry> dict = glossaryEntries;

        executor.execute(new Runnable() {
            @Override
            public void run() {
                final Plamo3Glossary.MaskedText masked = Plamo3Glossary.mask(text, dict);
                final StringBuilder pending = new StringBuilder();
                final long[] lastFlush = {0L};
                final String summary = Plamo3Native.nativeTranslate(
                    modelHandle, masked.text, src, tgt, form, 0,
                    new Plamo3Native.TokenCallback() {
                        @Override
                        public boolean onToken(String piece) {
                            pending.append(piece);
                            long now = System.currentTimeMillis();
                            if (now - lastFlush[0] >= STREAM_UI_INTERVAL_MS) {
                                lastFlush[0] = now;
                                flushPendingWithGlossary(pending, masked, false);
                            }
                            return abortFlag.get();
                        }
                    }
                );
                flushPendingWithGlossary(pending, masked, true);
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        progressBar.setIndeterminate(false);
                        String extra = masked.placeholders.isEmpty() ? "" : (" | dict=" + masked.placeholders.size());
                        tvStats.setText(summary + extra);
                    }
                });
                setTranslatingState(false);
            }
        });
    }

    private void launchSaveTxtPicker() {
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("text/plain");
        intent.putExtra(Intent.EXTRA_TITLE, "microplamo_translation.txt");
        startActivityForResult(intent, REQ_SAVE_TXT);
    }

    private void launchSavePdfPicker() {
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("application/pdf");
        intent.putExtra(Intent.EXTRA_TITLE, "MicroPlamo_translated.pdf");
        startActivityForResult(intent, REQ_SAVE_PDF);
    }

    private void startPdfTranslation(final Uri uri, final boolean exportPdf) {
        final String[] params = getSelectedParams();
        final String src = params[0];
        final String tgt = params[1];
        final String form = params[2];
        final List<Plamo3Glossary.Entry> dict = glossaryEntries;

        abortFlag.set(false);
        setTranslatingState(true);
        tvOutput.setText("");
        svOutput.scrollTo(0, 0);
        tvStats.setText("PDF 解析中...");
        updateProgress(0, "PDF からテキストを抽出中...");

        executor.execute(new Runnable() {
            @Override
            public void run() {
                long tStart = System.nanoTime();
                lastPdfSourceUri = null;
                lastPdfLayouts = null;
                lastTranslatedBlockPages = null;
                try {
                    // In PDF export mode, try layout-preserving block extraction first (keeps figures/charts/tables intact)
                    if (exportPdf) {
                        Plamo3PdfExtractor.PdfLayoutResult layoutRes = null;
                        try {
                            layoutRes = Plamo3PdfExtractor.extractLayout(getContentResolver(), uri);
                        } catch (Throwable ignored) {}

                        if (layoutRes != null && layoutRes.pages != null && !layoutRes.pages.isEmpty()) {
                            List<int[]> blockMeta = new ArrayList<>(); // {pageIdx, blockIdx}
                            List<String> blockTexts = new ArrayList<>();
                            for (int p = 0; p < layoutRes.pages.size(); ++p) {
                                Plamo3PdfExtractor.PdfPageLayout pl = layoutRes.pages.get(p);
                                for (int b = 0; b < pl.blocks.size(); ++b) {
                                    List<String> subChunks = Plamo3PdfExtractor.splitIntoChunks(pl.blocks.get(b).text, PDF_CHUNK_CHARS);
                                    for (String sc : subChunks) {
                                        blockMeta.add(new int[]{p, b});
                                        blockTexts.add(sc);
                                    }
                                }
                            }

                            if (!blockTexts.isEmpty()) {
                                final int totalPages = layoutRes.pages.size();
                                final int totalItems = blockTexts.size();
                                final StringBuilder[][] blockBufs = new StringBuilder[totalPages][];
                                final StringBuilder[] pageOutBufs = new StringBuilder[totalPages];
                                for (int p = 0; p < totalPages; ++p) {
                                    pageOutBufs[p] = new StringBuilder();
                                    int nb = layoutRes.pages.get(p).blocks.size();
                                    blockBufs[p] = new StringBuilder[nb];
                                    for (int b = 0; b < nb; ++b) blockBufs[p][b] = new StringBuilder();
                                }

                                int lastPagePrinted = -1;
                                int doneItems = 0;
                                boolean hasAnyOutput = false;
                                int idx = 0;

                                while (idx < totalItems) {
                                    if (abortFlag.get()) break;
                                    int rem = totalItems - idx;
                                    int bsz = Math.min(4, rem);
                                    int pageStart = blockMeta.get(idx)[0] + 1;
                                    int pct = (idx * 100) / totalItems;
                                    updateProgress(pct, String.format(Locale.US,
                                        "レイアウト保持PDF翻訳中(%d並列): Page %d/%d (ブロック %d-%d/%d) [%s]",
                                        bsz, pageStart, totalPages, idx + 1, idx + bsz, totalItems, layoutRes.engineName));

                                    Plamo3Glossary.MaskedText[] maskedArr = new Plamo3Glossary.MaskedText[bsz];
                                    String[] batchInputs = new String[bsz];
                                    for (int bi = 0; bi < bsz; ++bi) {
                                        maskedArr[bi] = Plamo3Glossary.mask(blockTexts.get(idx + bi), dict);
                                        batchInputs[bi] = maskedArr[bi].text;
                                    }

                                    String[] batchRes;
                                    if (bsz >= 2) {
                                        batchRes = Plamo3Native.nativeTranslateBatch(
                                            modelHandle, batchInputs, src, tgt, form, 0);
                                    } else {
                                        final StringBuilder singleBuf = new StringBuilder();
                                        String stat = Plamo3Native.nativeTranslate(
                                            modelHandle, batchInputs[0], src, tgt, form, 0,
                                            new Plamo3Native.TokenCallback() {
                                                @Override
                                                public boolean onToken(String piece) {
                                                    singleBuf.append(piece);
                                                    return abortFlag.get();
                                                }
                                            }
                                        );
                                        batchRes = new String[]{singleBuf.toString(), stat};
                                    }

                                    StringBuilder outBlock = new StringBuilder();
                                    for (int bi = 0; bi < bsz; ++bi) {
                                        int pIdx = blockMeta.get(idx + bi)[0];
                                        int bIdx = blockMeta.get(idx + bi)[1];
                                        int pageNum = pIdx + 1;
                                        if (pageNum != lastPagePrinted) {
                                            if (hasAnyOutput) outBlock.append("\n\n");
                                            if (totalPages > 1) {
                                                outBlock.append("--- Page ").append(pageNum).append(" / ").append(totalPages).append(" ---\n");
                                            }
                                            lastPagePrinted = pageNum;
                                        } else if (hasAnyOutput) {
                                            outBlock.append("\n\n");
                                        }
                                        hasAnyOutput = true;
                                        String rawOut = (batchRes != null && bi < batchRes.length && batchRes[bi] != null) ? batchRes[bi] : "";
                                        String unmasked = Plamo3Glossary.unmask(rawOut, maskedArr[bi]);
                                        if (blockBufs[pIdx][bIdx].length() > 0) blockBufs[pIdx][bIdx].append(" ");
                                        blockBufs[pIdx][bIdx].append(unmasked);
                                        if (pageOutBufs[pIdx].length() > 0) pageOutBufs[pIdx].append("\n\n");
                                        pageOutBufs[pIdx].append(unmasked);
                                        outBlock.append(unmasked);
                                    }
                                    appendOutputChunk(outBlock.toString());
                                    doneItems += bsz;
                                    idx += bsz;

                                    final String curStat = (batchRes != null && batchRes.length > bsz && batchRes[bsz] != null)
                                        ? batchRes[bsz] : "";
                                    runOnUiThread(new Runnable() {
                                        @Override
                                        public void run() {
                                            tvStats.setText(curStat);
                                        }
                                    });
                                }

                                final List<String> compiledPages = new ArrayList<>(totalPages);
                                final List<List<String>> compiledBlocks = new ArrayList<>(totalPages);
                                for (int p = 0; p < totalPages; ++p) {
                                    compiledPages.add(pageOutBufs[p].toString());
                                    List<String> pageTr = new ArrayList<>(blockBufs[p].length);
                                    for (int b = 0; b < blockBufs[p].length; ++b) {
                                        pageTr.add(blockBufs[p][b].toString());
                                    }
                                    compiledBlocks.add(pageTr);
                                }
                                lastTranslatedPdfPages = compiledPages;
                                lastPdfSourceUri = uri;
                                lastPdfLayouts = layoutRes.pages;
                                lastTranslatedBlockPages = compiledBlocks;

                                final double sec = (System.nanoTime() - tStart) / 1e9;
                                final String doneMsg = abortFlag.get()
                                    ? String.format(Locale.US, "PDF翻訳を中断しました (%d/%d ブロック完了, %.1fs)", doneItems, totalItems, sec)
                                    : String.format(Locale.US, "レイアウト保持PDF翻訳完了: %d ページ / %d ブロック (%.1fs) [%s]", totalPages, totalItems, sec, layoutRes.engineName);
                                updateProgress(100, doneMsg);
                                if (!abortFlag.get()) {
                                    runOnUiThread(new Runnable() {
                                        @Override
                                        public void run() {
                                            launchSavePdfPicker();
                                        }
                                    });
                                }
                                return;
                            }
                        }
                    }

                    Plamo3PdfExtractor.PdfResult pdf = Plamo3PdfExtractor.extractPages(getContentResolver(), uri);
                    int totalPages = pdf.pages.size();
                    final StringBuilder[] pageOutBufs = new StringBuilder[totalPages];
                    for (int p = 0; p < totalPages; ++p) pageOutBufs[p] = new StringBuilder();
                    List<int[]> chunkMeta = new ArrayList<>();
                    List<String> chunkTexts = new ArrayList<>();

                    for (int p = 0; p < totalPages; ++p) {
                        List<String> chunks = Plamo3PdfExtractor.splitIntoChunks(pdf.pages.get(p), PDF_CHUNK_CHARS);
                        for (int c = 0; c < chunks.size(); ++c) {
                            chunkMeta.add(new int[]{p + 1, c + 1, chunks.size()});
                            chunkTexts.add(chunks.get(c));
                        }
                    }

                    if (chunkTexts.isEmpty()) {
                        updateProgress(0, "テキストを抽出できませんでした（スキャン画像PDFの可能性があります）");
                        setTranslatingState(false);
                        return;
                    }

                    final int totalChunks = chunkTexts.size();
                    int lastPagePrinted = -1;
                    int doneChunks = 0;
                    boolean hasAnyOutput = false;

                    int idx = 0;
                    while (idx < totalChunks) {
                        if (abortFlag.get()) break;
                        int rem = totalChunks - idx;
                        if (rem >= 2) {
                            int bsz = Math.min(4, rem);
                            int pageStart = chunkMeta.get(idx)[0];
                            int pct = (idx * 100) / totalChunks;
                            updateProgress(pct, String.format(Locale.US,
                                "PDF並列翻訳中(%d並列): Page %d/%d (チャンク %d-%d/%d) [%s]",
                                bsz, pageStart, totalPages, idx + 1, idx + bsz, totalChunks, pdf.engineName));

                            Plamo3Glossary.MaskedText[] maskedArr = new Plamo3Glossary.MaskedText[bsz];
                            String[] batchInputs = new String[bsz];
                            for (int b = 0; b < bsz; ++b) {
                                maskedArr[b] = Plamo3Glossary.mask(chunkTexts.get(idx + b), dict);
                                batchInputs[b] = maskedArr[b].text;
                            }

                            String[] batchRes = Plamo3Native.nativeTranslateBatch(
                                modelHandle, batchInputs, src, tgt, form, 0);

                            StringBuilder outBlock = new StringBuilder();
                            for (int b = 0; b < bsz; ++b) {
                                int pageNum = chunkMeta.get(idx + b)[0];
                                if (pageNum != lastPagePrinted) {
                                    if (hasAnyOutput) outBlock.append("\n\n");
                                    if (totalPages > 1) {
                                        outBlock.append("--- Page ").append(pageNum).append(" / ").append(totalPages).append(" ---\n");
                                    }
                                    lastPagePrinted = pageNum;
                                } else if (hasAnyOutput) {
                                    outBlock.append("\n\n");
                                }
                                hasAnyOutput = true;
                                String rawOut = (batchRes != null && b < batchRes.length && batchRes[b] != null) ? batchRes[b] : "";
                                String unmasked = Plamo3Glossary.unmask(rawOut, maskedArr[b]);
                                if (pageOutBufs[pageNum - 1].length() > 0) pageOutBufs[pageNum - 1].append("\n\n");
                                pageOutBufs[pageNum - 1].append(unmasked);
                                outBlock.append(unmasked);
                            }
                            appendOutputChunk(outBlock.toString());
                            doneChunks += bsz;
                            idx += bsz;

                            final String curStat = (batchRes != null && batchRes.length > bsz && batchRes[bsz] != null)
                                ? batchRes[bsz] : "";
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    tvStats.setText(curStat);
                                }
                            });
                        } else {
                            int pageNum = chunkMeta.get(idx)[0];
                            int pct = (idx * 100) / totalChunks;
                            updateProgress(pct, String.format(Locale.US,
                                "PDF翻訳中: Page %d/%d (チャンク %d/%d) [%s]",
                                pageNum, totalPages, idx + 1, totalChunks, pdf.engineName));

                            StringBuilder headerBuf = new StringBuilder();
                            if (pageNum != lastPagePrinted) {
                                if (hasAnyOutput) headerBuf.append("\n\n");
                                if (totalPages > 1) {
                                    headerBuf.append("--- Page ").append(pageNum).append(" / ").append(totalPages).append(" ---\n");
                                }
                                lastPagePrinted = pageNum;
                            } else if (hasAnyOutput) {
                                headerBuf.append("\n\n");
                            }
                            if (headerBuf.length() > 0) {
                                appendOutputChunk(headerBuf.toString());
                            }
                            hasAnyOutput = true;

                            final Plamo3Glossary.MaskedText masked = Plamo3Glossary.mask(chunkTexts.get(idx), dict);
                            final StringBuilder pending = new StringBuilder();
                            final long[] lastFlush = {0L};
                            final String curStat = Plamo3Native.nativeTranslate(
                                modelHandle, masked.text, src, tgt, form, 0,
                                new Plamo3Native.TokenCallback() {
                                    @Override
                                    public boolean onToken(String piece) {
                                        pending.append(piece);
                                        long now = System.currentTimeMillis();
                                        if (now - lastFlush[0] >= STREAM_UI_INTERVAL_MS) {
                                            lastFlush[0] = now;
                                            flushPendingWithGlossary(pending, masked, false);
                                        }
                                        return abortFlag.get();
                                    }
                                }
                            );
                            final String singleText = pending.toString();
                            flushPendingWithGlossary(pending, masked, true);
                            if (pageOutBufs[pageNum - 1].length() > 0) pageOutBufs[pageNum - 1].append("\n\n");
                            pageOutBufs[pageNum - 1].append(Plamo3Glossary.unmask(singleText, masked));
                            doneChunks++;
                            idx++;
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    tvStats.setText(curStat);
                                }
                            });
                        }
                    }

                    final List<String> compiledPages = new ArrayList<>(totalPages);
                    for (int p = 0; p < totalPages; ++p) compiledPages.add(pageOutBufs[p].toString());
                    lastTranslatedPdfPages = compiledPages;

                    final double sec = (System.nanoTime() - tStart) / 1e9;
                    final String doneMsg = abortFlag.get()
                        ? String.format(Locale.US, "PDF翻訳を中断しました (%d/%d チャンク完了, %.1fs)", doneChunks, totalChunks, sec)
                        : String.format(Locale.US, "PDF翻訳完了: %d ページ / %d チャンク (%.1fs) [%s]", totalPages, totalChunks, sec, pdf.engineName);
                    updateProgress(100, doneMsg);
                    if (exportPdf && !abortFlag.get()) {
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                launchSavePdfPicker();
                            }
                        });
                    }
                } catch (final Exception e) {
                    updateProgress(0, "PDF読み込み失敗: " + e.getMessage());
                } finally {
                    setTranslatingState(false);
                }
            }
        });
    }

    private void saveTranslatedPdfToUri(final Uri uri) {
        final List<String> pages = lastTranslatedPdfPages;
        final Uri srcUri = lastPdfSourceUri;
        final List<Plamo3PdfExtractor.PdfPageLayout> layouts = lastPdfLayouts;
        final List<List<String>> blockPages = lastTranslatedBlockPages;
        if ((pages == null || pages.isEmpty()) && (layouts == null || layouts.isEmpty())) return;
        executor.execute(new Runnable() {
            @Override
            public void run() {
                try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                    if (os == null) throw new IOException("Cannot open PDF output stream");
                    boolean usedLayout = false;
                    if (srcUri != null && layouts != null && blockPages != null) {
                        usedLayout = Plamo3PdfExtractor.writeLayoutPreservingPdf(
                            getContentResolver(), srcUri, layouts, blockPages, os
                        );
                    }
                    if (!usedLayout) {
                        Plamo3PdfExtractor.writeTranslatedPdf(pages, os);
                    }
                    final String savedMsg = usedLayout
                        ? "レイアウト保持・日本語PDFを保存しました"
                        : "翻訳済みPDFを保存しました";
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText(savedMsg);
                        }
                    });
                } catch (final Exception e) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("PDF保存失敗: " + e.getMessage());
                        }
                    });
                }
            }
        });
    }

    private void saveOutputToUri(final Uri uri) {
        final String content = tvOutput.getText().toString();
        executor.execute(new Runnable() {
            @Override
            public void run() {
                try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                    if (os == null) throw new IOException("Cannot open output stream");
                    os.write(content.getBytes(StandardCharsets.UTF_8));
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("翻訳結果を保存しました");
                        }
                    });
                } catch (final Exception e) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("保存失敗: " + e.getMessage());
                        }
                    });
                }
            }
        });
    }

    private void setBusy(final boolean busy) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                btnDownload.setEnabled(!busy);
                btnLoad.setEnabled(!busy);
                btnPdf.setEnabled(!busy);
                btnGlossary.setEnabled(!busy);
                btnSave.setEnabled(!busy);
                btnTranslate.setEnabled(!busy);
                progressBar.setVisibility(busy ? View.VISIBLE : View.GONE);
            }
        });
    }

    private void updateProgress(final int pct, final String msg) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                progressBar.setIndeterminate(false);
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
            conn.setRequestProperty("User-Agent", "MicroPlamo-Android/1.8");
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
        File tmp = new File(outFile.getAbsolutePath() + ".part");
        long readSum = 0;
        long lastUiMs = 0;
        try (InputStream ins = conn.getInputStream();
             FileOutputStream outs = new FileOutputStream(tmp)) {
            byte[] buf = new byte[256 * 1024];
            int n;
            while ((n = ins.read(buf)) > 0) {
                outs.write(buf, 0, n);
                readSum += n;
                long now = System.currentTimeMillis();
                if (now - lastUiMs > 250) {
                    lastUiMs = now;
                    int pct = total > 0 ? pctBase + (int)((readSum * pctSpan) / total) : pctBase;
                    String msg = total > 0
                        ? String.format(Locale.US, "%s DL中: %.1f / %.1f MB", label, readSum / 1048576.0, total / 1048576.0)
                        : String.format(Locale.US, "%s DL中: %.1f MB", label, readSum / 1048576.0);
                    updateProgress(pct, msg);
                }
            }
        } finally {
            conn.disconnect();
        }
        if (outFile.exists()) outFile.delete();
        if (!tmp.renameTo(outFile)) throw new IOException("Rename failed for " + label);
    }

    private void startAutoDownloadAndConvert() {
        setBusy(true);
        updateProgress(0, "Hugging Face へ接続中...");
        executor.execute(new Runnable() {
            @Override
            public void run() {
                File dir = getFilesDir();
                File cfgFile = new File(dir, "config.json");
                File tokFile = new File(dir, "tokenizer.jsonl");
                File sfFile  = new File(dir, "model.safetensors.tmp");
                File p3qFile = new File(dir, "model.p3q");
                try {
                    if (modelHandle != 0L) {
                        Plamo3Native.nativeClose(modelHandle);
                        modelHandle = 0L;
                    }
                    downloadFile(HF_BASE + "config.json", cfgFile, 0, 2, "config.json");
                    downloadFile(HF_BASE + "tokenizer.jsonl", tokFile, 2, 3, "tokenizer.jsonl");
                    downloadFile(HF_BASE + "model.safetensors", sfFile, 5, 70, "model.safetensors");

                    updateProgress(75, "端末内で Q4_0 (.p3q) へ量子化変換中...");
                    int rc = Plamo3Native.nativeConvertSafetensors(
                        sfFile.getAbsolutePath(),
                        tokFile.getAbsolutePath(),
                        cfgFile.getAbsolutePath(),
                        p3qFile.getAbsolutePath(),
                        new Plamo3Native.ProgressCallback() {
                            @Override
                            public void onProgress(int pct, String msg) {
                                updateProgress(75 + (pct * 25) / 100, msg);
                            }
                        }
                    );
                    if (rc != 0) throw new IOException("Convert failed (rc=" + rc + ")");

                    sfFile.delete();
                    tokFile.delete();
                    cfgFile.delete();

                    setBusy(false);
                    loadModelFile(p3qFile.getAbsolutePath());
                } catch (final Exception e) {
                    sfFile.delete();
                    tokFile.delete();
                    cfgFile.delete();
                    setBusy(false);
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            tvStatus.setText("自動DL失敗: " + e.getMessage());
                        }
                    });
                }
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        if (requestCode == REQ_PICK_MODEL) {
            copyAndLoadModel(data.getData());
        } else if (requestCode == REQ_PICK_PDF) {
            startPdfTranslation(data.getData(), pdfExportMode);
        } else if (requestCode == REQ_SAVE_TXT) {
            saveOutputToUri(data.getData());
        } else if (requestCode == REQ_SAVE_PDF) {
            saveTranslatedPdfToUri(data.getData());
        }
    }

    private void copyAndLoadModel(final Uri uri) {
        tvStatus.setText("モデルをアプリ領域にコピー中...");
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
                        btnPdf.setEnabled(true);
                        btnGlossary.setEnabled(true);
                        if (h != 0L) {
                            tvStatus.setText(String.format(Locale.US,
                                "準備完了 (%.1f ms, 4 threads / Big+Mid)", dtMs));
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
