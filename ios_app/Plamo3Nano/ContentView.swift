import SwiftUI
import UniformTypeIdentifiers

struct TranslatedPdfDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.pdf] }
    var data: Data
    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws {
        self.data = configuration.file.regularFileContents ?? Data()
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }
}

struct ContentView: View {
    @StateObject private var engine = Plamo3Engine()
    @State private var inputText: String = ""
    @State private var srcLang: String = "en"
    @State private var tgtLang: String = "ja"
    @State private var formStyle: String = ""
    @State private var showPdfPicker: Bool = false
    @State private var showPdfModeDialog: Bool = false
    @State private var pdfExportMode: Bool = false
    @State private var showGlossary: Bool = false
    @State private var newSrcTerm: String = ""
    @State private var newTgtTerm: String = ""

    private let langs = [
        ("auto", "自動判定"), ("en", "English"), ("ja", "日本語"),
        ("zh", "中文"), ("ko", "한국어"), ("fr", "Français"), ("de", "Deutsch")
    ]

    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                HStack(spacing: 8) {
                    Button(engine.isLoaded ? "再読込" : "モデルDL&変換") {
                        if engine.isLoaded { engine.loadModel() }
                        else { engine.downloadAndConvertModel() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(engine.isBusy || engine.isTranslating)

                    Button("PDF翻訳") { showPdfModeDialog = true }
                        .buttonStyle(.bordered)
                        .disabled(!engine.isLoaded || engine.isBusy || engine.isTranslating)

                    Button("辞書(\(engine.glossary.count))") { showGlossary = true }
                        .buttonStyle(.bordered)

                    Spacer()
                }

                HStack(spacing: 8) {
                    Picker("元言語", selection: $srcLang) {
                        ForEach(langs, id: \.0) { Text($0.1).tag($0.0) }
                    }
                    .pickerStyle(.menu)

                    Image(systemName: "arrow.right")
                        .foregroundStyle(.secondary)

                    Picker("翻訳先", selection: $tgtLang) {
                        ForEach(langs.filter { $0.0 != "auto" }, id: \.0) { Text($0.1).tag($0.0) }
                    }
                    .pickerStyle(.menu)

                    if tgtLang == "ja" {
                        Picker("文体", selection: $formStyle) {
                            Text("標準").tag("")
                            Text("丁寧").tag("polite")
                            Text("常体").tag("plain")
                        }
                        .pickerStyle(.menu)
                    }
                    Spacer()
                }

                if engine.isBusy || engine.isTranslating {
                    ProgressView(value: engine.progress > 0 ? engine.progress : nil)
                }

                Text(engine.statusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .lineLimit(2)

                TextEditor(text: $inputText)
                    .frame(minHeight: 110, maxHeight: 160)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.3)))

                HStack {
                    Button(engine.isTranslating ? "STOP (中断)" : "TRANSLATE") {
                        if engine.isTranslating {
                            engine.stop()
                        } else {
                            let s = srcLang == "auto" ? "" : srcLang
                            engine.translate(text: inputText, srcLang: s, tgtLang: tgtLang, form: formStyle)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(engine.isTranslating ? .red : .accentColor)
                    .disabled(!engine.isLoaded && !engine.isTranslating)

                    Button("コピー") {
                        UIPasteboard.general.string = engine.outputText
                    }
                    .buttonStyle(.bordered)
                    .disabled(engine.outputText.isEmpty)

                    if engine.generatedPdfData != nil {
                        Button("PDF保存") {
                            engine.showPdfExporter = true
                        }
                        .buttonStyle(.bordered)
                    }

                    Spacer()
                }

                // Output area: always freely scrollable even during streaming
                ScrollView {
                    Text(engine.outputText.isEmpty ? "翻訳結果がここに表示されます" : engine.outputText)
                        .foregroundStyle(engine.outputText.isEmpty ? .secondary : .primary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                        .padding(10)
                }
                .frame(maxHeight: .infinity)
                .background(Color(UIColor.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 8))

                if !engine.statsText.isEmpty {
                    Text(engine.statsText)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding()
            .navigationTitle("MicroPlamo")
            .navigationBarTitleDisplayMode(.inline)
            .confirmationDialog("PDF翻訳モードを選択", isPresented: $showPdfModeDialog, titleVisibility: .visible) {
                Button("テキスト表示モード（画面表示）") {
                    pdfExportMode = false
                    showPdfPicker = true
                }
                Button("レイアウト保持・日本語PDF出力（図表そのまま）") {
                    pdfExportMode = true
                    showPdfPicker = true
                }
                Button("キャンセル", role: .cancel) {}
            }
            .fileImporter(
                isPresented: $showPdfPicker,
                allowedContentTypes: [.pdf],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    let s = srcLang == "auto" ? "" : srcLang
                    engine.translatePdf(url: url, srcLang: s, tgtLang: tgtLang, form: formStyle, exportPdf: pdfExportMode)
                }
            }
            .fileExporter(
                isPresented: $engine.showPdfExporter,
                document: TranslatedPdfDocument(data: engine.generatedPdfData ?? Data()),
                contentType: .pdf,
                defaultFilename: "MicroPlamo_translated.pdf"
            ) { result in
                if case .success = result {
                    engine.statusText = "翻訳済みPDFを保存しました"
                }
            }
            .sheet(isPresented: $showGlossary) {
                NavigationStack {
                    VStack(spacing: 10) {
                        HStack {
                            TextField("原文語句", text: $newSrcTerm).textFieldStyle(.roundedBorder)
                            TextField("訳語", text: $newTgtTerm).textFieldStyle(.roundedBorder)
                            Button("追加") {
                                guard !newSrcTerm.isEmpty else { return }
                                engine.glossary.append(GlossaryEntry(source: newSrcTerm, target: newTgtTerm))
                                engine.saveGlossary()
                                newSrcTerm = ""
                                newTgtTerm = ""
                            }
                            .buttonStyle(.borderedProminent)
                        }
                        .padding(.horizontal)

                        List {
                            ForEach(engine.glossary) { item in
                                HStack {
                                    Text(item.source).bold()
                                    Image(systemName: "arrow.right").foregroundStyle(.secondary)
                                    Text(item.target)
                                }
                            }
                            .onDelete { idxs in
                                engine.glossary.remove(atOffsets: idxs)
                                engine.saveGlossary()
                            }
                        }
                    }
                    .navigationTitle("カスタム用語集")
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("閉じる") { showGlossary = false }
                        }
                    }
                }
            }
        }
    }
}
