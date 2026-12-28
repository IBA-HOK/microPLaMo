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
    @State private var showModelLicense = false
    @State private var showPdfPicker: Bool = false
    @State private var showPdfModeDialog: Bool = false
    @State private var pdfExportMode: Bool = false
    @State private var showGlossary: Bool = false
    @State private var newSrcTerm: String = ""
    @State private var newTgtTerm: String = ""

    private let langs = [
        ("auto", "Auto detect"), ("en", "English"), ("ja", "日本語"),
        ("zh", "中文"), ("ko", "한국어"), ("fr", "Français"), ("de", "Deutsch")
    ]

    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                HStack(spacing: 8) {
                    Button(engine.isLoaded ? "Reload" : "Get Model") {
                        if engine.isLoaded { engine.loadModel() }
                        else { showModelLicense = true }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(engine.isBusy || engine.isTranslating)

                    Button("PDF") { showPdfModeDialog = true }
                        .buttonStyle(.bordered)
                        .disabled(!engine.isLoaded || engine.isBusy || engine.isTranslating)

                    Button("Glossary (\(engine.glossary.count))") { showGlossary = true }
                        .buttonStyle(.bordered)

                    Spacer()
                }

                Link("Built with PLaMo · Model license", destination: URL(string: "https://github.com/IBA-HOK/microPLaMo/releases/download/model-p3q-v1/PLaMo-Community-LICENSE.txt")!)
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                HStack(spacing: 8) {
                    Picker("Source", selection: $srcLang) {
                        ForEach(langs, id: \.0) { Text($0.1).tag($0.0) }
                    }
                    .pickerStyle(.menu)

                    Image(systemName: "arrow.right")
                        .foregroundStyle(.secondary)

                    Picker("Target", selection: $tgtLang) {
                        ForEach(langs.filter { $0.0 != "auto" }, id: \.0) { Text($0.1).tag($0.0) }
                    }
                    .pickerStyle(.menu)

                    if tgtLang == "ja" {
                        Picker("Style", selection: $formStyle) {
                            Text("Default").tag("")
                            Text("Polite").tag("polite")
                            Text("Plain").tag("plain")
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
                    Button(engine.isTranslating ? "STOP" : "TRANSLATE") {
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

                    Button("Copy") {
                        UIPasteboard.general.string = engine.outputText
                    }
                    .buttonStyle(.bordered)
                    .disabled(engine.outputText.isEmpty)

                    if engine.generatedPdfData != nil {
                        Button("Save PDF") {
                            engine.showPdfExporter = true
                        }
                        .buttonStyle(.bordered)
                    }

                    Spacer()
                }

                // Output area: always freely scrollable even during streaming
                ScrollView {
                    Text(engine.outputText.isEmpty ? "Translation will appear here" : engine.outputText)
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
            .confirmationDialog("Download PLaMo model (~480 MiB). By continuing, you agree to the PLaMo Community License.", isPresented: $showModelLicense, titleVisibility: .visible) {
                Button("Agree and download") { engine.downloadModel() }
                Button("Cancel", role: .cancel) {}
            }
            .confirmationDialog("Choose PDF translation mode", isPresented: $showPdfModeDialog, titleVisibility: .visible) {
                Button("Text only (on screen)") {
                    pdfExportMode = false
                    showPdfPicker = true
                }
                Button("Preserve layout, figures and tables") {
                    pdfExportMode = true
                    showPdfPicker = true
                }
                Button("Cancel", role: .cancel) {}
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
                    engine.statusText = "Translated PDF saved"
                }
            }
            .sheet(isPresented: $showGlossary) {
                NavigationStack {
                    VStack(spacing: 10) {
                        HStack {
                            TextField("Source term", text: $newSrcTerm).textFieldStyle(.roundedBorder)
                            TextField("Translation", text: $newTgtTerm).textFieldStyle(.roundedBorder)
                            Button("Add") {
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
                    .navigationTitle("Custom glossary")
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Close") { showGlossary = false }
                        }
                    }
                }
            }
        }
    }
}
