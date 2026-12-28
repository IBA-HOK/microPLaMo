import Foundation
import Combine

private final class StreamCallbackBox {
    let onPiece: (String) -> Bool
    init(_ onPiece: @escaping (String) -> Bool) { self.onPiece = onPiece }
}

private final class ProgressCallbackBox {
    let onProgress: (Int, String) -> Void
    init(_ onProgress: @escaping (Int, String) -> Void) { self.onProgress = onProgress }
}

private let cTokenCallback: Plamo3TokenCb = { piecePtr, ud in
    guard let piecePtr = piecePtr, let ud = ud else { return 0 }
    let box = Unmanaged<StreamCallbackBox>.fromOpaque(ud).takeUnretainedValue()
    let str = String(cString: piecePtr)
    return box.onPiece(str) ? 1 : 0
}

private let cProgressCallback: Plamo3ProgressCb = { pct, msgPtr, ud in
    guard let ud = ud else { return }
    let box = Unmanaged<ProgressCallbackBox>.fromOpaque(ud).takeUnretainedValue()
    let msg = msgPtr != nil ? String(cString: msgPtr!) : ""
    box.onProgress(Int(pct), msg)
}

@MainActor
final class Plamo3Engine: ObservableObject {
    @Published var outputText: String = ""
    @Published var statusText: String = "Model not loaded"
    @Published var statsText: String = ""
    @Published var deviceProfile: String = ""
    @Published var isLoaded: Bool = false
    @Published var isTranslating: Bool = false
    @Published var isBusy: Bool = false
    @Published var progress: Double = 0.0
    @Published var glossary: [GlossaryEntry] = Plamo3Glossary.load()
    @Published var generatedPdfData: Data? = nil
    @Published var showPdfExporter: Bool = false

    private var ctx: OpaquePointer?
    private let worker = DispatchQueue(label: "dev.plamo3nano.inference", qos: .userInteractive)
    private var abortFlag = false

    private static let hfBase = "https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/"

    var modelFileURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("plamo3_translate_0.8b_q4r4.p3q")
    }

    init() {
        // v1.4 uses the portable engine with four inference threads.
        deviceProfile = "iPhone / 4 threads"
        if FileManager.default.fileExists(atPath: modelFileURL.path) {
            loadModel()
        }
    }

    deinit {
        if let c = ctx { plamo3_close(c) }
    }

    func saveGlossary() {
        Plamo3Glossary.save(glossary)
    }

    func loadModel() {
        let path = modelFileURL.path
        guard FileManager.default.fileExists(atPath: path) else {
            statusText = "Model not found. Tap Get Model."
            return
        }
        isBusy = true
        statusText = "Loading model..."
        worker.async { [weak self] in
            let handle = plamo3_open(path, 2048, 4)
            let prof = "iPhone / 4 threads"
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                if let old = self.ctx { plamo3_close(old) }
                self.ctx = handle
                self.isLoaded = (handle != nil)
                self.isBusy = false
                self.deviceProfile = prof
                self.statusText = self.isLoaded ? "Ready (\(prof))" : "Failed to load model"
            }
        }
    }

    func downloadAndConvertModel() {
        guard !isBusy else { return }
        isBusy = true
        progress = 0.0
        statusText = "Downloading model from Hugging Face..."

        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let sfURL  = docs.appendingPathComponent("model.safetensors")
        let tokURL = docs.appendingPathComponent("tokenizer.jsonl")
        let cfgURL = docs.appendingPathComponent("config.json")
        let outURL = modelFileURL

        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                try await Self.download(from: Self.hfBase + "config.json", to: cfgURL)
                await MainActor.run { self?.progress = 0.05; self?.statusText = "Downloading tokenizer.jsonl..." }
                try await Self.download(from: Self.hfBase + "tokenizer.jsonl", to: tokURL)
                await MainActor.run { self?.progress = 0.15; self?.statusText = "Downloading model.safetensors (approx. 1.6 GB)..." }
                try await Self.download(from: Self.hfBase + "model.safetensors", to: sfURL)
                await MainActor.run { self?.progress = 0.65; self?.statusText = "Converting to Q4_0_R4 on device..." }

                let pbox = ProgressCallbackBox { pct, msg in
                    Task { @MainActor [weak self] in
                        self?.progress = 0.65 + 0.35 * (Double(pct) / 100.0)
                        self?.statusText = "Converting \(pct)%: \(msg)"
                    }
                }
                let rc = plamo3_convert_safetensors(
                    sfURL.path, tokURL.path, cfgURL.path, outURL.path,
                    cProgressCallback, Unmanaged.passUnretained(pbox).toOpaque()
                )
                try? FileManager.default.removeItem(at: sfURL)
                try? FileManager.default.removeItem(at: tokURL)
                try? FileManager.default.removeItem(at: cfgURL)

                await MainActor.run { [weak self] in
                    self?.isBusy = false
                    if rc == 0 {
                        self?.progress = 1.0
                        self?.loadModel()
                    } else {
                        self?.statusText = "Conversion failed (code=\(rc))"
                    }
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isBusy = false
                    self?.statusText = "Download failed: \(error.localizedDescription)"
                }
            }
        }
    }

    private static func download(from urlStr: String, to dst: URL) async throws {
        guard let url = URL(string: urlStr) else { throw URLError(.badURL) }
        let (tmp, resp) = try await URLSession.shared.download(from: url)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            throw NSError(domain: "Plamo3DL", code: http.statusCode,
                          userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode)"])
        }
        try? FileManager.default.removeItem(at: dst)
        try FileManager.default.moveItem(at: tmp, to: dst)
    }

    func stop() {
        abortFlag = true
    }

    func translate(text: String, srcLang: String, tgtLang: String, form: String) {
        guard let handle = ctx, !text.isEmpty else { return }
        abortFlag = false
        isTranslating = true
        outputText = ""
        statsText = "Translating..."

        let masked = Plamo3Glossary.mask(text, entries: glossary)
        worker.async { [weak self] in
            var pending = ""
            var lastFlush = Date.timeIntervalSinceReferenceDate
            let box = StreamCallbackBox { piece in
                pending += piece
                let now = Date.timeIntervalSinceReferenceDate
                if now - lastFlush >= 0.04 {
                    lastFlush = now
                    let chunk = Plamo3Glossary.unmask(pending, masked: masked)
                    pending = ""
                    Task { @MainActor [weak self] in self?.outputText += chunk }
                }
                return self?.abortFlag ?? true
            }
            var st = Plamo3Stats()
            _ = plamo3_translate(
                handle, masked.text, srcLang, tgtLang, form, 0,
                cTokenCallback, Unmanaged.passUnretained(box).toOpaque(),
                nil, 0, &st
            )
            if !pending.isEmpty {
                let tail = Plamo3Glossary.unmask(pending, masked: masked)
                Task { @MainActor [weak self] in self?.outputText += tail }
            }
            let summary = String(
                format: "prompt=%d tok (%.0fms) | gen=%d tok (%.0fms, %.1f tok/s)",
                st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec
            )
            Task { @MainActor [weak self] in
                self?.statsText = summary
                self?.isTranslating = false
            }
        }
    }

    // v1.4 has a single-input API. Translate each chunk sequentially on
    // the existing inference queue so the same context is never used concurrently.
    private static func translateBatchRaw(
        handle: OpaquePointer,
        inputs: [String],
        srcLang: String,
        tgtLang: String,
        form: String,
        dict: [GlossaryEntry]
    ) throws -> (outputs: [String], stats: Plamo3Stats) {
        var outputs: [String] = []
        var total = Plamo3Stats()
        for input in inputs {
            let masked = Plamo3Glossary.mask(input, entries: dict)
            var buffer = [CChar](repeating: 0, count: 65536)
            var st = Plamo3Stats()
            let rc = buffer.withUnsafeMutableBufferPointer { out in
                plamo3_translate(
                    handle, masked.text, srcLang, tgtLang, form, 0,
                    nil, nil, out.baseAddress, out.count, &st
                )
            }
            guard rc >= 0 else {
                throw NSError(domain: "Plamo3Translate", code: Int(rc),
                              userInfo: [NSLocalizedDescriptionKey: "Translation failed (code=\(rc))"])
            }
            let raw = buffer.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            outputs.append(Plamo3Glossary.unmask(raw, masked: masked))
            total.prompt_tokens += st.prompt_tokens
            total.gen_tokens += st.gen_tokens
            total.prefill_ms += st.prefill_ms
            total.decode_ms += st.decode_ms
            total.model_bytes = st.model_bytes
            total.kv_cache_bytes = st.kv_cache_bytes
        }
        total.tok_per_sec = total.decode_ms > 0 ? Double(total.gen_tokens) * 1000.0 / total.decode_ms : 0
        return (outputs, total)
    }

    func translatePdf(url: URL, srcLang: String, tgtLang: String, form: String, exportPdf: Bool = false) {
        guard let handle = ctx else { return }
        abortFlag = false
        isTranslating = true
        outputText = ""
        generatedPdfData = nil
        showPdfExporter = false
        progress = 0.0
        statusText = "Reading PDF..."
        let dict = glossary

        worker.async { [weak self] in
            do {
                let t0 = Date.timeIntervalSinceReferenceDate

                // Layout-preserving PDF export mode: keep all original figures/charts/tables intact
                if exportPdf,
                   let layoutRes = try? Plamo3PdfExtractor.extractLayout(from: url) {
                    var blockMeta: [(pageIdx: Int, blockIdx: Int, text: String)] = []
                    for (pIdx, pl) in layoutRes.pages.enumerated() {
                        for (bIdx, blk) in pl.blocks.enumerated() {
                            blockMeta.append((pIdx, bIdx, blk.text))
                        }
                    }

                    if !blockMeta.isEmpty {
                        let totalPages = layoutRes.pages.count
                        let totalBlocks = blockMeta.count
                        var translatedBlocks: [[String]] = layoutRes.pages.map {
                            Array(repeating: "", count: $0.blocks.count)
                        }
                        var pageBufs = Array(repeating: "", count: totalPages)
                        var idx = 0
                        var lastPage = -1
                        var hasAny = false

                        while idx < totalBlocks {
                            if self?.abortFlag == true { break }
                            let bsz = min(4, totalBlocks - idx)
                            let curIdx = idx
                            let curPage = blockMeta[idx].pageIdx + 1
                            Task { @MainActor [weak self] in
                                self?.progress = Double(curIdx) / Double(totalBlocks)
                                self?.statusText = "Translating layout-preserving PDF (\(bsz) chunks per group): Page \(curPage)/\(totalPages) (blocks \(curIdx + 1)-\(curIdx + bsz)/\(totalBlocks))"
                            }

                            let batchIn = (0..<bsz).map { blockMeta[idx + $0].text }
                            let (outs, st) = try Self.translateBatchRaw(
                                handle: handle, inputs: batchIn,
                                srcLang: srcLang, tgtLang: tgtLang, form: form, dict: dict
                            )

                            var disp = ""
                            for b in 0..<bsz {
                                let m = blockMeta[idx + b]
                                let jp = outs[b]
                                translatedBlocks[m.pageIdx][m.blockIdx] = jp
                                if !pageBufs[m.pageIdx].isEmpty { pageBufs[m.pageIdx] += "\n\n" }
                                pageBufs[m.pageIdx] += jp

                                let pg = m.pageIdx + 1
                                if pg != lastPage {
                                    if hasAny { disp += "\n\n" }
                                    if totalPages > 1 { disp += "--- Page \(pg) / \(totalPages) ---\n" }
                                    lastPage = pg
                                } else if hasAny {
                                    disp += "\n\n"
                                }
                                hasAny = true
                                disp += jp
                            }

                            let statStr = String(
                                format: "layout-sequential=%d | prompt=%d tok (%.0fms) | gen=%d tok (%.0fms, %.1f tok/s)",
                                bsz, st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec
                            )
                            let dispCopy = disp
                            Task { @MainActor [weak self] in
                                self?.outputText += dispCopy
                                self?.statsText = statStr
                            }
                            idx += bsz
                        }

                        let sec = Date.timeIntervalSinceReferenceDate - t0
                        let aborted = (self?.abortFlag == true)
                        var pdfOutData: Data? = nil
                        var usedLayout = false
                        if !aborted {
                            if let laid = Plamo3PdfExtractor.generateLayoutPreservingPdf(
                                srcURL: url, layouts: layoutRes.pages, translatedBlocks: translatedBlocks
                            ) {
                                pdfOutData = laid
                                usedLayout = true
                            } else {
                                pdfOutData = Plamo3PdfExtractor.generateTranslatedPdf(pages: pageBufs)
                            }
                        }

                        let modeLabel = usedLayout ? "Layout-preserving PDF complete" : "PDF translation complete"
                        Task { @MainActor [weak self] in
                            self?.progress = 1.0
                            self?.generatedPdfData = pdfOutData
                            self?.statusText = String(format: "%@: %d pages / %d blocks (%.1fs)", modeLabel, totalPages, totalBlocks, sec)
                            self?.isTranslating = false
                            if pdfOutData != nil {
                                self?.showPdfExporter = true
                            }
                        }
                        return
                    }
                }

                // Standard text-display mode (or fallback if layout extraction found no blocks)
                let pdf = try Plamo3PdfExtractor.extractPages(from: url)
                var meta: [(page: Int, text: String)] = []
                for (pi, pageTxt) in pdf.pages.enumerated() {
                    for ch in Plamo3PdfExtractor.splitIntoChunks(pageTxt) {
                        meta.append((pi + 1, ch))
                    }
                }
                guard !meta.isEmpty else {
                    Task { @MainActor [weak self] in
                        self?.statusText = "No extractable text (possibly a scanned PDF)"
                        self?.isTranslating = false
                    }
                    return
                }

                let total = meta.count
                var idx = 0
                var pageBufs = Array(repeating: "", count: pdf.pages.count)
                var lastPage = -1
                var hasAny = false

                while idx < total {
                    if self?.abortFlag == true { break }
                    let bsz = min(4, total - idx)
                    let curIdx = idx
                    let curPage = meta[idx].page
                    Task { @MainActor [weak self] in
                        self?.progress = Double(curIdx) / Double(total)
                        self?.statusText = "Translating PDF (\(bsz) chunks per group): Page \(curPage)/\(pdf.pages.count) (\(curIdx + 1)-\(curIdx + bsz)/\(total))"
                    }

                    let batchIn = (0..<bsz).map { meta[idx + $0].text }
                    let (outs, st) = try Self.translateBatchRaw(
                        handle: handle, inputs: batchIn,
                        srcLang: srcLang, tgtLang: tgtLang, form: form, dict: dict
                    )

                    var block = ""
                    for b in 0..<bsz {
                        let pg = meta[idx + b].page
                        if pg != lastPage {
                            if hasAny { block += "\n\n" }
                            if pdf.pages.count > 1 { block += "--- Page \(pg) / \(pdf.pages.count) ---\n" }
                            lastPage = pg
                        } else if hasAny {
                            block += "\n\n"
                        }
                        hasAny = true
                        let unmasked = outs[b]
                        if !pageBufs[pg - 1].isEmpty { pageBufs[pg - 1] += "\n\n" }
                        pageBufs[pg - 1] += unmasked
                        block += unmasked
                    }
                    let statStr = String(
                        format: "sequential=%d | prompt=%d tok (%.0fms) | gen=%d tok (%.0fms, %.1f tok/s)",
                        bsz, st.prompt_tokens, st.prefill_ms, st.gen_tokens, st.decode_ms, st.tok_per_sec
                    )
                    let blockCopy = block
                    Task { @MainActor [weak self] in
                        self?.outputText += blockCopy
                        self?.statsText = statStr
                    }
                    idx += bsz
                }

                let sec = Date.timeIntervalSinceReferenceDate - t0
                let aborted = (self?.abortFlag == true)
                let pdfOutData = aborted ? nil : Plamo3PdfExtractor.generateTranslatedPdf(pages: pageBufs)
                Task { @MainActor [weak self] in
                    self?.progress = 1.0
                    self?.generatedPdfData = pdfOutData
                    self?.statusText = String(format: "PDF translation complete: %d pages / %d chunks (%.1fs)", pdf.pages.count, total, sec)
                    self?.isTranslating = false
                    if exportPdf && pdfOutData != nil {
                        self?.showPdfExporter = true
                    }
                }
            } catch {
                Task { @MainActor [weak self] in
                    self?.statusText = "PDF error: \(error.localizedDescription)"
                    self?.isTranslating = false
                }
            }
        }
    }
}
