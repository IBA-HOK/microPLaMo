import Foundation
import PDFKit

struct PdfExtractResult {
    let pages: [String]
    let engineName: String
}

enum Plamo3PdfExtractor {
    static func extractPages(from url: URL) throws -> PdfExtractResult {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        guard let doc = PDFDocument(url: url) else {
            throw NSError(domain: "Plamo3Pdf", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "PDFを開けませんでした"])
        }
        var pages: [String] = []
        for i in 0..<doc.pageCount {
            if let page = doc.page(at: i), let txt = page.string {
                let cleaned = txt
                    .replacingOccurrences(of: "\r\n", with: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleaned.isEmpty {
                    pages.append(cleaned)
                }
            }
        }
        return PdfExtractResult(pages: pages, engineName: "Apple PDFKit")
    }

    static func splitIntoChunks(_ text: String, maxChars: Int = 500) -> [String] {
        let paragraphs = text.components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        var chunks: [String] = []
        var cur = ""
        for p in paragraphs {
            if cur.isEmpty {
                cur = p
            } else if cur.count + p.count + 2 <= maxChars {
                cur += "\n\n" + p
            } else {
                chunks.append(cur)
                cur = p
            }
            while cur.count > maxChars {
                let idx = cur.index(cur.startIndex, offsetBy: maxChars)
                chunks.append(String(cur[..<idx]))
                cur = String(cur[idx...]).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        if !cur.isEmpty { chunks.append(cur) }
        return chunks
    }
}
