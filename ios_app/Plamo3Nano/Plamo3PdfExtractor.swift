import Foundation
import PDFKit
import UIKit
import CoreText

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

    static func generateTranslatedPdf(pages: [String]) -> Data {
        let pageRect = CGRect(x: 0, y: 0, width: 595, height: 842) // A4 pt
        let marginX: CGFloat = 42
        let marginTop: CGFloat = 48
        let marginBottom: CGFloat = 42
        let textRect = CGRect(
            x: marginX,
            y: marginTop,
            width: pageRect.width - marginX * 2,
            height: pageRect.height - marginTop - marginBottom
        )

        let renderer = UIGraphicsPDFRenderer(bounds: pageRect)
        return renderer.pdfData { ctx in
            let bodyStyle = NSMutableParagraphStyle()
            bodyStyle.lineSpacing = 4
            bodyStyle.paragraphSpacing = 6
            let bodyAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 10.5),
                .foregroundColor: UIColor(white: 0.1, alpha: 1.0),
                .paragraphStyle: bodyStyle
            ]
            let headerAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 8.5),
                .foregroundColor: UIColor(white: 0.45, alpha: 1.0)
            ]

            let totalOrig = max(1, pages.count)
            for (origIdx, rawPage) in pages.enumerated() {
                let text = rawPage.trimmingCharacters(in: .whitespacesAndNewlines)
                let attrStr = NSAttributedString(string: text.isEmpty ? "(空ページ)" : text, attributes: bodyAttrs)
                let framesetter = CTFramesetterCreateWithAttributedString(attrStr)

                var startIdx = 0
                var subIdx = 0
                let totalLen = attrStr.length

                repeat {
                    ctx.beginPage()
                    let hdr = totalOrig > 1
                        ? "MicroPlamo Translated PDF  |  Page \(origIdx + 1) / \(totalOrig)" + (subIdx > 0 ? " (cont.)" : "")
                        : "MicroPlamo Translated PDF"
                    (hdr as NSString).draw(at: CGPoint(x: marginX, y: 20), withAttributes: headerAttrs)

                    let path = CGMutablePath()
                    path.addRect(CGRect(x: textRect.minX, y: marginBottom, width: textRect.width, height: textRect.height))
                    let frame = CTFramesetterCreateFrame(framesetter, CFRangeMake(startIdx, 0), path, nil)
                    let visibleRange = CTFrameGetVisibleStringRange(frame)

                    let cg = ctx.cgContext
                    cg.saveGState()
                    cg.textMatrix = .identity
                    cg.translateBy(x: 0, y: pageRect.height)
                    cg.scaleBy(x: 1.0, y: -1.0)
                    CTFrameDraw(frame, cg)
                    cg.restoreGState()

                    if visibleRange.length <= 0 { break }
                    startIdx += visibleRange.length
                    subIdx += 1
                } while startIdx < totalLen
            }
        }
    }
}
