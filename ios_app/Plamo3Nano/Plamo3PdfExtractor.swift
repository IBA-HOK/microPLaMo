import Foundation
import PDFKit
import UIKit
import CoreText

struct PdfExtractResult {
    let pages: [String]
    let engineName: String
}

struct PdfTextBlock {
    let text: String
    let lineRects: [CGRect]   // PDF page coordinates (bottom-left origin, points)
    let unionRect: CGRect     // Bounding box covering all lines in this block
}

struct PdfPageLayout {
    let pageIndex: Int
    let mediaBox: CGRect
    let blocks: [PdfTextBlock]
}

struct PdfLayoutResult {
    let pages: [PdfPageLayout]
    let engineName: String
}

enum Plamo3PdfExtractor {
    static func extractPages(from url: URL) throws -> PdfExtractResult {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        guard let doc = PDFDocument(url: url) else {
            throw NSError(domain: "Plamo3Pdf", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Could not open PDF"])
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

    /// Extract per-page text blocks with exact PDF bounding boxes so figures, charts,
    /// photos, and tables remain untouched when overlaying translated Japanese text.
    static func extractLayout(from url: URL) throws -> PdfLayoutResult {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        guard let doc = PDFDocument(url: url) else {
            throw NSError(domain: "Plamo3Pdf", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Could not open PDF"])
        }

        var pageLayouts: [PdfPageLayout] = []
        for i in 0..<doc.pageCount {
            guard let page = doc.page(at: i) else { continue }
            let mediaBox = page.bounds(for: .mediaBox)
            var rawLines: [(text: String, rect: CGRect)] = []
            if let fullSel = page.selection(for: mediaBox) {
                for lineSel in fullSel.selectionsByLine() {
                    guard let s = lineSel.string?
                        .replacingOccurrences(of: "\r\n", with: " ")
                        .replacingOccurrences(of: "\n", with: " ")
                        .trimmingCharacters(in: .whitespacesAndNewlines),
                          !s.isEmpty else { continue }
                    let r = lineSel.bounds(for: page)
                    if r.width > 1.0 && r.height > 1.0 {
                        rawLines.append((s, r))
                    }
                }
            }
            let blocks = mergeLinesIntoBlocks(rawLines)
            pageLayouts.append(PdfPageLayout(pageIndex: i, mediaBox: mediaBox, blocks: blocks))
        }
        return PdfLayoutResult(pages: pageLayouts, engineName: "Apple PDFKit Layout")
    }

    private static func mergeLinesIntoBlocks(_ lines: [(text: String, rect: CGRect)]) -> [PdfTextBlock] {
        guard !lines.isEmpty else { return [] }
        var blocks: [PdfTextBlock] = []

        var curTexts: [String] = [lines[0].text]
        var curRects: [CGRect] = [lines[0].rect]
        var curUnion: CGRect = lines[0].rect
        var curCharLen: Int = lines[0].text.count

        func flushCurrent() {
            let joined = joinParagraphLines(curTexts)
            if !joined.isEmpty {
                blocks.append(PdfTextBlock(text: joined, lineRects: curRects, unionRect: curUnion))
            }
        }

        for idx in 1..<lines.count {
            let prev = lines[idx - 1].rect
            let cur = lines[idx].rect
            let curTxt = lines[idx].text

            // In PDF coordinates, Y increases upward: line below has smaller Y.
            let vGap = prev.minY - cur.maxY
            let maxLineH = max(prev.height, cur.height)
            let minLineH = max(1.0, min(prev.height, cur.height))
            let sameVerticalFlow = (vGap >= -maxLineH * 0.45) && (vGap <= maxLineH * 0.90)
            let similarHeight = (maxLineH / minLineH) <= 1.45

            let overlapX = min(prev.maxX, cur.maxX) - max(prev.minX, cur.minX)
            let minW = max(1.0, min(prev.width, cur.width))
            let alignedColumn = (abs(cur.minX - prev.minX) <= max(28.0, maxLineH * 2.5))
                || (overlapX > minW * 0.35)

            if sameVerticalFlow && similarHeight && alignedColumn && (curCharLen + curTxt.count + 1 <= 800) {
                curTexts.append(curTxt)
                curRects.append(cur)
                curUnion = curUnion.union(cur)
                curCharLen += curTxt.count + 1
            } else {
                flushCurrent()
                curTexts = [curTxt]
                curRects = [cur]
                curUnion = cur
                curCharLen = curTxt.count
            }
        }
        flushCurrent()
        return blocks
    }

    private static func joinParagraphLines(_ lines: [String]) -> String {
        var out = ""
        for ln in lines {
            let t = ln.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.isEmpty { continue }
            if out.isEmpty {
                out = t
            } else if out.hasSuffix("-"), let first = t.first, first.isASCII && first.isLowercase {
                out.removeLast()
                out += t
            } else if let last = out.last, let first = t.first, last.isASCII && first.isASCII {
                out += " " + t
            } else {
                out += t
            }
        }
        return out
    }

    /// Generate a vector-preserving translated PDF: draws each original page verbatim
    /// (keeping all figures, charts, photos, and tables crisp), masks only original text line rects,
    /// and overlays auto-fitted Japanese text inside each block's bounding box via CoreText.
    static func generateLayoutPreservingPdf(
        srcURL: URL,
        layouts: [PdfPageLayout],
        translatedBlocks: [[String]]
    ) -> Data? {
        let accessed = srcURL.startAccessingSecurityScopedResource()
        defer { if accessed { srcURL.stopAccessingSecurityScopedResource() } }

        guard let srcDoc = PDFDocument(url: srcURL) else { return nil }
        let pageCount = min(srcDoc.pageCount, layouts.count)
        guard pageCount > 0 else { return nil }

        let outData = NSMutableData()
        guard let consumer = CGDataConsumer(data: outData as CFMutableData),
              let cg = CGContext(consumer: consumer, mediaBox: nil, nil) else {
            return nil
        }

        let textColor = UIColor(white: 0.08, alpha: 1.0)
        let whiteColor = UIColor.white.cgColor

        for pIdx in 0..<pageCount {
            guard let srcPage = srcDoc.page(at: pIdx) else { continue }
            var mediaBox = srcPage.bounds(for: .mediaBox)
            cg.beginPage(mediaBox: &mediaBox)
            cg.saveGState()

            if mediaBox.origin.x != 0 || mediaBox.origin.y != 0 {
                cg.translateBy(x: -mediaBox.origin.x, y: -mediaBox.origin.y)
            }

            // 1. Draw original PDF page in full vector quality (figures/charts/tables intact)
            srcPage.draw(with: .mediaBox, to: cg)

            // 2. Mask original text lines and draw auto-fitted translated Japanese text
            let layout = layouts[pIdx]
            let trList = pIdx < translatedBlocks.count ? translatedBlocks[pIdx] : []
            let nb = min(layout.blocks.count, trList.count)

            for bIdx in 0..<nb {
                let blk = layout.blocks[bIdx]
                let jp = trList[bIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                if jp.isEmpty { continue }

                cg.setFillColor(whiteColor)
                for lr in blk.lineRects {
                    cg.fill(lr.insetBy(dx: -1.0, dy: -0.8))
                }

                let box = blk.unionRect.insetBy(dx: -0.5, dy: -0.5)
                let boxW = max(24.0, box.width)
                let boxH = max(10.0, box.height)
                let maxFs: CGFloat = (blk.lineRects.count == 1)
                    ? min(18.0, max(6.5, boxH * 0.78))
                    : min(11.5, max(6.5, boxH * 0.72))

                var chosenFramesetter: CTFramesetter? = nil
                var fs = maxFs
                while fs >= 4.5 {
                    let paraStyle = NSMutableParagraphStyle()
                    paraStyle.lineSpacing = 0.8
                    paraStyle.lineBreakMode = .byWordWrapping
                    let attrs: [NSAttributedString.Key: Any] = [
                        .font: UIFont.systemFont(ofSize: fs),
                        .foregroundColor: textColor,
                        .paragraphStyle: paraStyle
                    ]
                    let attrStr = NSAttributedString(string: jp, attributes: attrs)
                    let setter = CTFramesetterCreateWithAttributedString(attrStr)
                    let fit = CTFramesetterSuggestFrameSizeWithConstraints(
                        setter,
                        CFRangeMake(0, attrStr.length),
                        nil,
                        CGSize(width: boxW, height: .greatestFiniteMagnitude),
                        nil
                    )
                    chosenFramesetter = setter
                    if fit.height <= boxH + 2.0 {
                        break
                    }
                    fs -= 0.75
                }

                if let setter = chosenFramesetter {
                    cg.saveGState()
                    cg.clip(to: CGRect(x: box.minX - 1.0, y: box.minY - 2.0, width: boxW + 2.0, height: boxH + 3.0))
                    cg.textMatrix = .identity
                    let path = CGMutablePath()
                    path.addRect(CGRect(x: box.minX, y: box.minY - 2.0, width: boxW, height: boxH + 2.0))
                    let frame = CTFramesetterCreateFrame(setter, CFRangeMake(0, 0), path, nil)
                    CTFrameDraw(frame, cg)
                    cg.restoreGState()
                }
            }

            cg.restoreGState()
            cg.endPage()
        }

        cg.closePDF()
        return outData as Data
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
                let attrStr = NSAttributedString(string: text.isEmpty ? "(Empty page)" : text, attributes: bodyAttrs)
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
