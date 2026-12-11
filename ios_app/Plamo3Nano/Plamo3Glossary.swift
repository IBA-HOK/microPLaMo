import Foundation

struct GlossaryEntry: Identifiable, Codable, Equatable {
    var id = UUID()
    var source: String
    var target: String
}

struct MaskedText {
    let text: String
    let placeholders: [(token: String, target: String)]
}

enum Plamo3Glossary {
    private static let storageKey = "plamo3_glossary_entries_v1"

    static func load() -> [GlossaryEntry] {
        guard let data = UserDefaults.standard.data(forKey: storageKey),
              let list = try? JSONDecoder().decode([GlossaryEntry].self, from: data) else {
            return []
        }
        return list
    }

    static func save(_ entries: [GlossaryEntry]) {
        if let data = try? JSONEncoder().encode(entries) {
            UserDefaults.standard.set(data, forKey: storageKey)
        }
    }

    static func mask(_ text: String, entries: [GlossaryEntry]) -> MaskedText {
        let valid = entries
            .filter { !$0.source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .sorted { $0.source.count > $1.source.count }
        guard !valid.isEmpty else { return MaskedText(text: text, placeholders: []) }

        var result = text
        var map: [(token: String, target: String)] = []
        var idx = 0
        for e in valid {
            if result.contains(e.source) {
                let token = "ZZTERM\(idx)ZZ"
                idx += 1
                result = result.replacingOccurrences(of: e.source, with: token)
                map.append((token, e.target))
            }
        }
        return MaskedText(text: result, placeholders: map)
    }

    static func unmask(_ text: String, masked: MaskedText) -> String {
        var out = text
        for pair in masked.placeholders {
            out = out.replacingOccurrences(of: pair.token, with: pair.target)
        }
        return out
    }
}
