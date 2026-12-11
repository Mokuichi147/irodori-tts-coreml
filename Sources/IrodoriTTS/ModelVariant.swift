import Foundation

/// Model storage variants. Both use the same synthesis and reference APIs.
public enum ModelVariant: String, CaseIterable, Identifiable, Codable, Sendable {
    case standard
    case lightINT8 = "light-int8"
    /// Irodori-TTS v5 Small MF (community conversion, macOS).
    case v5

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .standard: "現行版"
        case .lightINT8: "軽量INT8版"
        case .v5: "v5版"
        }
    }
    public var approximateBytes: Int64 {
        switch self {
        case .standard: 2_991_687_169
        case .lightINT8: 1_962_744_724
        case .v5: V5Distribution.totalFileBytes
        }
    }
    public var minimumOS: String {
        switch self {
        case .standard: "iOS 17 / macOS 14"
        case .lightINT8: "iOS 18 / macOS 15"
        case .v5: "macOS 14"
        }
    }
    public var isSupported: Bool {
        switch self {
        case .standard: return true
        case .lightINT8:
            if #available(iOS 18, macOS 15, *) { return true }
            return false
        case .v5:
            #if os(macOS)
            return true
            #else
            return false
            #endif
        }
    }

    /// Standard remains pinned to its original commit. INT8 lives in the int8 subdirectory.
    /// v5 is pinned to its release tag. Applications may supply their own immutable manifest URL.
    public var manifestURL: URL {
        switch self {
        case .standard, .lightINT8:
            let revision = self == .standard ? "b02a670f0cb41c382844672fa8f0f03b3b9b8082" : "v0.2.0-int8"
            let path = self == .standard ? "manifest.json" : "int8/manifest.json"
            return URL(string: "https://huggingface.co/AILogDev/Irodori-TTS-v4.1-Small-MF-CoreML/resolve/\(revision)/\(path)")!
        case .v5:
            return URL(string: "https://huggingface.co/\(V5Distribution.repository)/resolve/\(V5Distribution.revision)/manifest.json")!
        }
    }
}

/// Published location of the v5 distribution.
enum V5Distribution {
    static let repository = "Mokuichi147/Irodori-TTS-v5-Small-MF-CoreML"
    static let revision = "v5-0.1.0"
    static let totalFileBytes: Int64 = 4_269_128_359
}

public struct ModelBundleInformation: Sendable {
    public let variant: ModelVariant
    public let bundleVersion: String
    public let fileBytes: Int64
    public var description: String {
        String(format: "%@ · 約%.2f GB", variant.title, Double(fileBytes) / 1_000_000_000)
    }
}

extension ModelBundle {
    /// Reads metadata without loading Core ML sessions or hashing large weight files.
    /// Use validate(at:verifyHashes:) when accepting newly imported files.
    public static func information(at root: URL) throws -> ModelBundleInformation {
        let value = try manifest(from: Data(contentsOf: safeURL("manifest.json", under: root)))
        let text = try JSONSerialization.jsonObject(with: Data(contentsOf: safeURL("text_encoder.json", under: root))) as? [String: Any]
        let storage = text?["weight_storage"] as? String ?? "float32"
        let variant: ModelVariant = value.format == "irodori-coreml-distribution-v5" ? .v5
            : storage.hasPrefix("int8-") ? .lightINT8 : .standard
        let bytes = try value.files.reduce(Int64(0)) { partial, file in
            let (sum, overflow) = partial.addingReportingOverflow(file.bytes)
            guard !overflow else { throw IrodoriError.invalid("Model size overflow") }
            return sum
        }
        return ModelBundleInformation(variant: variant, bundleVersion: value.bundleVersion, fileBytes: bytes)
    }
}
