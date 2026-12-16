import Foundation
import UIKit

enum ClassifierModel: String, Codable, CaseIterable, Identifiable {
    case cnn = "MobileNetV2 CNN"
    case svm = "SVM"
    case forest = "Random Forest"

    var id: String { rawValue }
}

enum RipenessClass: String, Codable, CaseIterable, Identifiable {
    case unripe = "unripe"
    case semiRipe = "semi-ripe"
    case ripe = "ripe"

    var id: String { rawValue }

    var index: Int {
        switch self {
        case .unripe: return 0
        case .semiRipe: return 1
        case .ripe: return 2
        }
    }

    var displayName: String {
        switch self {
        case .unripe: return "Unripe"
        case .semiRipe: return "Semi-ripe"
        case .ripe: return "Ripe"
        }
    }

    var shortStageLetter: String {
        switch self {
        case .unripe: return "U"
        case .semiRipe: return "S"
        case .ripe: return "R"
        }
    }

    init?(apiLabel: String) {
        switch apiLabel.lowercased() {
        case "unripe": self = .unripe
        case "semi-ripe": self = .semiRipe
        case "ripe": self = .ripe
        default: return nil
        }
    }
}

struct TestSetMetadata: Codable, Equatable {
    var initials: String = ""
    var trueStage: RipenessClass = .unripe
    var bananaNumber: String = ""
    var viewNumber: String = ""

    var isValid: Bool {
        let initTrim = initials.trimmingCharacters(in: .whitespacesAndNewlines)
        let numTrim = bananaNumber.trimmingCharacters(in: .whitespacesAndNewlines)
        let viewTrim = viewNumber.trimmingCharacters(in: .whitespacesAndNewlines)
        let lettersOnly = !initTrim.isEmpty && initTrim.allSatisfy { $0.isLetter }
        let numDigits = !numTrim.isEmpty && numTrim.allSatisfy { $0.isNumber }
        let viewDigits = !viewTrim.isEmpty && viewTrim.allSatisfy { $0.isNumber }
        return lettersOnly && numDigits && viewDigits
    }

    var previewFilename: String {
        let initUpper = initials.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        let numInt = Int(bananaNumber.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        let viewInt = Int(viewNumber.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        return String(format: "%@-%@%d_%02d.jpg", initUpper.isEmpty ? "XX" : initUpper, trueStage.shortStageLetter, max(numInt, 1), max(viewInt, 1))
    }
}

struct PredictAPIResponse: Decodable {
    let label: String
    let classIndex: Int
    let probabilitiesList: [Double]
    let confidence: Double
    let whiteBalance: Bool
    let model: String
    let targetLayer: String
    let modelInputPngBase64: String
    let heatmapPngBase64: String
    let gradcamOverlayPngBase64: String
    let savedPath: String?
    let note: String

    enum CodingKeys: String, CodingKey {
        case label
        case classIndex = "class_index"
        case probabilitiesList = "probabilities_list"
        case confidence
        case whiteBalance = "white_balance"
        case model
        case targetLayer = "target_layer"
        case modelInputPngBase64 = "model_input_png_base64"
        case heatmapPngBase64 = "heatmap_png_base64"
        case gradcamOverlayPngBase64 = "gradcam_overlay_png_base64"
        case savedPath = "saved_path"
        case note
    }
}

struct HealthAPIResponse: Decodable {
    let status: String
    let model: String
    let targetLayer: String
    let classes: [String]

    enum CodingKeys: String, CodingKey {
        case status
        case model
        case targetLayer = "target_layer"
        case classes
    }
}

struct ScanRecord: Identifiable, Codable, Equatable, Hashable {
    let id: UUID
    let date: Date
    let predicted: RipenessClass
    let probabilities: [Double] // [unripe, semi-ripe, ripe]
    let confidence: Double
    let whiteBalance: Bool
    let modelChoice: ClassifierModel?
    let lockedTrueStage: RipenessClass?
    let testSetFilename: String?
    let savedServerPath: String?
    let originalImageFilename: String
    let modelInputFilename: String
    let heatmapFilename: String?
    let overlayFilename: String?

    var effectiveModel: ClassifierModel {
        modelChoice ?? .cnn
    }
}

final class HistoryStore: ObservableObject {
    @Published private(set) var records: [ScanRecord] = []

    private let folderURL: URL
    private let indexURL: URL
    private let testSetFolderURL: URL

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        self.folderURL = docs.appendingPathComponent("PeelCheckHistory", isDirectory: true)
        self.indexURL = folderURL.appendingPathComponent("history.json")
        self.testSetFolderURL = docs.appendingPathComponent("PeelCheckTestSet", isDirectory: true)
        try? FileManager.default.createDirectory(at: folderURL, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: testSetFolderURL, withIntermediateDirectories: true)
        load()
    }

    func load() {
        guard let data = try? Data(contentsOf: indexURL),
              let decoded = try? JSONDecoder().decode([ScanRecord].self, from: data) else {
            records = []
            return
        }
        records = decoded.sorted { $0.date > $1.date }
    }

    private func persistIndex() {
        if let data = try? JSONEncoder().encode(records) {
            try? data.write(to: indexURL, options: .atomic)
        }
    }

    func saveRecord(
        originalJPEG: Data,
        modelInputPNG: Data,
        heatmapPNG: Data?,
        overlayPNG: Data?,
        predicted: RipenessClass,
        probabilities: [Double],
        confidence: Double,
        whiteBalance: Bool,
        modelChoice: ClassifierModel,
        lockedTrueStage: RipenessClass?,
        testSetFilename: String?,
        savedServerPath: String?
    ) -> ScanRecord {
        let id = UUID()
        let origName = "\(id.uuidString)_orig.jpg"
        let inputName = "\(id.uuidString)_input.png"
        let heatName: String? = heatmapPNG != nil ? "\(id.uuidString)_heat.png" : nil
        let overName: String? = overlayPNG != nil ? "\(id.uuidString)_overlay.png" : nil

        try? originalJPEG.write(to: folderURL.appendingPathComponent(origName), options: .atomic)
        try? modelInputPNG.write(to: folderURL.appendingPathComponent(inputName), options: .atomic)
        if let heatData = heatmapPNG, let hName = heatName {
            try? heatData.write(to: folderURL.appendingPathComponent(hName), options: .atomic)
        }
        if let overData = overlayPNG, let oName = overName {
            try? overData.write(to: folderURL.appendingPathComponent(oName), options: .atomic)
        }

        let record = ScanRecord(
            id: id,
            date: Date(),
            predicted: predicted,
            probabilities: probabilities,
            confidence: confidence,
            whiteBalance: whiteBalance,
            modelChoice: modelChoice,
            lockedTrueStage: lockedTrueStage,
            testSetFilename: testSetFilename,
            savedServerPath: savedServerPath,
            originalImageFilename: origName,
            modelInputFilename: inputName,
            heatmapFilename: heatName,
            overlayFilename: overName
        )
        records.insert(record, at: 0)
        persistIndex()
        return record
    }

    func delete(_ record: ScanRecord) {
        let files: [String?] = [record.originalImageFilename, record.modelInputFilename, record.heatmapFilename, record.overlayFilename]
        for case let name? in files {
            try? FileManager.default.removeItem(at: folderURL.appendingPathComponent(name))
        }
        records.removeAll { $0.id == record.id }
        persistIndex()
    }

    func saveTestSetPhoto(jpegData: Data, filename: String) throws -> URL {
        let dest = testSetFolderURL.appendingPathComponent(filename)
        if FileManager.default.fileExists(atPath: dest.path) {
            throw NSError(
                domain: "PeelCheck",
                code: 409,
                userInfo: [NSLocalizedDescriptionKey: "'\(filename)' already exists on this device. Choose a new view number."]
            )
        }
        try jpegData.write(to: dest, options: .atomic)
        return dest
    }

    func testSetFileURL(named filename: String) -> URL? {
        let url = testSetFolderURL.appendingPathComponent(filename)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    func image(named filename: String) -> UIImage? {
        let url = folderURL.appendingPathComponent(filename)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return UIImage(data: data)
    }
}
