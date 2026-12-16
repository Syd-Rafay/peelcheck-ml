import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

enum ScanRoute: Hashable {
    case review
    case analysing
    case result(ScanRecord)
    case gradcam(ScanRecord)
}

struct ScanFlowView: View {
    @EnvironmentObject private var history: HistoryStore
    @AppStorage("peelcheck_model") private var selectedModelRaw: String = ClassifierModel.cnn.rawValue
    @AppStorage("peelcheck_white_balance") private var whiteBalance: Bool = false

    private var selectedModel: ClassifierModel {
        ClassifierModel(rawValue: selectedModelRaw) ?? .cnn
    }

    @Binding var selectedTab: AppTab

    @State private var path = NavigationPath()
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var showingCamera = false
    @State private var showingFileImporter = false
    @State private var cameraAlertMessage: String?

    @State private var capturedImage: UIImage?
    @State private var capturedJPEG: Data?

    // Test set mode: user must enter all fields BEFORE analysis.
    @State private var testSetMode = false
    @State private var testMetadata = TestSetMetadata()

    @State private var isAnalysing = false
    @State private var analysisError: String?
    @State private var latestRecord: ScanRecord?

    private let classifier = OnDeviceClassifier()

    var body: some View {
        NavigationStack(path: $path) {
            scanHomeScreen
                .navigationDestination(for: ScanRoute.self) { route in
                    switch route {
                    case .review:
                        reviewScreen
                    case .analysing:
                        analysingScreen
                    case .result(let record):
                        ResultDetailView(record: record, isFromHistory: false) {
                            path.append(ScanRoute.gradcam(record))
                        } onBackToScan: {
                            path = NavigationPath()
                        }
                    case .gradcam(let record):
                        GradCAMView(record: record)
                    }
                }
        }
        .sheet(isPresented: $showingCamera) {
            CameraImagePicker(
                onImagePicked: { image in
                    showingCamera = false
                    loadCapturedImage(image)
                },
                onCancel: {
                    showingCamera = false
                }
            )
            .ignoresSafeArea()
        }
        .fileImporter(
            isPresented: $showingFileImporter,
            allowedContentTypes: [.image],
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                guard let url = urls.first else { return }
                let didStart = url.startAccessingSecurityScopedResource()
                defer {
                    if didStart { url.stopAccessingSecurityScopedResource() }
                }
                if let data = try? Data(contentsOf: url),
                   let uiImage = UIImage(data: data) {
                    loadCapturedImage(uiImage)
                } else {
                    cameraAlertMessage = "Could not open the selected file as an image."
                }
            case .failure(let error):
                cameraAlertMessage = "Could not import file: \(error.localizedDescription)"
            }
        }
        .onChange(of: selectedPhotoItem) { newItem in
            guard let newItem else { return }
            Task {
                if let data = try? await newItem.loadTransferable(type: Data.self),
                   let uiImage = UIImage(data: data) {
                    await MainActor.run {
                        loadCapturedImage(uiImage)
                        selectedPhotoItem = nil
                    }
                } else {
                    await MainActor.run {
                        selectedPhotoItem = nil
                        cameraAlertMessage = "Could not load the selected photo."
                    }
                }
            }
        }
        .alert("Notice", isPresented: Binding(
            get: { cameraAlertMessage != nil },
            set: { if !$0 { cameraAlertMessage = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(cameraAlertMessage ?? "")
        }
    }

    private func loadCapturedImage(_ image: UIImage) {
        capturedImage = image
        capturedJPEG = image.normalizedJPEGData(compressionQuality: 0.92)
        analysisError = nil
        path = NavigationPath()
        path.append(ScanRoute.review)
    }

    private var scanHomeScreen: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("PeelCheck")
                        .font(.system(size: 26, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)
                    Spacer()
                    VStack(alignment: .trailing, spacing: 1) {
                        Text("FIELD NOTES")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.muted)
                        Text("01")
                            .font(.system(size: 13, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.ink)
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("YOUR RIPENESS CHECKER")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    Text("Let’s talk bananas.")
                        .font(.system(size: 24, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)
                }

                // Scan frame with 4 ink corner brackets
                ZStack {
                    Theme.card
                    if let img = capturedImage {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFit()
                            .padding(14)
                    } else {
                        VStack(spacing: 8) {
                            PhosphorIcon(name: "ph-camera", size: 34, color: Theme.muted)
                            Text("Place one banana on white paper")
                                .font(.system(size: 13, weight: .medium))
                                .foregroundColor(Theme.muted)
                        }
                    }
                    ScanFrameBrackets()
                }
                .frame(height: 185)
                .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))

                // Model selector (matches Streamlit & Settings)
                VStack(alignment: .leading, spacing: 6) {
                    Text("MODEL")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    Picker("Model", selection: $selectedModelRaw) {
                        Text("MobileNetV2").tag(ClassifierModel.cnn.rawValue)
                        Text("SVM").tag(ClassifierModel.svm.rawValue)
                        Text("Random Forest").tag(ClassifierModel.forest.rawValue)
                    }
                    .pickerStyle(.segmented)
                }
                .padding(12)
                .hardCard(radius: 12, shadow: 2)

                // Test set mode toggle + inputs BEFORE scanning
                VStack(alignment: .leading, spacing: 10) {
                    Toggle(isOn: $testSetMode) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Test set mode")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundColor(Theme.ink)
                            Text("Save original photo locally for data/own/")
                                .font(.system(size: 11))
                                .foregroundColor(Theme.muted)
                        }
                    }
                    .tint(Theme.unripe)

                    if testSetMode {
                        testSetForm
                    }
                }
                .padding(12)
                .hardCard(radius: 12, shadow: 2)

                VStack(spacing: 8) {
                    Button {
                        if UIImagePickerController.isSourceTypeAvailable(.camera) {
                            showingCamera = true
                        } else {
                            cameraAlertMessage = "No camera is available on this device or simulator. Use 'Choose from library' instead."
                        }
                    } label: {
                        HStack(spacing: 8) {
                            PhosphorIcon(name: "ph-camera", size: 20, color: Theme.paper)
                            Text("Take photo")
                        }
                    }
                    .buttonStyle(PrimaryButtonStyle())

                    PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                        HStack(spacing: 8) {
                            PhosphorIcon(name: "ph-image", size: 20, color: Theme.ink)
                            Text("Choose from library")
                        }
                        .font(.system(size: 15, weight: .bold))
                        .foregroundColor(Theme.ink)
                        .frame(maxWidth: .infinity, minHeight: 52)
                        .background(Theme.card)
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1.5))
                    }

                    Button {
                        showingFileImporter = true
                    } label: {
                        HStack(spacing: 8) {
                            PhosphorIcon(name: "ph-image", size: 20, color: Theme.ink)
                            Text("Import from Files")
                        }
                    }
                    .buttonStyle(SecondaryButtonStyle())
                }

                HStack(spacing: 10) {
                    Text("TIP")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 4)
                        .background(Theme.semi)
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                    Text("One banana, white paper, no hard shadow. \(selectedModel.rawValue) · WB: \(whiteBalance ? "On" : "Off").")
                        .font(.system(size: 11))
                        .foregroundColor(Theme.muted)
                }
            }
            .padding(16)
        }
        .background(Theme.paper.ignoresSafeArea())
        .navigationBarHidden(true)
    }

    private var testSetForm: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("INITIALS")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    TextField("AK", text: $testMetadata.initials)
                        .textInputAutocapitalization(.characters)
                        .autocorrectionDisabled()
                        .padding(8)
                        .background(Theme.paper)
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text("BANANA #")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    TextField("1", text: $testMetadata.bananaNumber)
                        .keyboardType(.numberPad)
                        .padding(8)
                        .background(Theme.paper)
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text("VIEW #")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    TextField("01", text: $testMetadata.viewNumber)
                        .keyboardType(.numberPad)
                        .padding(8)
                        .background(Theme.paper)
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                }
            }

            VStack(alignment: .leading, spacing: 3) {
                Text("TRUE STAGE (LOCKED BEFORE ANALYSIS)")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)
                Picker("True stage", selection: $testMetadata.trueStage) {
                    Text("U · Unripe").tag(RipenessClass.unripe)
                    Text("S · Semi-ripe").tag(RipenessClass.semiRipe)
                    Text("R · Ripe").tag(RipenessClass.ripe)
                }
                .pickerStyle(.segmented)
            }

            Text(testMetadata.isValid
                 ? "Will save locally as \(testMetadata.previewFilename)"
                 : "Enter letters for initials and digits for banana # and view #.")
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(testMetadata.isValid ? Theme.unripe : Theme.spot)
        }
    }

    private var reviewScreen: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("BEFORE WE BEGIN")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)
                Text("Looking good?")
                    .font(.system(size: 26, weight: .semibold, design: .serif))
                    .foregroundColor(Theme.ink)
                Text("Make sure one banana is clear on a light background.")
                    .font(.system(size: 13))
                    .foregroundColor(Theme.muted)

                if let img = capturedImage {
                    Image(uiImage: img)
                        .resizable()
                        .scaledToFill()
                        .frame(height: 230)
                        .clipped()
                        .hardCard(radius: 16, shadow: 3)
                }

                if testSetMode {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("TEST SET DETAILS (REQUIRED BEFORE ANALYSIS)")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.muted)
                        testSetForm
                    }
                    .padding(12)
                    .hardCard(radius: 12, shadow: 2)
                }

                let canAnalyse = capturedJPEG != nil && (!testSetMode || testMetadata.isValid)

                Button {
                    path.append(ScanRoute.analysing)
                    startAnalysis()
                } label: {
                    HStack(spacing: 6) {
                        Text("Analyse")
                        PhosphorIcon(name: "ph-caret-right", size: 18, color: Theme.paper)
                    }
                }
                .buttonStyle(PrimaryButtonStyle(disabled: !canAnalyse))
                .disabled(!canAnalyse)

                Button("Cancel") {
                    capturedImage = nil
                    capturedJPEG = nil
                    path = NavigationPath()
                }
                .buttonStyle(SecondaryButtonStyle())
            }
            .padding(16)
        }
        .background(Theme.paper.ignoresSafeArea())
        .navigationTitle("Review photo")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .navigationBarTrailing) {
                Button("Cancel") {
                    capturedImage = nil
                    capturedJPEG = nil
                    path = NavigationPath()
                }
                .foregroundColor(Theme.ink)
            }
        }
    }

    private var analysingScreen: some View {
        VStack(spacing: 18) {
            if let error = analysisError {
                Spacer()
                VStack(spacing: 14) {
                    PhosphorIcon(name: "ph-wifi-slash", size: 42, color: Theme.spot)
                    Text("Server unreachable")
                        .font(.system(size: 22, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)
                    Text(error)
                        .font(.system(size: 13))
                        .foregroundColor(Theme.muted)
                        .multilineTextAlignment(.center)
                    Button("Retry") {
                        startAnalysis()
                    }
                    .buttonStyle(PrimaryButtonStyle())

                    Button("Open Settings") {
                        path = NavigationPath()
                        selectedTab = .about
                    }
                    .buttonStyle(SecondaryButtonStyle())
                }
                .padding(20)
                .hardCard(radius: 16, shadow: 3)
                .padding(16)
                Spacer()
            } else {
                Spacer()
                Text("TAKING A CLOSER LOOK")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)

                ZStack(alignment: .bottomTrailing) {
                    if let img = capturedImage {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 170, height: 170)
                            .clipShape(Circle())
                            .overlay(Circle().stroke(Theme.ink, lineWidth: 1.5))
                    }
                    PhosphorIcon(name: "ph-fire", size: 26, color: Theme.ink)
                        .frame(width: 50, height: 50)
                        .background(Theme.ripe)
                        .clipShape(Circle())
                        .overlay(Circle().stroke(Theme.ink, lineWidth: 1.5))
                }

                Text("Checking the\nlittle details.")
                    .font(.system(size: 26, weight: .semibold, design: .serif))
                    .multilineTextAlignment(.center)
                    .foregroundColor(Theme.ink)

                ProgressView()
                    .tint(Theme.ink)

                Text("Running \(selectedModel.rawValue) on device…")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(Theme.muted)
                Spacer()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.paper.ignoresSafeArea())
        .navigationTitle("Analysing")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func startAnalysis() {
        guard let image = capturedImage, let jpeg = capturedJPEG else {
            analysisError = "No photo data available."
            return
        }
        let metadataToSend = testSetMode ? testMetadata : nil
        let wb = whiteBalance
        let modelToRun = selectedModel

        isAnalysing = true
        analysisError = nil

        Task.detached(priority: .userInitiated) {
            do {
                let result = try classifier.predict(
                    image: image,
                    modelChoice: modelToRun,
                    whiteBalance: wb
                )
                await MainActor.run {
                    var savedFilename: String? = nil
                    if let ts = metadataToSend {
                        do {
                            let url = try history.saveTestSetPhoto(jpegData: jpeg, filename: ts.previewFilename)
                            savedFilename = url.lastPathComponent
                        } catch {
                            isAnalysing = false
                            analysisError = error.localizedDescription
                            return
                        }
                    }

                    let record = history.saveRecord(
                        originalJPEG: jpeg,
                        modelInputPNG: result.modelInputPNG,
                        heatmapPNG: result.heatmapPNG,
                        overlayPNG: result.overlayPNG,
                        predicted: result.predicted,
                        probabilities: result.probabilities,
                        confidence: result.confidence,
                        whiteBalance: result.whiteBalance,
                        modelChoice: result.modelChoice,
                        lockedTrueStage: metadataToSend?.trueStage,
                        testSetFilename: savedFilename,
                        savedServerPath: savedFilename.map { "PeelCheckTestSet/\($0)" }
                    )
                    latestRecord = record
                    isAnalysing = false
                    path.removeLast()
                    path.append(ScanRoute.result(record))
                }
            } catch {
                await MainActor.run {
                    isAnalysing = false
                    analysisError = error.localizedDescription
                }
            }
        }
    }
}

struct ResultDetailView: View {
    @EnvironmentObject private var history: HistoryStore
    let record: ScanRecord
    let isFromHistory: Bool
    let onSeeGradCAM: () -> Void
    var onBackToScan: (() -> Void)? = nil
    var onDelete: (() -> Void)? = nil

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text(isFromHistory ? record.date.formatted(date: .abbreviated, time: .shortened).uppercased() : "THE VERDICT")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    Spacer()
                    Text("\(record.effectiveModel.rawValue) · WB \(record.whiteBalance ? "ON" : "OFF")")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                }

                ZStack(alignment: .bottomTrailing) {
                    if let img = history.image(named: record.originalImageFilename) {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(height: 170)
                            .clipped()
                            .hardCard(radius: 16, shadow: 3)
                    }
                    PLUSticker(stage: record.predicted)
                        .offset(x: -10, y: 14)
                }
                .padding(.bottom, 10)

                HStack(alignment: .bottom) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Looking \(record.predicted.displayName.lowercased()).")
                            .font(.system(size: 24, weight: .semibold, design: .serif))
                            .foregroundColor(Theme.ink)
                        Text("Stage \(record.predicted.index) of 2")
                            .font(.system(size: 12))
                            .foregroundColor(Theme.muted)
                    }
                    Spacer()
                    VStack(alignment: .trailing, spacing: 1) {
                        Text("\(Int((record.confidence * 100).rounded()))%")
                            .font(.system(size: 24, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.ink)
                        Text("SOFTMAX (NOT CALIBRATED)")
                            .font(.system(size: 8, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.muted)
                    }
                }

                if let lockedTrue = record.lockedTrueStage {
                    let isMatch = lockedTrue == record.predicted
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(isMatch ? "MATCH · CORRECT" : "MISMATCH · INCORRECT")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                            Spacer()
                            Text("Locked true stage: \(lockedTrue.displayName)")
                                .font(.system(size: 11, weight: .semibold))
                        }
                        if let filename = record.testSetFilename,
                           let exportURL = history.testSetFileURL(named: filename) {
                            HStack {
                                Text("Saved: \(filename)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(Theme.muted)
                                Spacer()
                                ShareLink(item: exportURL) {
                                    Text("Export")
                                        .font(.system(size: 11, weight: .bold))
                                        .underline()
                                        .foregroundColor(Theme.ink)
                                }
                            }
                        }
                    }
                    .padding(10)
                    .background(isMatch ? Theme.unripe.opacity(0.2) : Theme.semi.opacity(0.25))
                    .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                }

                Divider().background(Theme.ink)

                HStack {
                    Text("Ripeness ruler")
                        .font(.system(size: 16, weight: .semibold, design: .serif))
                    Spacer()
                    Text("STAGE \(record.predicted.index) OF 2")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                }
                RipenessRuler(activeIndex: record.predicted.index)

                Divider().background(Theme.ink)

                Text("Model scores")
                    .font(.system(size: 16, weight: .semibold, design: .serif))
                ProbabilityBars(probabilities: record.probabilities)

                HStack(spacing: 8) {
                    if record.effectiveModel == .cnn && record.heatmapFilename != nil {
                        Button {
                            onSeeGradCAM()
                        } label: {
                            HStack(spacing: 6) {
                                PhosphorIcon(name: "ph-fire", size: 18, color: Theme.ink)
                                Text("See why")
                            }
                        }
                        .buttonStyle(SecondaryButtonStyle())
                    }

                    if let onBackToScan {
                        Button {
                            onBackToScan()
                        } label: {
                            HStack(spacing: 6) {
                                PhosphorIcon(name: "ph-check", size: 18, color: Theme.paper)
                                Text("Done")
                            }
                        }
                        .buttonStyle(PrimaryButtonStyle())
                    }
                }

                if let onDelete {
                    Button {
                        onDelete()
                    } label: {
                        HStack(spacing: 6) {
                            PhosphorIcon(name: "ph-trash", size: 16, color: Theme.spot)
                            Text("Delete this result")
                                .font(.system(size: 13, weight: .semibold))
                                .underline()
                                .foregroundColor(Theme.spot)
                        }
                        .frame(maxWidth: .infinity, minHeight: 44)
                    }
                }
            }
            .padding(16)
        }
        .background(Theme.paper.ignoresSafeArea())
        .navigationTitle(isFromHistory ? "Saved result" : "Your result")
        .navigationBarTitleDisplayMode(.inline)
    }
}

struct GradCAMView: View {
    @EnvironmentObject private var history: HistoryStore
    let record: ScanRecord

    enum ViewMode: String, CaseIterable, Identifiable {
        case original = "Original"
        case heatmap = "Heatmap"
        case overlay = "Overlay"
        var id: String { rawValue }
    }

    @State private var mode: ViewMode = .overlay

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("A CLOSER LOOK")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)
                Text("Behind the score.")
                    .font(.system(size: 26, weight: .semibold, design: .serif))
                    .foregroundColor(Theme.ink)

                Picker("View mode", selection: $mode) {
                    ForEach(ViewMode.allCases) { item in
                        Text(item.rawValue).tag(item)
                    }
                }
                .pickerStyle(.segmented)

                Group {
                    switch mode {
                    case .original:
                        if let img = history.image(named: record.modelInputFilename) {
                            Image(uiImage: img)
                                .resizable()
                                .scaledToFit()
                        }
                    case .heatmap:
                        if let name = record.heatmapFilename, let img = history.image(named: name) {
                            Image(uiImage: img)
                                .resizable()
                                .scaledToFit()
                        }
                    case .overlay:
                        if let name = record.overlayFilename, let img = history.image(named: name) {
                            Image(uiImage: img)
                                .resizable()
                                .scaledToFit()
                        }
                    }
                }
                .frame(maxWidth: .infinity, minHeight: 240, maxHeight: 280)
                .background(Theme.card)
                .hardCard(radius: 16, shadow: 3)

                HStack(spacing: 8) {
                    Text("LOW INFLUENCE")
                    LinearGradient(
                        colors: [.blue, .cyan, .yellow, .red],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                    .frame(height: 8)
                    .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                    Text("HIGH INFLUENCE")
                }
                .font(.system(size: 8, weight: .bold, design: .monospaced))
                .foregroundColor(Theme.muted)

                Divider().background(Theme.ink)

                Text("Highlights regions that influenced the score. It does not prove the model is right.")
                    .font(.system(size: 12))
                    .foregroundColor(Theme.muted)
            }
            .padding(16)
        }
        .background(Theme.paper.ignoresSafeArea())
        .navigationTitle("See why")
        .navigationBarTitleDisplayMode(.inline)
    }
}
