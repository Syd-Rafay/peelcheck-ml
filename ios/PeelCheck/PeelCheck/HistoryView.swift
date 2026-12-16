import SwiftUI

enum HistoryRoute: Hashable {
    case detail(ScanRecord)
    case gradcam(ScanRecord)
}

struct HistoryView: View {
    @EnvironmentObject private var history: HistoryStore
    @Binding var selectedTab: AppTab

    enum FilterOption: String, CaseIterable, Identifiable {
        case all = "All"
        case unripe = "Unripe"
        case semi = "Semi"
        case ripe = "Ripe"
        var id: String { rawValue }
    }

    @State private var filter: FilterOption = .all
    @State private var path = NavigationPath()

    private var filteredRecords: [ScanRecord] {
        switch filter {
        case .all: return history.records
        case .unripe: return history.records.filter { $0.predicted == .unripe }
        case .semi: return history.records.filter { $0.predicted == .semiRipe }
        case .ripe: return history.records.filter { $0.predicted == .ripe }
        }
    }

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    HStack {
                        Text("History")
                            .font(.system(size: 26, weight: .semibold, design: .serif))
                            .foregroundColor(Theme.ink)
                        Spacer()
                        VStack(alignment: .trailing, spacing: 1) {
                            Text("FIELD NOTES")
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .foregroundColor(Theme.muted)
                            Text("02")
                                .font(.system(size: 13, weight: .bold, design: .monospaced))
                                .foregroundColor(Theme.ink)
                        }
                    }

                    Text("Past picks.")
                        .font(.system(size: 24, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)

                    HStack(spacing: 8) {
                        ForEach(FilterOption.allCases) { item in
                            Button {
                                filter = item
                            } label: {
                                Text(item.rawValue)
                                    .font(.system(size: 12, weight: .bold))
                                    .foregroundColor(filter == item ? Theme.paper : Theme.ink)
                                    .padding(.horizontal, 14)
                                    .frame(minHeight: 38)
                                    .background(filter == item ? Theme.ink : Theme.card)
                                    .clipShape(Capsule())
                                    .overlay(Capsule().stroke(Theme.ink, lineWidth: 1))
                            }
                        }
                    }

                    HStack {
                        Text("YOUR SCANS")
                        Spacer()
                        Text(String(format: "%02d ENTRIES", filteredRecords.count))
                    }
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)
                    .padding(.bottom, 4)
                    .overlay(Rectangle().frame(height: 1.5).foregroundColor(Theme.ink), alignment: .bottom)

                    if filteredRecords.isEmpty {
                        VStack(spacing: 10) {
                            PhosphorIcon(name: "ph-clock-counter-clockwise", size: 36, color: Theme.muted)
                            Text("Nothing here yet.")
                                .font(.system(size: 20, weight: .semibold, design: .serif))
                                .foregroundColor(Theme.ink)
                            Text("Saved banana checks stay on this iPhone even after restart.")
                                .font(.system(size: 13))
                                .foregroundColor(Theme.muted)
                                .multilineTextAlignment(.center)
                            Button("Go to Scan") {
                                selectedTab = .scan
                            }
                            .font(.system(size: 13, weight: .bold))
                            .underline()
                            .foregroundColor(Theme.ink)
                            .frame(minHeight: 44)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 40)
                    } else {
                        LazyVStack(spacing: 0) {
                            ForEach(filteredRecords) { record in
                                Button {
                                    path.append(HistoryRoute.detail(record))
                                } label: {
                                    HStack(spacing: 12) {
                                        if let thumb = history.image(named: record.originalImageFilename) {
                                            Image(uiImage: thumb)
                                                .resizable()
                                                .scaledToFill()
                                                .frame(width: 64, height: 64)
                                                .clipShape(RoundedRectangle(cornerRadius: 8))
                                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.ink, lineWidth: 1))
                                        }
                                        VStack(alignment: .leading, spacing: 4) {
                                            HStack(spacing: 8) {
                                                Text(record.predicted.displayName)
                                                    .font(.system(size: 17, weight: .semibold, design: .serif))
                                                    .foregroundColor(Theme.ink)
                                                PLUSticker(stage: record.predicted, small: true)
                                            }
                                            Text("\(Int((record.confidence * 100).rounded()))% confidence · WB \(record.whiteBalance ? "On" : "Off")")
                                                .font(.system(size: 11))
                                                .foregroundColor(Theme.muted)
                                            Text(record.date.formatted(date: .abbreviated, time: .shortened))
                                                .font(.system(size: 11))
                                                .foregroundColor(Theme.muted)
                                        }
                                        Spacer()
                                        PhosphorIcon(name: "ph-caret-right", size: 18, color: Theme.ink)
                                    }
                                    .padding(.vertical, 12)
                                    .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.ink), alignment: .bottom)
                                }
                            }
                        }
                    }
                }
                .padding(16)
            }
            .background(Theme.paper.ignoresSafeArea())
            .navigationBarHidden(true)
            .navigationDestination(for: HistoryRoute.self) { route in
                switch route {
                case .detail(let record):
                    ResultDetailView(record: record, isFromHistory: true) {
                        path.append(HistoryRoute.gradcam(record))
                    } onDelete: {
                        history.delete(record)
                        path = NavigationPath()
                    }
                case .gradcam(let record):
                    GradCAMView(record: record)
                }
            }
        }
    }
}
