import SwiftUI

enum AboutRoute: Hashable {
    case settings
}

struct AboutSettingsView: View {
    @AppStorage("peelcheck_model") private var selectedModelRaw: String = ClassifierModel.cnn.rawValue
    @AppStorage("peelcheck_white_balance") private var whiteBalance: Bool = false

    @State private var path = NavigationPath()

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    HStack {
                        Text("About")
                            .font(.system(size: 26, weight: .semibold, design: .serif))
                            .foregroundColor(Theme.ink)
                        Spacer()
                        Button {
                            path.append(AboutRoute.settings)
                        } label: {
                            PhosphorIcon(name: "ph-gear", size: 22, color: Theme.ink)
                                .frame(width: 44, height: 44)
                        }
                    }

                    Text("p.")
                        .font(.system(size: 46, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)
                        .frame(width: 72, height: 72)
                        .background(Theme.ripe)
                        .clipShape(Circle())
                        .overlay(Circle().stroke(Theme.ink, lineWidth: 1.5))
                        .background(Circle().fill(Theme.ink).offset(x: 3, y: 3))
                        .rotationEffect(.degrees(-5))

                    Text("A LITTLE ABOUT US")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)

                    Text("Good to meet your banana.")
                        .font(.system(size: 26, weight: .semibold, design: .serif))
                        .foregroundColor(Theme.ink)

                    Text("PeelCheck runs MobileNetV2, SVM, and Random Forest 100% offline on your iPhone.")
                        .font(.system(size: 13))
                        .foregroundColor(Theme.muted)

                    Divider().background(Theme.ink)

                    HStack {
                        Text("THE MODELS")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.muted)
                        Spacer()
                        Text("MobileNetV2 · SVM · Forest")
                            .font(.system(size: 13, weight: .bold))
                    }
                    HStack {
                        Text("THE CLASSES")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(Theme.muted)
                        Spacer()
                        Text("0 Unripe · 1 Semi-ripe · 2 Ripe")
                            .font(.system(size: 13, weight: .bold))
                    }

                    Divider().background(Theme.ink)

                    Text("Trained on a public banana dataset (not self-collected; citation: UNVERIFIED).")
                        .font(.system(size: 12))
                        .foregroundColor(Theme.muted)

                    Text("Icons by Phosphor Icons, available under the MIT license.")
                        .font(.system(size: 12))
                        .foregroundColor(Theme.muted)

                    Button {
                        path.append(AboutRoute.settings)
                    } label: {
                        HStack {
                            PhosphorIcon(name: "ph-gear", size: 20, color: Theme.ink)
                            Text("Settings")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundColor(Theme.ink)
                            Spacer()
                            PhosphorIcon(name: "ph-caret-right", size: 18, color: Theme.ink)
                        }
                        .frame(minHeight: 48)
                        .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.ink), alignment: .top)
                        .overlay(Rectangle().frame(height: 1).foregroundColor(Theme.ink), alignment: .bottom)
                    }
                }
                .padding(16)
            }
            .background(Theme.paper.ignoresSafeArea())
            .navigationBarHidden(true)
            .navigationDestination(for: AboutRoute.self) { _ in
                settingsScreen
            }
        }
    }

    private var settingsScreen: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("THE LITTLE DETAILS")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)
                Text("Make it yours.")
                    .font(.system(size: 26, weight: .semibold, design: .serif))
                    .foregroundColor(Theme.ink)

                Text("OFFLINE ENGINE")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(Theme.muted)

                HStack(spacing: 10) {
                    PhosphorIcon(name: "ph-check", size: 20, color: Theme.unripe)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("On-device Core ML active")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundColor(Theme.ink)
                        Text("No Mac server or Wi-Fi required. Both WB-Off and WB-On models are bundled.")
                            .font(.system(size: 11))
                            .foregroundColor(Theme.muted)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Theme.card)
                .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1.5))

                Divider().background(Theme.ink)

                VStack(alignment: .leading, spacing: 6) {
                    Text("DEFAULT MODEL")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(Theme.muted)
                    Picker("Default model", selection: $selectedModelRaw) {
                        Text("MobileNetV2").tag(ClassifierModel.cnn.rawValue)
                        Text("SVM").tag(ClassifierModel.svm.rawValue)
                        Text("Random Forest").tag(ClassifierModel.forest.rawValue)
                    }
                    .pickerStyle(.segmented)
                    Text("Grad-CAM ('See why') is available for MobileNetV2 only.")
                        .font(.system(size: 11))
                        .foregroundColor(Theme.muted)
                }

                Divider().background(Theme.ink)

                Toggle(isOn: $whiteBalance) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("White balance")
                            .font(.system(size: 15, weight: .bold))
                            .foregroundColor(Theme.ink)
                        Text("Scale channels using the border color (default: Off).")
                            .font(.system(size: 11))
                            .foregroundColor(Theme.muted)
                    }
                }
                .tint(Theme.unripe)
            }
            .padding(16)
        }
        .background(Theme.paper.ignoresSafeArea())
        .navigationTitle("Settings")
        .navigationBarTitleDisplayMode(.inline)
    }
}
