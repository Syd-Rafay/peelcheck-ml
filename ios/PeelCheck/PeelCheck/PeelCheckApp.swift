import SwiftUI

enum AppTab: Hashable {
    case scan
    case history
    case about
}

@main
struct PeelCheckApp: App {
    @StateObject private var history = HistoryStore()
    @State private var selectedTab: AppTab = .scan

    init() {
        let appearance = UITabBarAppearance()
        appearance.configureWithOpaqueBackground()
        appearance.backgroundColor = UIColor(Theme.card)
        UITabBar.appearance().standardAppearance = appearance
        UITabBar.appearance().scrollEdgeAppearance = appearance
    }

    var body: some Scene {
        WindowGroup {
            TabView(selection: $selectedTab) {
                ScanFlowView(selectedTab: $selectedTab)
                    .tabItem {
                        Label("Scan", image: selectedTab == .scan ? "ph-camera-fill" : "ph-camera")
                    }
                    .tag(AppTab.scan)

                HistoryView(selectedTab: $selectedTab)
                    .tabItem {
                        Label("History", image: selectedTab == .history ? "ph-clock-counter-clockwise-fill" : "ph-clock-counter-clockwise")
                    }
                    .tag(AppTab.history)

                AboutSettingsView()
                    .tabItem {
                        Label("About", image: selectedTab == .about ? "ph-info-fill" : "ph-info")
                    }
                    .tag(AppTab.about)
            }
            .tint(Theme.ink)
            .environmentObject(history)
        }
    }
}
