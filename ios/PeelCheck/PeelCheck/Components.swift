import SwiftUI

enum Theme {
    static let paper = Color(hex: 0xF6F1E3)
    static let card = Color(hex: 0xFFFDF6)
    static let ink = Color(hex: 0x1C1B17)
    static let muted = Color(hex: 0x5E5A4E)
    static let unripe = Color(hex: 0x5F8F3A)
    static let semi = Color(hex: 0xE3B21C)
    static let ripe = Color(hex: 0xFFD83D)
    static let spot = Color(hex: 0x6B4226)
    static let trackBg = Color(hex: 0xE4DFD1)

    static func color(for stage: RipenessClass) -> Color {
        switch stage {
        case .unripe: return unripe
        case .semiRipe: return semi
        case .ripe: return ripe
        }
    }
}

extension Color {
    init(hex: UInt32) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(red: r, green: g, blue: b)
    }
}

struct PhosphorIcon: View {
    let name: String
    var size: CGFloat = 22
    var color: Color = Theme.ink

    var body: some View {
        Image(name)
            .resizable()
            .renderingMode(.template)
            .scaledToFit()
            .frame(width: size, height: size)
            .foregroundColor(color)
    }
}

struct HardCardModifier: ViewModifier {
    var radius: CGFloat = 16
    var shadowOffset: CGFloat = 3

    func body(content: Content) -> some View {
        content
            .background(Theme.card)
            .clipShape(RoundedRectangle(cornerRadius: radius))
            .overlay(
                RoundedRectangle(cornerRadius: radius)
                    .stroke(Theme.ink, lineWidth: 1.5)
            )
            .background(
                RoundedRectangle(cornerRadius: radius)
                    .fill(Theme.ink)
                    .offset(x: shadowOffset, y: shadowOffset)
            )
    }
}

extension View {
    func hardCard(radius: CGFloat = 16, shadow: CGFloat = 3) -> some View {
        modifier(HardCardModifier(radius: radius, shadowOffset: shadow))
    }
}

struct PrimaryButtonStyle: ButtonStyle {
    var disabled: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 15, weight: .bold))
            .foregroundColor(Theme.paper)
            .frame(maxWidth: .infinity, minHeight: 52)
            .background(disabled ? Theme.muted : Theme.ink)
            .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1.5))
            .offset(
                x: configuration.isPressed ? 2 : 0,
                y: configuration.isPressed ? 2 : 0
            )
    }
}

struct SecondaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 15, weight: .bold))
            .foregroundColor(Theme.ink)
            .frame(maxWidth: .infinity, minHeight: 52)
            .background(Theme.card)
            .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1.5))
            .offset(
                x: configuration.isPressed ? 2 : 0,
                y: configuration.isPressed ? 2 : 0
            )
    }
}

struct PLUSticker: View {
    let stage: RipenessClass
    var small: Bool = false

    var body: some View {
        VStack(spacing: small ? 0 : 1) {
            if !small {
                Text(stage.displayName)
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(Theme.ink)
            }
            Text("\(stage.index)")
                .font(.system(size: small ? 14 : 22, weight: .bold, design: .monospaced))
                .foregroundColor(Theme.ink)
        }
        .frame(width: small ? 36 : 86, height: small ? 25 : 58)
        .background(Theme.color(for: stage))
        .clipShape(Capsule())
        .overlay(Capsule().stroke(Theme.ink, lineWidth: 1.5))
        .background(
            Capsule()
                .fill(Theme.ink)
                .offset(x: small ? 0 : 2, y: small ? 0 : 2)
        )
        .rotationEffect(.degrees(-4))
    }
}

struct RipenessRuler: View {
    let activeIndex: Int

    private var pointerFraction: CGFloat {
        switch activeIndex {
        case 0: return 0.08
        case 1: return 0.50
        default: return 0.92
        }
    }

    var body: some View {
        VStack(spacing: 8) {
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    LinearGradient(
                        colors: [Theme.unripe, Theme.semi, Theme.ripe, Theme.spot],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                    .frame(height: 12)
                    .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))

                    VStack(spacing: 0) {
                        Rectangle()
                            .fill(Theme.ink)
                            .frame(width: 9, height: 4)
                        Rectangle()
                            .fill(Theme.ink)
                            .frame(width: 3, height: 20)
                    }
                    .offset(x: max(0, min(geo.size.width - 9, geo.size.width * pointerFraction - 4.5)), y: -3)
                }
            }
            .frame(height: 22)

            HStack {
                Text("0 UNRIPE")
                Spacer()
                Text("1 SEMI-RIPE")
                Spacer()
                Text("2 RIPE")
            }
            .font(.system(size: 9, weight: .bold, design: .monospaced))
            .foregroundColor(Theme.ink)
        }
    }
}

struct ProbabilityBars: View {
    let probabilities: [Double] // [unripe, semi-ripe, ripe]

    var body: some View {
        VStack(spacing: 10) {
            ForEach(RipenessClass.allCases) { stage in
                let value = stage.index < probabilities.count ? probabilities[stage.index] : 0.0
                let clamped = max(0.0, min(1.0, value))
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("\(stage.index) ")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                        + Text(stage.displayName)
                            .font(.system(size: 12, weight: .medium))
                        Spacer()
                        Text("\(Int((clamped * 100).rounded()))%")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                    }
                    .foregroundColor(Theme.ink)

                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle()
                                .fill(Theme.trackBg)
                            Rectangle()
                                .fill(Theme.color(for: stage))
                                .frame(width: geo.size.width * clamped)
                        }
                        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1))
                    }
                    .frame(height: 8)
                }
            }
        }
    }
}

struct ScanFrameBrackets: View {
    var body: some View {
        GeometryReader { geo in
            let len: CGFloat = 22
            let inset: CGFloat = 10
            Path { p in
                // Top-left
                p.move(to: CGPoint(x: inset, y: inset + len))
                p.addLine(to: CGPoint(x: inset, y: inset))
                p.addLine(to: CGPoint(x: inset + len, y: inset))
                // Top-right
                p.move(to: CGPoint(x: geo.size.width - inset - len, y: inset))
                p.addLine(to: CGPoint(x: geo.size.width - inset, y: inset))
                p.addLine(to: CGPoint(x: geo.size.width - inset, y: inset + len))
                // Bottom-left
                p.move(to: CGPoint(x: inset, y: geo.size.height - inset - len))
                p.addLine(to: CGPoint(x: inset, y: geo.size.height - inset))
                p.addLine(to: CGPoint(x: inset + len, y: geo.size.height - inset))
                // Bottom-right
                p.move(to: CGPoint(x: geo.size.width - inset - len, y: geo.size.height - inset))
                p.addLine(to: CGPoint(x: geo.size.width - inset, y: geo.size.height - inset))
                p.addLine(to: CGPoint(x: geo.size.width - inset, y: geo.size.height - inset - len))
            }
            .stroke(Theme.ink, lineWidth: 2)
        }
    }
}
