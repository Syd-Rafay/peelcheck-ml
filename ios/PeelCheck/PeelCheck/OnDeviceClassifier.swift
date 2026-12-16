import CoreML
import CoreVideo
import Foundation
import UIKit

enum OnDeviceError: LocalizedError {
    case invalidImage
    case noForegroundFound
    case modelLoadFailed(String)
    case inferenceFailed(String)
    case emptyGradCAM

    var errorDescription: String? {
        switch self {
        case .invalidImage:
            return "Could not decode the selected image."
        case .noForegroundFound:
            return "No banana found. Place one banana on a plain light background and try again."
        case .modelLoadFailed(let msg):
            return "Could not load Core ML model: \(msg)"
        case .inferenceFailed(let msg):
            return "On-device inference failed: \(msg)"
        case .emptyGradCAM:
            return "Grad-CAM heatmap was empty for this image."
        }
    }
}

struct OnDevicePrediction {
    let predicted: RipenessClass
    let probabilities: [Double]
    let confidence: Double
    let whiteBalance: Bool
    let modelChoice: ClassifierModel
    let modelInputPNG: Data
    let heatmapPNG: Data?
    let overlayPNG: Data?
}

private struct BaselineBundle: Decodable {
    let off: BaselineVariant
    let wb: BaselineVariant
}

private struct BaselineVariant: Decodable {
    let svm: SVMParams
    let forest: ForestParams
}

private struct SVMParams: Decodable {
    let scaler_mean: [Double]
    let scaler_scale: [Double]
    let gamma: Double
    let support_vectors: [[Double]]
    let dual_coef: [[Double]]
    let intercept: [Double]
    let n_support: [Int]
}

private struct ForestParams: Decodable {
    let scaler_mean: [Double]
    let scaler_scale: [Double]
    let trees: [TreeParams]
}

private struct TreeParams: Decodable {
    let children_left: [Int]
    let children_right: [Int]
    let feature: [Int]
    let threshold: [Double]
    let probs: [[Double]]
}

final class OnDeviceClassifier {
    private var cachedNoWB: MLModel?
    private var cachedWB: MLModel?
    private var cachedBaselines: BaselineBundle?

    private func loadBaselines() throws -> BaselineBundle {
        if let cached = cachedBaselines { return cached }
        guard let url = Bundle.main.url(forResource: "PeelCheckBaselines", withExtension: "json") else {
            throw OnDeviceError.modelLoadFailed("Missing PeelCheckBaselines.json in app bundle.")
        }
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode(BaselineBundle.self, from: data)
        cachedBaselines = decoded
        return decoded
    }

    private func loadModel(whiteBalance: Bool) throws -> MLModel {
        if whiteBalance, let cached = cachedWB { return cached }
        if !whiteBalance, let cached = cachedNoWB { return cached }

        let name = whiteBalance ? "PeelCheckCNN_WB" : "PeelCheckCNN"
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc")
                ?? Bundle.main.url(forResource: name, withExtension: "mlpackage") else {
            throw OnDeviceError.modelLoadFailed("Missing \(name) in app bundle.")
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all
        do {
            let model = try MLModel(contentsOf: url, configuration: config)
            if whiteBalance { cachedWB = model } else { cachedNoWB = model }
            return model
        } catch {
            throw OnDeviceError.modelLoadFailed(error.localizedDescription)
        }
    }

    func predict(
        image: UIImage,
        modelChoice: ClassifierModel = .cnn,
        whiteBalance: Bool
    ) throws -> OnDevicePrediction {
        let upright = uprightImage(image)
        let balanced = whiteBalance ? applyBorderWhiteBalance(upright) : upright
        let paddedRGB = padTo224WhiteSquare(balanced)

        // Extract 224x224 RGBA bytes and build foreground mask matching src/preprocess.py
        var rgba = extractRGBABytes(from: paddedRGB, width: 224, height: 224)
        let mask = try computeBananaMask(rgba: rgba, width: 224, height: 224)

        // Check non-empty foreground (>= 1% of 224x224)
        let fgCount = mask.reduce(0) { $0 + ($1 ? 1 : 0) }
        if Double(fgCount) / Double(224 * 224) < 0.01 {
            throw OnDeviceError.noForegroundFound
        }

        // Apply mask: set background pixels to pure white (255, 255, 255)
        for i in 0..<(224 * 224) {
            if !mask[i] {
                let idx = i * 4
                rgba[idx] = 255
                rgba[idx + 1] = 255
                rgba[idx + 2] = 255
                rgba[idx + 3] = 255
            }
        }

        let modelInputImage = imageFromRGBABytes(rgba, width: 224, height: 224)
        guard let inputPNG = modelInputImage.pngData() else {
            throw OnDeviceError.inferenceFailed("Failed to encode model input PNG.")
        }

        if modelChoice != .cnn {
            let feats = extractForegroundFeatures(rgba: rgba, mask: mask)
            let bundle = try loadBaselines()
            let variant = whiteBalance ? bundle.wb : bundle.off
            let (predicted, probs): (RipenessClass, [Double])
            if modelChoice == .svm {
                (predicted, probs) = runSVM(features: feats, params: variant.svm)
            } else {
                (predicted, probs) = runForest(features: feats, params: variant.forest)
            }
            return OnDevicePrediction(
                predicted: predicted,
                probabilities: probs,
                confidence: probs[predicted.index],
                whiteBalance: whiteBalance,
                modelChoice: modelChoice,
                modelInputPNG: inputPNG,
                heatmapPNG: nil,
                overlayPNG: nil
            )
        }

        let pixelBuffer = try makePixelBuffer(fromRGBA: rgba, width: 224, height: 224)

        let model = try loadModel(whiteBalance: whiteBalance)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer)
        ])
        let output: MLFeatureProvider
        do {
            output = try model.prediction(from: provider)
        } catch {
            throw OnDeviceError.inferenceFailed(error.localizedDescription)
        }

        guard let logitsArray = output.featureValue(for: "logits")?.multiArrayValue,
              let camArray = output.featureValue(for: "cam_maps")?.multiArrayValue else {
            throw OnDeviceError.inferenceFailed("Unexpected Core ML output tensors.")
        }

        let logits = (0..<3).map { logitsArray[$0].doubleValue }
        let maxLogit = logits.max() ?? 0
        let exps = logits.map { exp($0 - maxLogit) }
        let sumExp = exps.reduce(0, +)
        let probs = exps.map { $0 / sumExp }

        let predIdx = probs.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        let predicted = RipenessClass.allCases[predIdx]

        // Upsample 7x7 cam_maps[0, predIdx, :, :] -> 224x224 bilinearly
        var cam7x7 = [Double](repeating: 0, count: 49)
        for y in 0..<7 {
            for x in 0..<7 {
                let offset = predIdx * 49 + y * 7 + x
                cam7x7[y * 7 + x] = max(0.0, camArray[offset].doubleValue)
            }
        }

        let heatmap224 = upsample7x7To224(cam7x7)
        guard let maxCam = heatmap224.max(), maxCam > 0 else {
            throw OnDeviceError.emptyGradCAM
        }
        let normCam = heatmap224.map { $0 / maxCam }

        let (heatmapImg, overlayImg) = renderGradCAMImages(
            baseRGBA: rgba,
            heatmap: normCam,
            alpha: 0.45
        )

        guard let heatPNG = heatmapImg.pngData(),
              let overPNG = overlayImg.pngData() else {
            throw OnDeviceError.inferenceFailed("Failed to encode output PNGs.")
        }

        return OnDevicePrediction(
            predicted: predicted,
            probabilities: probs,
            confidence: probs[predIdx],
            whiteBalance: whiteBalance,
            modelChoice: .cnn,
            modelInputPNG: inputPNG,
            heatmapPNG: heatPNG,
            overlayPNG: overPNG
        )
    }

    // MARK: - Tabular Baselines (SVM & Random Forest, ported from src/baselines.py)

    private func rgbToPillowHSV(r: Int, g: Int, b: Int) -> (Double, Double, Double) {
        let maxC = max(r, max(g, b))
        let minC = min(r, min(g, b))
        let v = Double(maxC)
        if maxC == 0 {
            return (0.0, 0.0, 0.0)
        }
        let delta = maxC - minC
        let s = Double(delta * 255 / maxC)
        if delta == 0 {
            return (0.0, s, v)
        }
        let hFloat: Double
        if r == maxC {
            hFloat = Double(g - b) / Double(delta)
        } else if g == maxC {
            hFloat = 2.0 + Double(b - r) / Double(delta)
        } else {
            hFloat = 4.0 + Double(r - g) / Double(delta)
        }
        var h = Int((hFloat * 255.0 / 6.0).rounded(.towardZero))
        if h < 0 { h += 255 }
        return (Double(h % 256), s, v)
    }

    private func extractForegroundFeatures(rgba: [UInt8], mask: [Bool]) -> [Double] {
        var sum = [Double](repeating: 0, count: 6)
        var sumSq = [Double](repeating: 0, count: 6)
        var darkCount = 0
        var n = 0

        for i in 0..<(224 * 224) {
            if !mask[i] { continue }
            let idx = i * 4
            let r = Int(rgba[idx])
            let g = Int(rgba[idx + 1])
            let b = Int(rgba[idx + 2])
            let (h, s, v) = rgbToPillowHSV(r: r, g: g, b: b)

            let vals = [Double(r), Double(g), Double(b), h, s, v]
            for c in 0..<6 {
                sum[c] += vals[c]
                sumSq[c] += vals[c] * vals[c]
            }
            if v < 80.0 {
                darkCount += 1
            }
            n += 1
        }

        let count = Double(max(n, 1))
        var means = [Double](repeating: 0, count: 6)
        var stds = [Double](repeating: 0, count: 6)
        for c in 0..<6 {
            let m = sum[c] / count
            means[c] = m
            stds[c] = sqrt(max(0.0, (sumSq[c] / count) - m * m))
        }
        return means + stds + [Double(darkCount) / count]
    }

    private func standardize(_ x: [Double], mean: [Double], scale: [Double]) -> [Double] {
        (0..<x.count).map { (x[$0] - mean[$0]) / scale[$0] }
    }

    private func runSVM(features: [Double], params: SVMParams) -> (RipenessClass, [Double]) {
        let z = standardize(features, mean: params.scaler_mean, scale: params.scaler_scale)
        let nSV = params.support_vectors.count
        var kValues = [Double](repeating: 0, count: nSV)
        for i in 0..<nSV {
            let sv = params.support_vectors[i]
            var sqDist = 0.0
            for j in 0..<z.count {
                let d = z[j] - sv[j]
                sqDist += d * d
            }
            kValues[i] = exp(-params.gamma * sqDist)
        }

        var starts = [0, 0, 0]
        starts[1] = params.n_support[0]
        starts[2] = params.n_support[0] + params.n_support[1]

        // 3 pairwise one-vs-one decisions: (0 vs 1), (0 vs 2), (1 vs 2)
        var dec = [Double](repeating: 0, count: 3)
        var votes = [0, 0, 0]
        var p = 0
        for i in 0..<3 {
            for j in (i + 1)..<3 {
                var sum = params.intercept[p]
                let si = starts[i], ci = params.n_support[i]
                let sj = starts[j], cj = params.n_support[j]
                for k in 0..<ci {
                    sum += params.dual_coef[j - 1][si + k] * kValues[si + k]
                }
                for k in 0..<cj {
                    sum += params.dual_coef[i][sj + k] * kValues[sj + k]
                }
                dec[p] = sum
                if sum > 0 { votes[i] += 1 } else { votes[j] += 1 }
                p += 1
            }
        }

        let predIdx = votes.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        let classScores = [
            dec[0] + dec[1],
            -dec[0] + dec[2],
            -dec[1] - dec[2],
        ]
        let maxScore = classScores.max() ?? 0
        let exps = classScores.map { exp($0 - maxScore) }
        let sumExp = exps.reduce(0, +)
        let probs = exps.map { $0 / sumExp }
        return (RipenessClass.allCases[predIdx], probs)
    }

    private func runForest(features: [Double], params: ForestParams) -> (RipenessClass, [Double]) {
        let z = standardize(features, mean: params.scaler_mean, scale: params.scaler_scale)
        var avg = [0.0, 0.0, 0.0]
        for tree in params.trees {
            var node = 0
            while tree.children_left[node] != -1 {
                let feat = tree.feature[node]
                if z[feat] <= tree.threshold[node] {
                    node = tree.children_left[node]
                } else {
                    node = tree.children_right[node]
                }
            }
            let leafProbs = tree.probs[node]
            for c in 0..<3 {
                avg[c] += leafProbs[c]
            }
        }
        let nTrees = Double(max(params.trees.count, 1))
        let probs = avg.map { $0 / nTrees }
        let predIdx = probs.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        return (RipenessClass.allCases[predIdx], probs)
    }

    // MARK: - Preprocessing (ported from src/preprocess.py)

    private func uprightImage(_ image: UIImage) -> UIImage {
        if image.imageOrientation == .up, image.cgImage != nil {
            return image
        }
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: image.size, format: format)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }
    }

    private func applyBorderWhiteBalance(_ image: UIImage) -> UIImage {
        let w = Int(image.size.width)
        let h = Int(image.size.height)
        guard w > 1, h > 1 else { return image }

        var rgba = extractRGBABytes(from: image, width: w, height: h)
        var borderR = [UInt8]()
        var borderG = [UInt8]()
        var borderB = [UInt8]()
        borderR.reserveCapacity(2 * w + 2 * h)
        borderG.reserveCapacity(2 * w + 2 * h)
        borderB.reserveCapacity(2 * w + 2 * h)

        for x in 0..<w {
            let top = x * 4
            let bot = ((h - 1) * w + x) * 4
            borderR.append(rgba[top]); borderG.append(rgba[top + 1]); borderB.append(rgba[top + 2])
            borderR.append(rgba[bot]); borderG.append(rgba[bot + 1]); borderB.append(rgba[bot + 2])
        }
        for y in 0..<h {
            let left = (y * w) * 4
            let right = (y * w + (w - 1)) * 4
            borderR.append(rgba[left]); borderG.append(rgba[left + 1]); borderB.append(rgba[left + 2])
            borderR.append(rgba[right]); borderG.append(rgba[right + 1]); borderB.append(rgba[right + 2])
        }

        func median(_ arr: [UInt8]) -> Double {
            let s = arr.sorted()
            let mid = s.count / 2
            if s.count % 2 == 0 {
                return (Double(s[mid - 1]) + Double(s[mid])) / 2.0
            }
            return Double(s[mid])
        }

        let scaleR = 255.0 / max(median(borderR), 1.0)
        let scaleG = 255.0 / max(median(borderG), 1.0)
        let scaleB = 255.0 / max(median(borderB), 1.0)

        for i in 0..<(w * h) {
            let idx = i * 4
            rgba[idx] = UInt8(min(255.0, max(0.0, Double(rgba[idx]) * scaleR)))
            rgba[idx + 1] = UInt8(min(255.0, max(0.0, Double(rgba[idx + 1]) * scaleG)))
            rgba[idx + 2] = UInt8(min(255.0, max(0.0, Double(rgba[idx + 2]) * scaleB)))
        }
        return imageFromRGBABytes(rgba, width: w, height: h)
    }

    private func padTo224WhiteSquare(_ image: UIImage) -> UIImage {
        let target = CGSize(width: 224, height: 224)
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: target, format: format)
        return renderer.image { ctx in
            UIColor.white.setFill()
            ctx.fill(CGRect(origin: .zero, size: target))
            let scale = min(224.0 / image.size.width, 224.0 / image.size.height)
            let drawW = image.size.width * scale
            let drawH = image.size.height * scale
            let drawX = (224.0 - drawW) / 2.0
            let drawY = (224.0 - drawH) / 2.0
            image.draw(in: CGRect(x: drawX, y: drawY, width: drawW, height: drawH))
        }
    }

    private func computeBananaMask(rgba: [UInt8], width w: Int, height h: Int) throws -> [Bool] {
        var mask = [Bool](repeating: false, count: w * h)
        for i in 0..<(w * h) {
            let idx = i * 4
            let minChannel = min(rgba[idx], min(rgba[idx + 1], rgba[idx + 2]))
            mask[i] = minChannel < 215
        }

        // Opening (3x3): erode then dilate
        mask = morph(mask, width: w, height: h, radius: 1, isDilate: false)
        mask = morph(mask, width: w, height: h, radius: 1, isDilate: true)

        // Closing (5x5): dilate then erode
        mask = morph(mask, width: w, height: h, radius: 2, isDilate: true)
        mask = morph(mask, width: w, height: h, radius: 2, isDilate: false)

        // Connected components (4-connected): keep largest blob
        var labels = [Int](repeating: 0, count: w * h)
        var currentLabel = 0
        var bestLabel = 0
        var bestSize = 0
        var queue = [Int]()
        queue.reserveCapacity(4096)

        for start in 0..<(w * h) {
            if !mask[start] || labels[start] != 0 { continue }
            currentLabel += 1
            labels[start] = currentLabel
            queue.removeAll(keepingCapacity: true)
            queue.append(start)
            var head = 0
            while head < queue.count {
                let p = queue[head]
                head += 1
                let px = p % w
                let py = p / w
                if px > 0 {
                    let n = p - 1
                    if mask[n] && labels[n] == 0 { labels[n] = currentLabel; queue.append(n) }
                }
                if px + 1 < w {
                    let n = p + 1
                    if mask[n] && labels[n] == 0 { labels[n] = currentLabel; queue.append(n) }
                }
                if py > 0 {
                    let n = p - w
                    if mask[n] && labels[n] == 0 { labels[n] = currentLabel; queue.append(n) }
                }
                if py + 1 < h {
                    let n = p + w
                    if mask[n] && labels[n] == 0 { labels[n] = currentLabel; queue.append(n) }
                }
            }
            if queue.count > bestSize {
                bestSize = queue.count
                bestLabel = currentLabel
            }
        }

        guard bestLabel > 0 else {
            throw OnDeviceError.noForegroundFound
        }

        var largest = [Bool](repeating: false, count: w * h)
        for i in 0..<(w * h) {
            largest[i] = (labels[i] == bestLabel)
        }

        // Fill holes: flood-fill background from all 4 borders
        var exterior = [Bool](repeating: false, count: w * h)
        queue.removeAll(keepingCapacity: true)
        for x in 0..<w {
            if !largest[x] { exterior[x] = true; queue.append(x) }
            let bot = (h - 1) * w + x
            if !largest[bot] && !exterior[bot] { exterior[bot] = true; queue.append(bot) }
        }
        for y in 0..<h {
            let left = y * w
            if !largest[left] && !exterior[left] { exterior[left] = true; queue.append(left) }
            let right = y * w + (w - 1)
            if !largest[right] && !exterior[right] { exterior[right] = true; queue.append(right) }
        }
        var head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            let px = p % w
            let py = p / w
            if px > 0 {
                let n = p - 1
                if !largest[n] && !exterior[n] { exterior[n] = true; queue.append(n) }
            }
            if px + 1 < w {
                let n = p + 1
                if !largest[n] && !exterior[n] { exterior[n] = true; queue.append(n) }
            }
            if py > 0 {
                let n = p - w
                if !largest[n] && !exterior[n] { exterior[n] = true; queue.append(n) }
            }
            if py + 1 < h {
                let n = p + w
                if !largest[n] && !exterior[n] { exterior[n] = true; queue.append(n) }
            }
        }

        for i in 0..<(w * h) {
            largest[i] = !exterior[i]
        }
        return largest
    }

    private func morph(_ input: [Bool], width w: Int, height h: Int, radius r: Int, isDilate: Bool) -> [Bool] {
        var out = [Bool](repeating: !isDilate, count: w * h)
        for y in 0..<h {
            let y0 = max(0, y - r)
            let y1 = min(h - 1, y + r)
            for x in 0..<w {
                let x0 = max(0, x - r)
                let x1 = min(w - 1, x + r)
                var val = !isDilate
                outer: for ny in y0...y1 {
                    let row = ny * w
                    for nx in x0...x1 {
                        if input[row + nx] == isDilate {
                            val = isDilate
                            break outer
                        }
                    }
                }
                out[y * w + x] = val
            }
        }
        return out
    }

    // MARK: - Grad-CAM upsampling & jet colormap

    private func upsample7x7To224(_ cam7: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: 224 * 224)
        // Match PyTorch align_corners=False bilinear scaling: src = (dst + 0.5) * 7 / 224 - 0.5
        for y in 0..<224 {
            let sy = (Double(y) + 0.5) * 7.0 / 224.0 - 0.5
            let y0 = max(0, min(6, Int(floor(sy))))
            let y1 = max(0, min(6, y0 + 1))
            let fy = max(0.0, min(1.0, sy - Double(y0)))
            for x in 0..<224 {
                let sx = (Double(x) + 0.5) * 7.0 / 224.0 - 0.5
                let x0 = max(0, min(6, Int(floor(sx))))
                let x1 = max(0, min(6, x0 + 1))
                let fx = max(0.0, min(1.0, sx - Double(x0)))

                let v00 = cam7[y0 * 7 + x0]
                let v01 = cam7[y0 * 7 + x1]
                let v10 = cam7[y1 * 7 + x0]
                let v11 = cam7[y1 * 7 + x1]

                let top = v00 * (1.0 - fx) + v01 * fx
                let bot = v10 * (1.0 - fx) + v11 * fx
                out[y * 224 + x] = top * (1.0 - fy) + bot * fy
            }
        }
        return out
    }

    private func jetColor(_ v: Double) -> (Double, Double, Double) {
        let x = max(0.0, min(1.0, v))
        let r = max(0.0, min(1.0, min(4.0 * x - 1.5, -4.0 * x + 4.5)))
        let g = max(0.0, min(1.0, min(4.0 * x - 0.5, -4.0 * x + 3.5)))
        let b = max(0.0, min(1.0, min(4.0 * x + 0.5, -4.0 * x + 2.5)))
        return (r * 255.0, g * 255.0, b * 255.0)
    }

    private func renderGradCAMImages(baseRGBA: [UInt8], heatmap: [Double], alpha: Double) -> (UIImage, UIImage) {
        var heatRGBA = [UInt8](repeating: 255, count: 224 * 224 * 4)
        var overRGBA = [UInt8](repeating: 255, count: 224 * 224 * 4)

        for i in 0..<(224 * 224) {
            let (jr, jg, jb) = jetColor(heatmap[i])
            let idx = i * 4
            heatRGBA[idx] = UInt8(jr)
            heatRGBA[idx + 1] = UInt8(jg)
            heatRGBA[idx + 2] = UInt8(jb)

            overRGBA[idx] = UInt8(min(255.0, max(0.0, (1.0 - alpha) * Double(baseRGBA[idx]) + alpha * jr)))
            overRGBA[idx + 1] = UInt8(min(255.0, max(0.0, (1.0 - alpha) * Double(baseRGBA[idx + 1]) + alpha * jg)))
            overRGBA[idx + 2] = UInt8(min(255.0, max(0.0, (1.0 - alpha) * Double(baseRGBA[idx + 2]) + alpha * jb)))
        }
        return (
            imageFromRGBABytes(heatRGBA, width: 224, height: 224),
            imageFromRGBABytes(overRGBA, width: 224, height: 224)
        )
    }

    // MARK: - CoreGraphics / CVPixelBuffer helpers

    private func extractRGBABytes(from image: UIImage, width w: Int, height h: Int) -> [UInt8] {
        var bytes = [UInt8](repeating: 255, count: w * h * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        if let ctx = CGContext(
            data: &bytes,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ), let cg = image.cgImage {
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return bytes
    }

    private func imageFromRGBABytes(_ bytes: [UInt8], width w: Int, height h: Int) -> UIImage {
        let data = Data(bytes)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        if let provider = CGDataProvider(data: data as CFData),
           let cg = CGImage(
               width: w,
               height: h,
               bitsPerComponent: 8,
               bitsPerPixel: 32,
               bytesPerRow: w * 4,
               space: colorSpace,
               bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
               provider: provider,
               decode: nil,
               shouldInterpolate: true,
               intent: .defaultIntent
           ) {
            return UIImage(cgImage: cg)
        }
        return UIImage()
    }

    private func makePixelBuffer(fromRGBA rgba: [UInt8], width w: Int, height h: Int) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ] as CFDictionary
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs, &buffer
        )
        guard status == kCVReturnSuccess, let pb = buffer else {
            throw OnDeviceError.inferenceFailed("Could not allocate CVPixelBuffer.")
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        if let base = CVPixelBufferGetBaseAddress(pb) {
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let dst = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<h {
                let srcRow = y * w * 4
                let dstRow = y * bpr
                for x in 0..<w {
                    let s = srcRow + x * 4
                    let d = dstRow + x * 4
                    dst[d] = rgba[s + 2]     // B
                    dst[d + 1] = rgba[s + 1] // G
                    dst[d + 2] = rgba[s]     // R
                    dst[d + 3] = 255         // A
                }
            }
        }
        return pb
    }
}
