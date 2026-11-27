import Foundation
import ZIPFoundation
import simd

public final class SOGSV2SceneWriter: SplatSceneWriter {
    public enum Error: Swift.Error {
        case cannotDetermineOutputFormat
        case unsupportedOutputURL(URL)
        case tooManySphericalHarmonicPalettes(Int)
    }

    private struct Asset: Encodable {
        let generator = "MetalSplatter"
    }

    private struct Document: Encodable {
        let version = 2
        let asset = Asset()
        let count: Int
        let antialias: Bool?
        let means: SOGSMeansInfoV2
        let scales: SOGSScalesInfoV2
        let quats: SOGSQuatsInfoV2
        let sh0: SOGSH0InfoV2
        let shN: SOGSSHNInfoV2?
    }

    private struct TextureDimensions {
        let width: Int
        let height: Int

        var byteCount: Int {
            width * height * 4
        }
    }

    private struct QuantizedPoint {
        let shCoefficients: [SIMD3<Float>]
        let positionEncoded: SIMD3<Float>
    }

    private struct QuantizedPaletteEntry: Hashable {
        let bytes: Data
    }

    private struct FilePayload {
        let name: String
        let data: Data
    }

    private let antialias: Bool
    private var outputURL: URL?
    private var points: [SplatScenePoint]?

    public init(antialias: Bool = false) {
        self.antialias = antialias
    }

    public func setOutputURL(_ url: URL) {
        outputURL = url
    }

    public func write(_ points: [SplatScenePoint]) throws {
        try SplatDataValidator.validatePoints(points)
        if self.points == nil {
            self.points = points
        } else {
            self.points?.append(contentsOf: points)
        }
    }

    public func close() throws {
        guard let outputURL, let points else { return }
        try writeScene(points, to: outputURL)
    }

    public func writeScene(_ points: [SplatScenePoint], to url: URL) throws {
        try SplatDataValidator.validatePoints(points)

        let payloads = try buildPayloads(for: points)
        switch try resolvedOutputKind(for: url) {
        case .archive:
            try writeArchive(payloads, to: url)
        case .directory:
            try writeDirectory(payloads, metaURL: url)
        }
    }

    private enum OutputKind {
        case archive
        case directory
    }

    private func resolvedOutputKind(for url: URL) throws -> OutputKind {
        let ext = url.pathExtension.lowercased()
        if ext == "sog" {
            return .archive
        }
        if ext == "json", url.lastPathComponent.lowercased() == "meta.json" {
            return .directory
        }
        if ext.isEmpty {
            throw Error.cannotDetermineOutputFormat
        }
        throw Error.unsupportedOutputURL(url)
    }

    private func buildPayloads(for points: [SplatScenePoint]) throws -> [FilePayload] {
        let baseDimensions = Self.makeBaseTextureDimensions(pointCount: max(points.count, 1))
        let normalizedCoefficientCount = Self.normalizedSphericalHarmonicCount(
            points.map { $0.color.asSphericalHarmonic.count }.max() ?? 1
        )
        let quantizedPoints = points.map { point in
            QuantizedPoint(
                shCoefficients: Self.paddedSphericalHarmonics(point.color.asSphericalHarmonic, count: normalizedCoefficientCount),
                positionEncoded: SIMD3<Float>(
                    Self.sogEncodeLog(point.position.x),
                    Self.sogEncodeLog(point.position.y),
                    Self.sogEncodeLog(point.position.z)
                )
            )
        }

        let meansTextures = buildMeansTextures(from: quantizedPoints, dimensions: baseDimensions)
        let scalesTexture = buildScalesTexture(from: points, dimensions: baseDimensions)
        let quatsTexture = buildQuatsTexture(from: points, dimensions: baseDimensions)
        let sh0Codebook = SH0Codebook(fitting: quantizedPoints)
        let sh0Texture = buildSH0Texture(from: points, quantizedPoints: quantizedPoints, codebook: sh0Codebook, dimensions: baseDimensions)
        let shNTextures = try buildSHNTextures(from: quantizedPoints, dimensions: baseDimensions)

        let document = Document(
            count: points.count,
            antialias: antialias ? true : nil,
            means: SOGSMeansInfoV2(mins: meansTextures.mins, maxs: meansTextures.maxs, files: ["means_l.webp", "means_u.webp"]),
            scales: SOGSScalesInfoV2(codebook: Self.scaleCodebook, mins: nil, maxs: nil, files: ["scales.webp"]),
            quats: SOGSQuatsInfoV2(files: ["quats.webp"]),
            sh0: SOGSH0InfoV2(codebook: sh0Codebook.values, mins: nil, maxs: nil, files: ["sh0.webp"]),
            shN: shNTextures?.metadata
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let metaData = try encoder.encode(document)

        var payloads = [
            FilePayload(name: "meta.json", data: metaData),
            FilePayload(name: "means_l.webp", data: try WebPEncoder.encodeLosslessRGBA(meansTextures.lowerBytes, width: baseDimensions.width, height: baseDimensions.height)),
            FilePayload(name: "means_u.webp", data: try WebPEncoder.encodeLosslessRGBA(meansTextures.upperBytes, width: baseDimensions.width, height: baseDimensions.height)),
            FilePayload(name: "scales.webp", data: try WebPEncoder.encodeLosslessRGBA(scalesTexture, width: baseDimensions.width, height: baseDimensions.height)),
            FilePayload(name: "quats.webp", data: try WebPEncoder.encodeLosslessRGBA(quatsTexture, width: baseDimensions.width, height: baseDimensions.height)),
            FilePayload(name: "sh0.webp", data: try WebPEncoder.encodeLosslessRGBA(sh0Texture, width: baseDimensions.width, height: baseDimensions.height))
        ]

        if let shNTextures {
            payloads.append(FilePayload(
                name: "shN_centroids.webp",
                data: try WebPEncoder.encodeLosslessRGBA(
                    shNTextures.centroids,
                    width: shNTextures.centroidDimensions.width,
                    height: shNTextures.centroidDimensions.height
                )
            ))
            payloads.append(FilePayload(
                name: "shN_labels.webp",
                data: try WebPEncoder.encodeLosslessRGBA(
                    shNTextures.labels,
                    width: baseDimensions.width,
                    height: baseDimensions.height
                )
            ))
        }

        return payloads
    }

    private func buildMeansTextures(from points: [QuantizedPoint], dimensions: TextureDimensions) -> (lowerBytes: Data, upperBytes: Data, mins: [Float], maxs: [Float]) {
        var minVec = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxVec = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        if points.isEmpty {
            minVec = .zero
            maxVec = .zero
        } else {
            for point in points {
                minVec = simd_min(minVec, point.positionEncoded)
                maxVec = simd_max(maxVec, point.positionEncoded)
            }
        }
        let mins: [Float] = [minVec.x, minVec.y, minVec.z]
        let maxs: [Float] = [maxVec.x, maxVec.y, maxVec.z]

        var lowerBytes = Data(repeating: 0, count: dimensions.byteCount)
        var upperBytes = Data(repeating: 0, count: dimensions.byteCount)

        lowerBytes.withUnsafeMutableBytes { loRaw in
            upperBytes.withUnsafeMutableBytes { hiRaw in
                guard let loPtr = loRaw.bindMemory(to: UInt8.self).baseAddress,
                      let hiPtr = hiRaw.bindMemory(to: UInt8.self).baseAddress else { return }
                for (index, point) in points.enumerated() {
                    let encoded = point.positionEncoded
                    let qx = Self.quantizePositionComponent(encoded.x, minValue: minVec.x, maxValue: maxVec.x)
                    let qy = Self.quantizePositionComponent(encoded.y, minValue: minVec.y, maxValue: maxVec.y)
                    let qz = Self.quantizePositionComponent(encoded.z, minValue: minVec.z, maxValue: maxVec.z)

                    let baseOffset = index * 4
                    loPtr[baseOffset + 0] = UInt8(qx & 0xFF)
                    hiPtr[baseOffset + 0] = UInt8(qx >> 8)
                    loPtr[baseOffset + 1] = UInt8(qy & 0xFF)
                    hiPtr[baseOffset + 1] = UInt8(qy >> 8)
                    loPtr[baseOffset + 2] = UInt8(qz & 0xFF)
                    hiPtr[baseOffset + 2] = UInt8(qz >> 8)
                    loPtr[baseOffset + 3] = 255
                    hiPtr[baseOffset + 3] = 255
                }
            }
        }

        return (lowerBytes, upperBytes, mins, maxs)
    }

    private func buildScalesTexture(from points: [SplatScenePoint], dimensions: TextureDimensions) -> Data {
        var data = Data(repeating: 0, count: dimensions.byteCount)
        for (index, point) in points.enumerated() {
            let exponent = point.scale.asExponent
            let baseOffset = index * 4
            data[baseOffset + 0] = Self.encodeScale(exponent.x)
            data[baseOffset + 1] = Self.encodeScale(exponent.y)
            data[baseOffset + 2] = Self.encodeScale(exponent.z)
            data[baseOffset + 3] = 255
        }
        return data
    }

    private func buildQuatsTexture(from points: [SplatScenePoint], dimensions: TextureDimensions) -> Data {
        var data = Data(repeating: 0, count: dimensions.byteCount)
        for (index, point) in points.enumerated() {
            let encoded = Self.encodeQuaternion(point.rotation)
            let baseOffset = index * 4
            data[baseOffset + 0] = encoded.0
            data[baseOffset + 1] = encoded.1
            data[baseOffset + 2] = encoded.2
            data[baseOffset + 3] = encoded.3
        }
        return data
    }

    private func buildSH0Texture(from points: [SplatScenePoint], quantizedPoints: [QuantizedPoint], codebook: SH0Codebook, dimensions: TextureDimensions) -> Data {
        var data = Data(repeating: 0, count: dimensions.byteCount)
        for index in points.indices {
            let sh0 = quantizedPoints[index].shCoefficients[0]
            let baseOffset = index * 4
            data[baseOffset + 0] = codebook.label(of: sh0.x)
            data[baseOffset + 1] = codebook.label(of: sh0.y)
            data[baseOffset + 2] = codebook.label(of: sh0.z)
            data[baseOffset + 3] = Self.encodeOpacity(points[index].opacity.asLinearFloat)
        }
        return data
    }

    private func buildSHNTextures(from points: [QuantizedPoint], dimensions: TextureDimensions) throws -> (metadata: SOGSSHNInfoV2, centroids: Data, centroidDimensions: TextureDimensions, labels: Data)? {
        guard let totalCoefficientCount = points.map({ $0.shCoefficients.count }).max(), totalCoefficientCount > 1 else {
            return nil
        }

        let coefficientsPerEntry = totalCoefficientCount - 1
        let bands = Self.bands(forTotalCoefficientCount: totalCoefficientCount)

        var paletteIndices: [UInt16] = []
        paletteIndices.reserveCapacity(points.count)
        var paletteLookup: [QuantizedPaletteEntry: UInt16] = [:]
        var paletteEntries: [QuantizedPaletteEntry] = []

        for point in points {
            let entry = QuantizedPaletteEntry(bytes: Self.encodePaletteEntry(point.shCoefficients.dropFirst()))
            if let existing = paletteLookup[entry] {
                paletteIndices.append(existing)
                continue
            }

            guard paletteEntries.count < 65_536 else {
                throw Error.tooManySphericalHarmonicPalettes(paletteEntries.count + 1)
            }

            let newIndex = UInt16(paletteEntries.count)
            paletteEntries.append(entry)
            paletteLookup[entry] = newIndex
            paletteIndices.append(newIndex)
        }

        let centroidDimensions = TextureDimensions(
            width: 64 * coefficientsPerEntry,
            height: max(1, (paletteEntries.count + 63) / 64)
        )
        var centroidBytes = Data(repeating: 0, count: centroidDimensions.byteCount)
        for (paletteIndex, entry) in paletteEntries.enumerated() {
            let row = paletteIndex / 64
            let column = paletteIndex % 64
            let startX = column * coefficientsPerEntry
            for coefficientIndex in 0..<coefficientsPerEntry {
                let baseOffset = ((row * centroidDimensions.width) + startX + coefficientIndex) * 4
                let sourceOffset = coefficientIndex * 3
                centroidBytes[baseOffset + 0] = entry.bytes[sourceOffset + 0]
                centroidBytes[baseOffset + 1] = entry.bytes[sourceOffset + 1]
                centroidBytes[baseOffset + 2] = entry.bytes[sourceOffset + 2]
                centroidBytes[baseOffset + 3] = 255
            }
        }

        var labelBytes = Data(repeating: 0, count: dimensions.byteCount)
        for (index, paletteIndex) in paletteIndices.enumerated() {
            let baseOffset = index * 4
            labelBytes[baseOffset + 0] = UInt8(paletteIndex & 0xFF)
            labelBytes[baseOffset + 1] = UInt8(paletteIndex >> 8)
            labelBytes[baseOffset + 2] = 0
            labelBytes[baseOffset + 3] = 255
        }

        let metadata = SOGSSHNInfoV2(
            count: paletteEntries.count,
            bands: bands,
            codebook: Self.shNCodebook,
            mins: nil,
            maxs: nil,
            files: ["shN_centroids.webp", "shN_labels.webp"]
        )
        return (metadata, centroidBytes, centroidDimensions, labelBytes)
    }

    private func writeArchive(_ payloads: [FilePayload], to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        let archive = try Archive(url: url, accessMode: .create)

        for payload in payloads {
            try archive.addEntry(
                with: payload.name,
                type: .file,
                uncompressedSize: Int64(payload.data.count),
                compressionMethod: .deflate,
                provider: { position, size in
                    let start = Int(position)
                    let end = min(start + size, payload.data.count)
                    return payload.data.subdata(in: start..<end)
                }
            )
        }
    }

    private func writeDirectory(_ payloads: [FilePayload], metaURL: URL) throws {
        let directoryURL = metaURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        for payload in payloads {
            try payload.data.write(to: directoryURL.appendingPathComponent(payload.name), options: .atomic)
        }
    }

    /// The 256 base colours (SH band 0) a file can hold, fitted to its own splats. A trained model
    /// keeps base colours outside 0...1, which its higher SH bands and blending rely on, so a table
    /// fixed to 0...1 would clamp them and change the image. A model with at most 256 distinct
    /// values, such as one read from a SOG file, keeps them exactly; any other gets a 1D k-means.
    private struct SH0Codebook {
        private static let entryCount = 256
        private static let iterations = 10

        let values: [Float]

        init(fitting points: [QuantizedPoint]) {
            var samples: [Float] = []
            samples.reserveCapacity(points.count * 3)
            for point in points {
                let sh0 = point.shCoefficients[0]
                samples.append(sh0.x.isFinite ? sh0.x : 0)
                samples.append(sh0.y.isFinite ? sh0.y : 0)
                samples.append(sh0.z.isFinite ? sh0.z : 0)
            }
            samples.sort()

            var distinct: [Float] = []
            for sample in samples where distinct.last != sample {
                distinct.append(sample)
                if distinct.count > Self.entryCount { break }
            }
            if distinct.count <= Self.entryCount {
                let padding = distinct.last ?? 0
                values = distinct + Array(repeating: padding, count: Self.entryCount - distinct.count)
            } else {
                values = Self.kMeans(sorted: samples)
            }
        }

        private static func kMeans(sorted: [Float]) -> [Float] {
            let count = sorted.count
            var sums = [Double](repeating: 0, count: count + 1)
            var squares = [Double](repeating: 0, count: count + 1)
            for index in 0..<count {
                let sample = Double(sorted[index])
                sums[index + 1] = sums[index] + sample
                squares[index + 1] = squares[index] + sample * sample
            }
            func mean(_ run: Range<Int>) -> Double {
                (sums[run.upperBound] - sums[run.lowerBound]) / Double(run.count)
            }
            func squaredError(_ run: Range<Int>) -> Double {
                guard sorted[run.lowerBound] != sorted[run.upperBound - 1] else { return 0 }
                let sum = sums[run.upperBound] - sums[run.lowerBound]
                return squares[run.upperBound] - squares[run.lowerBound] - sum * sum / Double(run.count)
            }
            func firstIndex(notBelow value: Double, in run: Range<Int>) -> Int {
                var low = run.lowerBound, high = run.upperBound
                while low < high {
                    let middle = (low + high) / 2
                    if Double(sorted[middle]) < value { low = middle + 1 } else { high = middle }
                }
                return low
            }

            // Start from one run of all the samples and keep splitting the run with the largest
            // squared error. Unlike seeds taken at quantiles, this gives a crowd of equal or nearly
            // equal values few entries, however many splats share them, and outliers their own.
            var runs = [0..<count]
            var errors = [squaredError(0..<count)]
            while runs.count < entryCount {
                guard let worst = errors.indices.max(by: { errors[$0] < errors[$1] }), errors[worst] > 0 else { break }
                let run = runs[worst]
                var split = firstIndex(notBelow: mean(run), in: run)
                for _ in 0..<8 {
                    split = min(max(split, run.lowerBound + 1), run.upperBound - 1)
                    let midpoint = (mean(run.lowerBound..<split) + mean(split..<run.upperBound)) / 2
                    let next = firstIndex(notBelow: midpoint, in: run)
                    if next == split { break }
                    split = next
                }
                split = min(max(split, run.lowerBound + 1), run.upperBound - 1)
                runs[worst] = run.lowerBound..<split
                errors[worst] = squaredError(runs[worst])
                runs.append(split..<run.upperBound)
                errors.append(squaredError(split..<run.upperBound))
            }

            var centres = runs.map { Float(mean($0)) }.sorted()
            centres += Array(repeating: centres[centres.count - 1], count: entryCount - centres.count)
            for _ in 0..<iterations {
                // Boundaries halfway between neighbouring centres split the sorted samples into
                // runs, and each centre moves to the mean of its run.
                var start = 0
                for entry in 0..<entryCount {
                    let end = entry == entryCount - 1
                        ? count
                        : firstIndex(notBelow: (Double(centres[entry]) + Double(centres[entry + 1])) / 2, in: 0..<count)
                    if end > start {
                        centres[entry] = Float(mean(start..<end))
                        start = end
                    }
                }
                centres.sort()
            }
            return centres
        }

        func label(of value: Float) -> UInt8 {
            let target = value.isFinite ? value : 0
            var low = 0, high = values.count - 1
            while low < high {
                let middle = (low + high) / 2
                if values[middle] < target { low = middle + 1 } else { high = middle }
            }
            if low > 0, abs(values[low - 1] - target) <= abs(values[low] - target) { low -= 1 }
            return UInt8(low)
        }
    }

    private static let sqrtHalfTimesTwo = Float(sqrt(2.0))

    private static let scaleCodebook: [Float] = (0..<256).map { Float($0) / 16.0 - 10.0 }
    private static let shNCodebook: [Float] = (0..<256).map { (Float($0) - 128.0) / 128.0 }

    private static func makeBaseTextureDimensions(pointCount: Int) -> TextureDimensions {
        let effectiveCount = max(pointCount, 1)
        let width = max(4, roundUpToMultipleOfFour(Int(ceil(sqrt(Double(effectiveCount))))))
        let height = max(4, roundUpToMultipleOfFour(Int(ceil(Double(effectiveCount) / Double(width)))))
        return TextureDimensions(width: width, height: height)
    }

    private static func normalizedSphericalHarmonicCount(_ count: Int) -> Int {
        if count >= 16 { return 16 }
        if count >= 9 { return 9 }
        if count >= 4 { return 4 }
        return 1
    }

    private static func bands(forTotalCoefficientCount count: Int) -> Int {
        switch count {
        case 4: return 1
        case 9: return 2
        case 16: return 3
        default: return 0
        }
    }

    private static func paddedSphericalHarmonics(_ coefficients: [SIMD3<Float>], count: Int) -> [SIMD3<Float>] {
        if coefficients.count == count {
            return coefficients
        }
        if coefficients.count > count {
            return Array(coefficients.prefix(count))
        }
        return coefficients + Array(repeating: .zero, count: count - coefficients.count)
    }

    private static func sogEncodeLog(_ value: Float) -> Float {
        let transformed = log(abs(value) + 1)
        return value < 0 ? -transformed : transformed
    }

    private static func quantizePositionComponent(_ value: Float, minValue: Float, maxValue: Float) -> UInt16 {
        let range = maxValue - minValue
        guard abs(range) > .ulpOfOne else { return 0 }
        let normalized = (value - minValue) / range
        let clamped = min(max(normalized, 0), 1)
        return (clamped * 65_535).quantized(clampedTo: 0...65_535)
    }

    private static func encodeScale(_ value: Float) -> UInt8 {
        clipToUInt8(((value + 10.0) * 16.0).rounded())
    }

    private static func encodeSHN(_ value: Float) -> UInt8 {
        clipToUInt8((value * 128.0).rounded() + 128.0)
    }

    private static func encodeOpacity(_ value: Float) -> UInt8 {
        clipToUInt8((min(max(value, 0), 1) * 255.0).rounded())
    }

    private static func encodeQuaternion(_ quaternion: simd_quatf) -> (UInt8, UInt8, UInt8, UInt8) {
        let lenSq = simd_length_squared(quaternion.vector)
        let normalized = (lenSq > 1e-12 && lenSq.isFinite)
            ? quaternion.normalized
            : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var components = SIMD4<Float>(normalized.real, normalized.imag.x, normalized.imag.y, normalized.imag.z)

        var maxIndex = 0
        for index in 1..<4 where abs(components[index]) > abs(components[maxIndex]) {
            maxIndex = index
        }

        if components[maxIndex] < 0 {
            components = -components
        }

        let alpha = UInt8(maxIndex + 252)
        switch maxIndex {
        case 0:
            return (encodeQuaternionComponent(components[1]), encodeQuaternionComponent(components[2]), encodeQuaternionComponent(components[3]), alpha)
        case 1:
            return (encodeQuaternionComponent(components[0]), encodeQuaternionComponent(components[2]), encodeQuaternionComponent(components[3]), alpha)
        case 2:
            return (encodeQuaternionComponent(components[0]), encodeQuaternionComponent(components[1]), encodeQuaternionComponent(components[3]), alpha)
        default:
            return (encodeQuaternionComponent(components[0]), encodeQuaternionComponent(components[1]), encodeQuaternionComponent(components[2]), alpha)
        }
    }

    private static func encodeQuaternionComponent(_ value: Float) -> UInt8 {
        clipToUInt8((((value / sqrtHalfTimesTwo) + 0.5) * 255.0).rounded())
    }

    private static func encodePaletteEntry<T: Collection>(_ coefficients: T) -> Data where T.Element == SIMD3<Float> {
        var data = Data(capacity: coefficients.count * 3)
        for coefficient in coefficients {
            data.append(encodeSHN(coefficient.x))
            data.append(encodeSHN(coefficient.y))
            data.append(encodeSHN(coefficient.z))
        }
        return data
    }

    private static func roundUpToMultipleOfFour(_ value: Int) -> Int {
        let remainder = value % 4
        return remainder == 0 ? value : value + (4 - remainder)
    }

    /// Truncates like `Int(value)` but maps NaN/±inf (e.g. the log of a zero scale) instead of trapping.
    private static func clipToUInt8(_ value: Float) -> UInt8 {
        value.quantized(clampedTo: 0...255, rounding: .towardZero)
    }
}
