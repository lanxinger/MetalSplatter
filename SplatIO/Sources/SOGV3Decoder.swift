import Foundation
import simd

/// SOG v3 geometry. V2 keeps its original decoder and all writers still default to v2.
/// Unknown extras/blind fields do not affect viewing; compatibility exports deliberately omit them.
enum SOGV3Decoder {
    private struct Meta: Decodable {
        struct Means: Decodable { let mins: [Float]; let maxs: [Float]; let files: [String] }
        struct Book: Decodable { let codebook: [Float?]; let files: [String] }
        struct SH: Decodable { let count: Int; let bands: Int; let codebook: [Float?]; let files: [String] }
        struct Files: Decodable { let files: [String] }
        let version: Int; let count: Int; let means: Means; let scales: Book; let sh0: Book; let shN: SH?
        let quats: Files?
    }
    static func rotation(_ a: UInt8, _ b: UInt8, _ c: UInt8) -> simd_quatf {
        let p = SIMD3(Float(Int(a) - 128), Float(Int(b) - 128), Float(Int(c) - 128)) / 127
        let r = simd_length(p), t = Float.pi / 2 * r
        return simd_quatf(vector: SIMD4(p * (r > 1e-12 ? sin(t) / r : .pi / 2), cos(t)))
    }
    static func opacity(_ byte: UInt8) -> Float { let v = Float(byte) / 204; return v * v }

    static func decode(_ json: Data, load: (String) throws -> WebPDecoder.DecodedImage) throws -> [SplatScenePoint] {
        typealias Failure = SplatSOGSSceneReaderV2.SOGSV2Error
        guard json.count <= 1_048_576 else { throw Failure.invalidMetadata }
        let m = try JSONDecoder().decode(Meta.self, from: json)
        guard m.version == 3, m.count > 0, m.count <= Int(Int32.max),
              m.means.mins.count == 3, m.means.maxs.count == 3, m.means.files.count == 2,
              m.scales.files.count == 1, m.sh0.files.count == 1,
              m.scales.codebook.count == 256, m.sh0.codebook.count == 256 else { throw Failure.invalidMetadata }
        guard m.quats == nil || m.quats?.files.count == 1 else { throw Failure.invalidMetadata }
        for k in 0..<3 {
            guard m.means.mins[k].isFinite, m.means.maxs[k].isFinite,
                  m.means.mins[k] <= m.means.maxs[k], abs(m.means.mins[k]) < 88,
                  abs(m.means.maxs[k]) < 88 else { throw Failure.invalidMetadata }
        }
        let degree = m.shN?.bands ?? 0
        guard (0...4).contains(degree) else { throw Failure.invalidMetadata }
        // Bound CPU scene expansion before loading textures or allocating points.
        let estimatedBytes = m.count.multipliedReportingOverflow(by: 256 + (degree + 1) * (degree + 1) * 16)
        guard !estimatedBytes.overflow, estimatedBytes.partialValue <= 1_500_000_000 else { throw Failure.invalidMetadata }
        func texture(_ name: String, minimum: Int) throws -> WebPDecoder.DecodedImage {
            guard !name.isEmpty, !name.hasPrefix("/"), !name.contains(":"), !name.contains("\\"),
                  !name.contains("\0"), name.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else { throw Failure.invalidMetadata }
            let image = try load(name)
            guard image.bytesPerPixel == 4, image.width > 0, image.height > 0,
                  image.width * image.height >= minimum, image.pixels.count == image.width * image.height * 4 else { throw Failure.invalidTextureData }
            return image
        }
        let lo = try texture(m.means.files[0], minimum: m.count), hi = try texture(m.means.files[1], minimum: m.count)
        let scales = try texture(m.scales.files[0], minimum: m.count), dc = try texture(m.sh0.files[0], minimum: m.count)
        let quats = try m.quats.map { try texture($0.files[0], minimum: m.count) }
        for image in [hi, scales, dc] where image.width != lo.width || image.height != lo.height { throw Failure.invalidTextureData }
        if let quats, quats.width != lo.width || quats.height != lo.height { throw Failure.invalidTextureData }
        let terms = (degree + 1) * (degree + 1) - 1
        var palette: WebPDecoder.DecodedImage?, labels: WebPDecoder.DecodedImage?
        if let sh = m.shN, degree > 0 {
            guard sh.count > 0, sh.count <= 262_144, sh.files.count == 2, sh.codebook.count == 256 else { throw Failure.invalidMetadata }
            palette = try texture(sh.files[0], minimum: sh.count * terms)
            labels = try texture(sh.files[1], minimum: m.count)
            guard labels?.width == lo.width, labels?.height == lo.height else { throw Failure.invalidTextureData }
        }
        var points: [SplatScenePoint] = []; points.reserveCapacity(m.count)
        let mins = SIMD3<Float>(m.means.mins[0], m.means.mins[1], m.means.mins[2])
        let spans = SIMD3<Float>(m.means.maxs[0] - m.means.mins[0], m.means.maxs[1] - m.means.mins[1], m.means.maxs[2] - m.means.mins[2])
        let scaleBook = m.scales.codebook.map { $0 ?? -.greatestFiniteMagnitude }
        let dcBook = m.sh0.codebook.map { $0 ?? 0 }
        let shBook = m.shN?.codebook.map { $0 ?? 0 }
        let shCount = m.shN?.count ?? 0
        let inv65535: Float = 1.0 / 65_535.0

        try lo.pixels.withUnsafeBytes { loBuf in
            try hi.pixels.withUnsafeBytes { hiBuf in
                try scales.pixels.withUnsafeBytes { scBuf in
                    try dc.pixels.withUnsafeBytes { dcBuf in
                        let loPtr = loBuf.bindMemory(to: UInt8.self).baseAddress!
                        let hiPtr = hiBuf.bindMemory(to: UInt8.self).baseAddress!
                        let scPtr = scBuf.bindMemory(to: UInt8.self).baseAddress!
                        let dcPtr = dcBuf.bindMemory(to: UInt8.self).baseAddress!

                        let decodeLoop: (UnsafePointer<UInt8>?, UnsafePointer<UInt8>?, UnsafePointer<UInt8>?) throws -> Void = { quatsPtr, palPtr, lblPtr in
                            for i in 0..<m.count {
                                let o = i * 4
                                let qx = Float(Int(loPtr[o])     | (Int(hiPtr[o])     << 8)) * inv65535
                                let qy = Float(Int(loPtr[o + 1]) | (Int(hiPtr[o + 1]) << 8)) * inv65535
                                let qz = Float(Int(loPtr[o + 2]) | (Int(hiPtr[o + 2]) << 8)) * inv65535
                                let vx = mins.x + spans.x * qx
                                let vy = mins.y + spans.y * qy
                                let vz = mins.z + spans.z * qz
                                let position = SIMD3<Float>(
                                    copysign(expm1(abs(vx)), vx),
                                    copysign(expm1(abs(vy)), vy),
                                    copysign(expm1(abs(vz)), vz)
                                )
                                let scale = SIMD3<Float>(
                                    scaleBook[Int(scPtr[o])],
                                    scaleBook[Int(scPtr[o + 1])],
                                    scaleBook[Int(scPtr[o + 2])]
                                )
                                let dcValue = SIMD3<Float>(
                                    dcBook[Int(dcPtr[o])],
                                    dcBook[Int(dcPtr[o + 1])],
                                    dcBook[Int(dcPtr[o + 2])]
                                )
                                guard position.x.isFinite, position.y.isFinite, position.z.isFinite,
                                      scale.x.isFinite, scale.y.isFinite, scale.z.isFinite,
                                      dcValue.x.isFinite, dcValue.y.isFinite, dcValue.z.isFinite else {
                                    throw Failure.invalidTextureData
                                }

                                var coefficients: [SIMD3<Float>] = []
                                coefficients.reserveCapacity(1 + terms)
                                coefficients.append(dcValue)
                                if let shBook, let palPtr, let lblPtr, terms > 0 {
                                    let label = Int(lblPtr[o]) | (Int(lblPtr[o + 1]) << 8) | (Int(lblPtr[o + 2]) << 16)
                                    if label < shCount {
                                        let base = label * terms * 4
                                        for j in 0..<terms {
                                            let p = base + j * 4
                                            let coeff = SIMD3<Float>(
                                                shBook[Int(palPtr[p])],
                                                shBook[Int(palPtr[p + 1])],
                                                shBook[Int(palPtr[p + 2])]
                                            )
                                            guard coeff.x.isFinite, coeff.y.isFinite, coeff.z.isFinite else {
                                                throw Failure.invalidTextureData
                                            }
                                            coefficients.append(coeff)
                                        }
                                    } else {
                                        for _ in 0..<terms {
                                            coefficients.append(.zero)
                                        }
                                    }
                                }

                                let ra = quatsPtr?[o] ?? loPtr[o + 3]
                                let rb = quatsPtr?[o + 1] ?? hiPtr[o + 3]
                                let rc = quatsPtr?[o + 2] ?? scPtr[o + 3]
                                points.append(SplatScenePoint(
                                    position: position,
                                    color: .sphericalHarmonic(coefficients),
                                    opacity: .linearFloat(opacity(dcPtr[o + 3])),
                                    scale: .exponent(scale),
                                    rotation: rotation(ra, rb, rc)
                                ))
                            }
                        }

                        let withQuats: ((UnsafePointer<UInt8>?) throws -> Void) throws -> Void = { body in
                            if let quats {
                                try quats.pixels.withUnsafeBytes { qBuf in
                                    try body(qBuf.bindMemory(to: UInt8.self).baseAddress)
                                }
                            } else {
                                try body(nil)
                            }
                        }

                        try withQuats { qPtr in
                            if let palette, let labels {
                                try palette.pixels.withUnsafeBytes { pBuf in
                                    try labels.pixels.withUnsafeBytes { lBuf in
                                        try decodeLoop(qPtr, pBuf.bindMemory(to: UInt8.self).baseAddress, lBuf.bindMemory(to: UInt8.self).baseAddress)
                                    }
                                }
                            } else {
                                try decodeLoop(qPtr, nil, nil)
                            }
                        }
                    }
                }
            }
        }
        return points
    }
}
