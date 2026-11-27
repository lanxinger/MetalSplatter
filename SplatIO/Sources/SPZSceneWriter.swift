import Foundation
import simd
import zlib

/**
 * Writer for SPZ format Gaussian splat scenes.
 * SPZ is a compact binary format for Gaussian splats with support for:
 * - Float16 or fixed-point position encoding
 * - Spherical harmonics for color representation
 * - Antialiasing support
 */
public class SPZSceneWriter: SplatSceneWriter {
    private let useFloat16: Bool
    private let antialiased: Bool
    private let fractionalBits: Int
    private let compress: Bool
    private let outputVersion: UInt32
    
    public init(useFloat16: Bool = true,
                antialiased: Bool = false,
                fractionalBits: Int = 10,
                compress: Bool = true,
                outputVersion: UInt32 = 4) {
        self.useFloat16 = useFloat16
        self.antialiased = antialiased
        self.fractionalBits = min(max(fractionalBits, 0), 24)
        self.compress = compress
        self.outputVersion = min(max(outputVersion, 1), PackedGaussiansHeader.version)
    }
    
    private var outputURL: URL?
    
    public func write(_ points: [SplatScenePoint]) throws {
        // Validate points before storing
        try SplatDataValidator.validatePoints(points)
        
        // Append points for later writing when close() is called
        if self.points == nil {
            self.points = points
        } else {
            self.points?.append(contentsOf: points)
        }
    }
    
    public func close() throws {
        guard let outputURL = outputURL, let points = points else {
            // Nothing to do if no URL or points are set
            return
        }
        
        try writeScene(points, to: outputURL)
    }
    
    // Set the output URL for the writer
    public func setOutputURL(_ url: URL) {
        self.outputURL = url
    }
    
    // Store points for writing
    private var points: [SplatScenePoint]?
    
    // Direct writing method
    public func writeScene(_ points: [SplatScenePoint], to url: URL) throws {
        // Validate points before writing
        try SplatDataValidator.validatePoints(points)
        
        let packed = packGaussians(points)
        if outputVersion >= 4 {
            let serialized = try packed.serializeNgspV4()
            try serialized.write(to: url)
        } else if compress {
            let serialized = packed.serialize()
            let compressedData = try compressToGzip(serialized)
            try compressedData.write(to: url)
        } else {
            let serialized = packed.serialize()
            try serialized.write(to: url)
        }
    }
    
    // MARK: - Private helpers
    
    private func packGaussians(_ points: [SplatScenePoint]) -> PackedGaussians {
        var result = PackedGaussians()
        result.version = outputVersion
        result.numPoints = points.count
        result.shDegree = 0 // Only supporting SH degree 0 for now
        result.fractionalBits = fractionalBits
        result.antialiased = antialiased
        result.usesQuaternionSmallestThree = outputVersion >= 3
        // Version 1 positions are always float16 and later versions always fixed-point, so
        // `useFloat16` can't change the layout (a fixed-point v1 file would be unreadable).
        let writesFloat16 = outputVersion == 1
        
        // Pre-allocate arrays
        let positionComponents = writesFloat16 ? 6 : 9 // 2 bytes per component for float16, 3 bytes for fixed-point
        result.positions = [UInt8](repeating: 0, count: points.count * positionComponents)
        result.scales = [UInt8](repeating: 0, count: points.count * 3)
        let rotationComponents = result.usesQuaternionSmallestThree ? 4 : 3
        result.rotations = [UInt8](repeating: 0, count: points.count * rotationComponents)
        result.alphas = [UInt8](repeating: 0, count: points.count)
        result.colors = [UInt8](repeating: 0, count: points.count * 3)
        
        // Pack each point
        for (i, point) in points.enumerated() {
            packPoint(point, into: &result, at: i, useFloat16Positions: writesFloat16)
        }
        
        return result
    }
    
    private func packPoint(_ point: SplatScenePoint, into packed: inout PackedGaussians, at index: Int, useFloat16Positions: Bool) {
        // Pack position
        let position = point.position
        if useFloat16Positions {
            let baseIdx = index * 6
            for j in 0..<3 {
                let halfValue = float32ToFloat16(position[j])
                packed.positions[baseIdx + j*2] = UInt8(halfValue & 0xFF)
                packed.positions[baseIdx + j*2 + 1] = UInt8(halfValue >> 8)
            }
        } else {
            let baseIdx = index * 9
            let scale = Float(sign: .plus, exponent: fractionalBits, significand: 1)
            for j in 0..<3 {
                // 24-bit signed fixed point
                let fixed: Int32 = (position[j] * scale).quantized(clampedTo: -0x80_0000...0x7F_FFFF)
                packed.positions[baseIdx + j*3] = UInt8(fixed & 0xFF)
                packed.positions[baseIdx + j*3 + 1] = UInt8((fixed >> 8) & 0xFF)
                packed.positions[baseIdx + j*3 + 2] = UInt8((fixed >> 16) & 0xFF)
            }
        }
        
        // Pack scale directly in log-scale space
        let scale = point.scale.asExponent
        let scaleBaseIdx = index * 3
        for j in 0..<3 {
            // Scale from [-10, 6] to [0, 255]
            packed.scales[scaleBaseIdx + j] = ((scale[j] + 10.0) * 16.0).quantized(clampedTo: 0...255)
        }
        
        // Pack rotation using C++ reference algorithm (load-spz.cc:251-263)
        let rotLen = simd_length(point.rotation.vector)
        let rotation = (rotLen.isFinite && rotLen > 0) ? point.rotation.normalized : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        if packed.usesQuaternionSmallestThree {
            let rotationBaseIdx = index * 4
            let encoded = packQuaternionSmallestThreeUInt32(rotation)
            packed.rotations[rotationBaseIdx + 0] = UInt8(truncatingIfNeeded: encoded)
            packed.rotations[rotationBaseIdx + 1] = UInt8(truncatingIfNeeded: encoded >> 8)
            packed.rotations[rotationBaseIdx + 2] = UInt8(truncatingIfNeeded: encoded >> 16)
            packed.rotations[rotationBaseIdx + 3] = UInt8(truncatingIfNeeded: encoded >> 24)
        } else {
            let rotationBaseIdx = index * 3

            // C++ reference: normalize quaternion, make w positive, then store xyz
            var q = rotation
            if q.real < 0 {
                q = simd_quatf(ix: -q.imag.x, iy: -q.imag.y, iz: -q.imag.z, r: -q.real)
            }

            let xyz = q.imag * 127.5 + SIMD3<Float>(127.5, 127.5, 127.5)
            packed.rotations[rotationBaseIdx + 0] = xyz.x.quantized(clampedTo: 0...255)
            packed.rotations[rotationBaseIdx + 1] = xyz.y.quantized(clampedTo: 0...255)
            packed.rotations[rotationBaseIdx + 2] = xyz.z.quantized(clampedTo: 0...255)
        }

        // Pack alpha (opacity)
        let alpha = point.opacity.asLinearFloat
        packed.alphas[index] = (alpha * 255.0).quantized(clampedTo: 0...255)

        // Pack color as SPZ-encoded DC coefficient: byte = (sh0 * colorScale + 0.5) * 255,
        // the inverse of the reader's (byte / 255 - 0.5) / colorScale.
        let sh0 = point.color.asSphericalHarmonic.first ?? .zero
        let encodedColor = (sh0 * Self.colorScale + 0.5) * 255.0
        let colorBaseIdx = index * 3
        packed.colors[colorBaseIdx] = encodedColor.x.quantized(clampedTo: 0...255)
        packed.colors[colorBaseIdx + 1] = encodedColor.y.quantized(clampedTo: 0...255)
        packed.colors[colorBaseIdx + 2] = encodedColor.z.quantized(clampedTo: 0...255)
    }

    /// Matches the SPZ reference implementation and `SPZSceneReader`.
    private static let colorScale: Float = 0.15
    
    private func compressToGzip(_ data: Data) throws -> Data {
        // NSData's .zlib algorithm emits a raw DEFLATE stream (no zlib header), which is
        // exactly what the gzip body needs.
        guard let compressed = try (data as NSData).compressed(using: .zlib) as Data? else {
            throw SplatFileFormatError.compressionFailed
        }
        
        // Add gzip header and footer
        var gzippedData = Data()
        gzippedData.append(contentsOf: [0x1F, 0x8B])  // Gzip magic number
        gzippedData.append(0x08)                      // Compression method (deflate)
        gzippedData.append(0x00)                      // Flags
        gzippedData.append(contentsOf: [0x00, 0x00, 0x00, 0x00])  // Modification time
        gzippedData.append(0x00)                      // Extra flags
        gzippedData.append(0x00)                      // OS (unknown)
        
        gzippedData.append(compressed)
        
        // Add CRC32 and original size (CRC of uncompressed data)
        let crc = computeCRC32(data)
        gzippedData.append(contentsOf: withUnsafeBytes(of: crc.littleEndian) { Data($0) })
        
        // Original uncompressed size (modulo 2^32 per RFC 1952)
        let originalSize = UInt32(truncatingIfNeeded: data.count)
        gzippedData.append(contentsOf: withUnsafeBytes(of: originalSize.littleEndian) { Data($0) })
        
        return gzippedData
    }

    private func computeCRC32(_ data: Data) -> UInt32 {
        data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress?.assumingMemoryBound(to: Bytef.self) else {
                return 0
            }
            var runningCRC: uLong = 0
            var offset = 0
            let chunkLimit = Int(uInt.max)
            while offset < rawBuffer.count {
                let chunk = min(rawBuffer.count - offset, chunkLimit)
                runningCRC = crc32(runningCRC, baseAddress + offset, uInt(chunk))
                offset += chunk
            }
            return UInt32(truncatingIfNeeded: runningCRC)
        }
    }
    
    private func float32ToFloat16(_ value: Float) -> UInt16 {
        #if arch(arm64)
        return Float16(value).bitPattern
        #else
        if value.isNaN {
            return 0x7E00
        }
        let sign: UInt16 = value.sign == .minus ? 0x8000 : 0
        if value.isInfinite {
            return sign | 0x7C00
        }
        let absValue = abs(value)
        if absValue < 6.1e-5 {
            return sign
        }
        if absValue > 65504.0 {
            return sign | 0x7C00
        }
        var exponent = Int(floor(log2(Double(absValue))))
        var mantissa = Int((Double(absValue) / pow(2.0, Double(exponent)) - 1.0) * 1024.0 + 0.5)
        exponent += 15
        if mantissa > 1023 {
            mantissa = 0
            exponent += 1
        }
        if exponent > 31 {
            return sign | 0x7C00
        }
        if exponent < 1 {
            mantissa = Int(Double(absValue) * pow(2.0, 14.0) * 1024.0 + 0.5)
            return sign | UInt16(min(max(mantissa, 0), 1023))
        }
        return sign | UInt16((exponent << 10) | mantissa)
        #endif
    }
}
