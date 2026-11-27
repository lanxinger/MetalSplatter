import Foundation
import PLYIO
import simd

struct DotSplatEncodedPoint {
    var position: SIMD3<Float32>
    var scales: SIMD3<Float32>
    var color: SIMD4<UInt8>
    var rot: SIMD4<UInt8>
}

extension DotSplatEncodedPoint: ByteWidthProviding {
    static var byteWidth: Int {
        Float32.byteWidth * 6 + UInt8.byteWidth * 8
    }
}

extension DotSplatEncodedPoint: ZeroProviding {
    static let zero = DotSplatEncodedPoint(position: .zero, scales: .zero, color: .zero, rot: .zero)
}

extension DotSplatEncodedPoint {
    init<D>(_ data: D, from offset: D.Index, bigEndian: Bool)
    where D : DataProtocol, D.Index == Int {
        let px = Float32(data, from: offset + 0,  bigEndian: bigEndian)
        let py = Float32(data, from: offset + 4,  bigEndian: bigEndian)
        let pz = Float32(data, from: offset + 8,  bigEndian: bigEndian)
        let sx = Float32(data, from: offset + 12, bigEndian: bigEndian)
        let sy = Float32(data, from: offset + 16, bigEndian: bigEndian)
        let sz = Float32(data, from: offset + 20, bigEndian: bigEndian)
        let b0 = UInt8(data, from: offset + 24, bigEndian: bigEndian)
        let b1 = UInt8(data, from: offset + 25, bigEndian: bigEndian)
        let b2 = UInt8(data, from: offset + 26, bigEndian: bigEndian)
        let b3 = UInt8(data, from: offset + 27, bigEndian: bigEndian)
        let b4 = UInt8(data, from: offset + 28, bigEndian: bigEndian)
        let b5 = UInt8(data, from: offset + 29, bigEndian: bigEndian)
        let b6 = UInt8(data, from: offset + 30, bigEndian: bigEndian)
        let b7 = UInt8(data, from: offset + 31, bigEndian: bigEndian)
        position = .init(x: px, y: py, z: pz)
        scales = .init(x: sx, y: sy, z: sz)
        color = .init(b0, b1, b2, b3)
        rot = .init(b4, b5, b6, b7)
    }

    static func array<D>(_ data: D, from offset: D.Index, count: Int, bigEndian: Bool) -> [DotSplatEncodedPoint]
    where D : DataProtocol, D.Index == Int {
        var values: [Self] = Array(repeating: .zero, count: count)
        var offset = offset
        for i in 0..<count {
            values[i] = Self(data, from: offset, bigEndian: bigEndian)
            offset += byteWidth
        }
        return values
    }

    @discardableResult
    func store(to data: UnsafeMutableRawPointer, at offset: Int, bigEndian: Bool) -> Int {
        var bytesWritten: Int = 0
        bytesWritten += position.x.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += position.y.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += position.z.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += scales.x.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += scales.y.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += scales.z.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += color.x.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += color.y.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += color.z.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += color.w.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += rot.x.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += rot.y.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += rot.z.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        bytesWritten += rot.w.store(to: data, at: offset + bytesWritten, bigEndian: bigEndian)
        return bytesWritten
    }
}

extension DotSplatEncodedPoint {
    var splatScenePoint: SplatScenePoint {
        let rawQuat = simd_quatf(ix: Float(rot[1]) - 128,
                                 iy: Float(rot[2]) - 128,
                                 iz: Float(rot[3]) - 128,
                                 r: Float(rot[0]) - 128)
        let normSq = simd_length_squared(rawQuat.vector)
        let safeRotation = (normSq > 1e-12 && normSq.isFinite) ? rawQuat.normalized : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        return SplatScenePoint(position: position,
                               color: .linearUInt8(color.xyz),
                               opacity: .linearUInt8(color.w),
                               scale: .linearFloat(scales),
                               rotation: safeRotation)
    }

    init(_ splatScenePoint: SplatScenePoint) {
        self.position = splatScenePoint.position
        let color = splatScenePoint.color.asLinearUInt8
        let opacity = splatScenePoint.opacity.asLinearUInt8
        self.color = .init(x: color.x, y: color.y, z: color.z, w: opacity)
        self.scales = splatScenePoint.scale.asLinearFloat
        let normSq = simd_length_squared(splatScenePoint.rotation.vector)
        let rotation = (normSq > 1e-12 && normSq.isFinite)
            ? splatScenePoint.rotation.normalized
            : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        self.rot = .init(
            x: (rotation.real   * 128 + 128).quantized(clampedTo: 0...255, rounding: .towardZero),
            y: (rotation.imag.x * 128 + 128).quantized(clampedTo: 0...255, rounding: .towardZero),
            z: (rotation.imag.y * 128 + 128).quantized(clampedTo: 0...255, rounding: .towardZero),
            w: (rotation.imag.z * 128 + 128).quantized(clampedTo: 0...255, rounding: .towardZero)
        )
    }
}

fileprivate extension SIMD4 {
    var xyz: SIMD3<Scalar> {
        SIMD3(x: x, y: y, z: z)
    }
}
