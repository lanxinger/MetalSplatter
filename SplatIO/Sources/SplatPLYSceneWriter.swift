import Foundation
import PLYIO
import simd

public class SplatPLYSceneWriter: SplatSceneWriter {
    enum Error: Swift.Error {
        case cannotWriteToFile(String)
        case unknownOutputStreamError
        case alreadyStarted
        case notStarted
        case cannotWriteAfterClose
        case unexpectedPoints
        case invalidPointCount(Int)
    }

    public enum Constants {
        public static let defaultSphericalHarmonicDegree: UInt = 3
        public static let defaultBinary = true
        public static let elementBufferSize = 1000 // Write 1000 elements at a time
    }

    private let plyWriter: PLYWriter

    private var totalPointCount = 0
    private var pointsWritten = 0
    private var closed = false

    private var elementBuffer: [PLYElement] = Array.init(repeating: PLYElement(properties: []), count: Constants.elementBufferSize)
    private var elementMapping: ElementOutputMapping?

    public init(_ outputStream: OutputStream) {
        plyWriter = PLYWriter(outputStream)
    }

    public convenience init(toFileAtPath path: String, append: Bool) throws {
        guard let outputStream = OutputStream(toFileAtPath: path, append: append) else {
            throw Error.cannotWriteToFile(path)
        }
        self.init(outputStream)
    }

    public func close() throws {
        guard !closed else { return }
        try plyWriter.close()
        closed = true
    }

    public func start(sphericalHarmonicDegree: UInt = Constants.defaultSphericalHarmonicDegree,
                      binary: Bool = Constants.defaultBinary,
                      pointCount: Int) throws {
        guard elementMapping == nil else {
            throw Error.alreadyStarted
        }
        guard let validPointCount = UInt32(exactly: pointCount) else {
            throw Error.invalidPointCount(pointCount)
        }

        let elementMapping = ElementOutputMapping(sphericalHarmonicDegree: sphericalHarmonicDegree)
        let header = elementMapping.createHeader(format: binary ? .binaryLittleEndian : .ascii, pointCount: validPointCount)
        try plyWriter.write(header)

        self.totalPointCount = pointCount
        self.elementMapping = elementMapping
    }

    public func write(_ points: [SplatScenePoint]) throws {
        guard let elementMapping else {
            throw Error.notStarted
        }
        guard !closed else {
            throw Error.cannotWriteAfterClose
        }

        guard points.count + pointsWritten <= totalPointCount else {
            throw Error.unexpectedPoints
        }
        
        // Validate points before writing
        try SplatDataValidator.validatePoints(points)

        var elementBufferOffset = 0
        for (i, point) in points.enumerated() {
            elementBuffer[elementBufferOffset].set(to: point, with: elementMapping)
            elementBufferOffset += 1
            if elementBufferOffset == elementBuffer.count || i == points.count-1 {
                try plyWriter.write(elementBuffer, count: elementBufferOffset)
                elementBufferOffset = 0
            }
        }

        pointsWritten += points.count
    }
}

private struct ElementOutputMapping {
    var sphericalHarmonicDegree: UInt

    var indirectColorCount: Int {
        switch sphericalHarmonicDegree {
        case 0: 0
        case 1: 3
        case 2: 3 + 5
        case 3: 3 + 5 + 7
        case 4: 3 + 5 + 7 + 9
        default: 0
        }
    }

    func createHeader(format: PLYHeader.Format, pointCount: UInt32) -> PLYHeader {
        var properties: [PLYHeader.Property] = []

        let appendProperty = { (name: String, type: PLYHeader.PrimitivePropertyType) in
            properties.append(.init(name: name, type: .primitive(type)))
        }
        appendProperty(SplatPLYConstants.PropertyName.positionXName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.positionYName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.positionZName, .float32)

        appendProperty(SplatPLYConstants.PropertyName.normalXName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.normalYName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.normalZName, .float32)

        appendProperty(SplatPLYConstants.PropertyName.sh0_rName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.sh0_gName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.sh0_bName, .float32)

        for i in 0..<(indirectColorCount*3) {
            appendProperty("\(SplatPLYConstants.PropertyName.sphericalHarmonicsPrefix)\(i)", .float32)
        }
        appendProperty(SplatPLYConstants.PropertyName.opacityName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.scaleXName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.scaleYName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.scaleZName, .float32)
        appendProperty(SplatPLYConstants.PropertyName.rotation0Name, .float32)
        appendProperty(SplatPLYConstants.PropertyName.rotation1Name, .float32)
        appendProperty(SplatPLYConstants.PropertyName.rotation2Name, .float32)
        appendProperty(SplatPLYConstants.PropertyName.rotation3Name, .float32)

        let element = PLYHeader.Element(name: SplatPLYConstants.ElementName.point.rawValue,
                                        count: pointCount,
                                        properties: properties)
        return PLYHeader(format: format, version: "1.0", elements: [ element ])
    }
}

fileprivate extension PLYElement {
    mutating func set(to point: SplatScenePoint, with mapping: ElementOutputMapping) {
        var propertyCount = 0

        func appendProperty(_ value: Float) {
            if properties.count == propertyCount {
                properties.append(.float32(value))
            } else {
                properties[propertyCount] = .float32(value)
            }
            propertyCount += 1
        }

        // Position
        appendProperty(point.position.x)
        appendProperty(point.position.y)
        appendProperty(point.position.z)

        // Normal
        appendProperty(0)
        appendProperty(0)
        appendProperty(1)

        // Color
        let color = point.color.asSphericalHarmonic
        let directColor = color.first ?? .zero
        appendProperty(directColor.x)
        appendProperty(directColor.y)
        appendProperty(directColor.z)

        // Standard Gaussian PLY f_rest_N properties are channel-major.
        for channel in 0..<3 {
            for i in 0..<mapping.indirectColorCount {
                let shColorIndex = 1 + i
                let shColor = shColorIndex >= color.count ? .zero : color[shColorIndex]
                appendProperty(shColor[channel])
            }
        }

        // Opacity
        appendProperty(point.opacity.asLogitFloat)

        // Scale
        let scale = point.scale.asExponent
        appendProperty(scale.x)
        appendProperty(scale.y)
        appendProperty(scale.z)

        // Rotation
        appendProperty(point.rotation.real)
        appendProperty(point.rotation.imag.x)
        appendProperty(point.rotation.imag.y)
        appendProperty(point.rotation.imag.z)

        if propertyCount < properties.count {
            properties.removeLast(properties.count - propertyCount)
        }
    }
}
