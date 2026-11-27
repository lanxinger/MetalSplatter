import Foundation
import os

public class PLYWriter {
    private enum Constants {
        static let defaultBufferSize = 64*1024
    }

    public enum Error: Swift.Error {
        case headerAlreadyWritten
        case headerNotYetWritten
        case cannotWriteAfterClose
        case unexpectedElement
        case invalidElementCount(requested: Int, available: Int)
        case unknownOutputStreamError
        case outputStreamFull
        case outputStreamPartialWrite(expected: Int, actual: Int)
    }

    private static let log = Logger()

    private let outputStream: OutputStream
    private var buffer: UnsafeMutableRawPointer?
    private var bufferSize: Int
    private var bufferOffset: Int = 0
    private var header: PLYHeader?
    private var closed = false

    private var ascii = false
    private var bigEndian = false

    private var currentElementGroupIndex = 0
    private var currentElementCountInGroup = 0

    public init(_ outputStream: OutputStream) {
        self.outputStream = outputStream
        outputStream.open()
        bufferSize = Constants.defaultBufferSize
        buffer = UnsafeMutableRawPointer.allocate(byteCount: bufferSize, alignment: 8)
    }

    public convenience init?(toFileAtPath path: String, append: Bool) {
        guard let outputStream = OutputStream(toFileAtPath: path, append: append) else {
            return nil
        }
        self.init(outputStream)
    }

    deinit {
        try? close()
    }

    public func close() throws {
        guard !closed else { return }

        var flushError: Swift.Error?
        if bufferOffset > 0 {
            do {
                try dumpBuffer(length: bufferOffset)
                bufferOffset = 0
            } catch {
                flushError = error
            }
        }

        outputStream.close()

        buffer?.deallocate()
        buffer = nil
        closed = true

        if let flushError {
            throw flushError
        }

        guard let header else {
            throw Error.headerNotYetWritten
        }
        if currentElementGroupIndex < header.elements.count {
            Self.log.error("PLYWriter stream closed before all elements have been written")
        }
    }

    /// write(_:PLYHeader, elementCount: Int) must be callen exactly once before zero or more calls to write(_:[PLYElement]). Once called, this method should not be called again on the same PLYWriter.
    public func write(_ header: PLYHeader) throws {
        guard !closed else {
            throw Error.cannotWriteAfterClose
        }
        if self.header != nil {
            throw Error.headerAlreadyWritten
        }

        self.header = header
        advancePastEmptyElementGroups()

        try writeASCII("\(header.description)")
        try writeASCII("\(PLYHeader.Keyword.endHeader.rawValue)\n")

        switch header.format {
        case .ascii:
            self.ascii = true
        case .binaryBigEndian:
            self.ascii = false
            self.bigEndian = true
        case .binaryLittleEndian:
            self.ascii = false
            self.bigEndian = false
        }
    }

    private func advancePastEmptyElementGroups() {
        guard let header else { return }
        while (currentElementGroupIndex < header.elements.count) &&
                (currentElementCountInGroup == header.elements[currentElementGroupIndex].count) {
            currentElementGroupIndex += 1
            currentElementCountInGroup = 0
        }
    }

    /// write(_:PLYHeader, elementCount: Int) must be callen exactly once before any calls to write(_:[PLYElement]).  This method may be called multiple times, until all have been supplied, after which close() should be called exactly once.
    public func write(_ elements: [PLYElement], count: Int? = nil) throws {
        guard !closed else {
            throw Error.cannotWriteAfterClose
        }
        guard let header else {
            throw Error.headerNotYetWritten
        }

        let totalToWrite: Int
        if let count {
            guard count >= 0 && count <= elements.count else {
                throw Error.invalidElementCount(requested: count, available: elements.count)
            }
            guard count > 0 else { return }
            totalToWrite = count
        } else {
            totalToWrite = elements.count
        }

        var elementIndex = 0
        while elementIndex < totalToWrite {
            guard currentElementGroupIndex < header.elements.count else {
                throw Error.unexpectedElement
            }
            let elementHeader = header.elements[currentElementGroupIndex]
            let remainingCount = totalToWrite - elementIndex
            let countInGroup = min(remainingCount, Int(elementHeader.count) - currentElementCountInGroup)

            if ascii {
                for i in elementIndex..<(elementIndex + countInGroup) {
                    let line = elements[i].description + "\n"
                    try appendBufferedUTF8(line)
                }
            } else {
                for i in elementIndex..<(elementIndex + countInGroup) {
                    let element = elements[i]
                    let remainingBufferCapacity = bufferSize - bufferOffset
                    let elementByteWidth = try element.encodedBinaryByteWidth(type: elementHeader)
                    if elementByteWidth > remainingBufferCapacity {
                        try dumpBuffer(length: bufferOffset)
                        bufferOffset = 0
                    }
                    if elementByteWidth > bufferSize {
                        assert(bufferOffset == 0)
                        buffer?.deallocate()
                        bufferSize = elementByteWidth
                        buffer = UnsafeMutableRawPointer.allocate(byteCount: bufferSize, alignment: 8)
                    }

                    bufferOffset += try element.encodeBinary(type: elementHeader,
                                                             to: buffer!,
                                                             at: bufferOffset,
                                                             bigEndian: bigEndian)
                }
            }

            elementIndex += countInGroup
            currentElementCountInGroup += countInGroup
            advancePastEmptyElementGroups()
        }

        if bufferOffset > 0 {
            try dumpBuffer(length: bufferOffset)
            bufferOffset = 0
        }
    }

    private func appendBufferedUTF8(_ string: String) throws {
        var str = string
        try str.withUTF8 { utf8 in
            guard let src = utf8.baseAddress, !utf8.isEmpty else { return }
            let byteCount = utf8.count
            if byteCount > bufferSize - bufferOffset {
                try dumpBuffer(length: bufferOffset)
                bufferOffset = 0
            }
            if byteCount > bufferSize {
                buffer?.deallocate()
                bufferSize = byteCount
                buffer = UnsafeMutableRawPointer.allocate(byteCount: bufferSize, alignment: 8)
            }
            (buffer! + bufferOffset).copyMemory(from: src, byteCount: byteCount)
            bufferOffset += byteCount
        }
    }

    private func dumpBuffer(length: Int) throws {
        guard length > 0 else {
            return
        }
        let basePointer = buffer!.assumingMemoryBound(to: UInt8.self)
        var writtenTotal = 0
        while writtenTotal < length {
            let written = outputStream.write(basePointer + writtenTotal, maxLength: length - writtenTotal)
            if written > 0 {
                writtenTotal += written
            } else if written == 0 {
                throw Error.outputStreamFull
            } else {
                if let error = outputStream.streamError {
                    throw error
                } else {
                    throw Error.unknownOutputStreamError
                }
            }
        }
    }

    public func write(_ element: PLYElement) throws {
        try write([ element ])
    }

    private func writeASCII(_ string: String) throws {
        guard let data = string.data(using: .utf8) else {
            throw Error.unknownOutputStreamError
        }
        try writeData(data)
    }

    private func writeData(_ data: Data) throws {
        guard !data.isEmpty else { return }
        try data.withUnsafeBytes { rawBuffer in
            guard let basePointer = rawBuffer.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var writtenTotal = 0
            while writtenTotal < data.count {
                let written = outputStream.write(basePointer + writtenTotal, maxLength: data.count - writtenTotal)
                if written > 0 {
                    writtenTotal += written
                } else if written == 0 {
                    throw Error.outputStreamFull
                } else {
                    if let error = outputStream.streamError {
                        throw error
                    }
                    throw Error.unknownOutputStreamError
                }
            }
        }
    }
}

fileprivate extension OutputStream {
    @discardableResult
    func write(_ data: Data) -> Int {
        data.withUnsafeBytes {
            if let pointer = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) {
                return write(pointer, maxLength: data.count)
            } else {
                return 0
            }
        }
    }

    @discardableResult
    func write(_ string: String) -> Int {
        write(string.data(using: .utf8)!)
    }
}
