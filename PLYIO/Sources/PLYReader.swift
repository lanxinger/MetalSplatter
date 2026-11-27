import Foundation

public protocol PLYReaderDelegate {
    func didStartReading(withHeader header: PLYHeader)
    func didRead(element: PLYElement, typeIndex: Int, withHeader elementHeader: PLYHeader.Element)
    func didFinishReading()
    func didFailReading(withError error: Swift.Error?)
}

public class PLYReader {
    public enum Error: LocalizedError {
        case cannotOpenSource(URL)
        case readError
        case headerStartMissing
        case headerEndMissing
        case headerTooLarge
        case unexpectedEndOfFile
        case internalConsistency

        public var errorDescription: String? {
            switch self {
            case .cannotOpenSource(let url):
                "Cannot open source file at \(url)"
            case .readError:
                "Error while reading input"
            case .headerStartMissing:
                "Header start missing"
            case .headerEndMissing:
                "Header end missing"
            case .headerTooLarge:
                "PLY header exceeds maximum allowed size (1 MB)"
            case .unexpectedEndOfFile:
                "Unexpected end-of-file while reading input"
            case .internalConsistency:
                "Internal error in PLYReader"
            }
        }
    }

    enum Constants {
        static let headerStartKeyword = "\(PLYHeader.Keyword.ply.rawValue)".data(using: .utf8)!
        static let headerEndKeyword = "\(PLYHeader.Keyword.endHeader.rawValue)".data(using: .utf8)!
        // Hold up to 16k of data at once before reclaiming. Higher numbers will use more data, but lower numbers will result in more frequent, somewhat expensive "move bytes" operations.
        static let bodySizeForReclaim = 16*1024
        // Maximum header size to prevent memory exhaustion from malicious files (1 MB is very generous)
        static let maxHeaderSize = 1024 * 1024

        static let cr = UInt8(ascii: "\r")
        static let lf = UInt8(ascii: "\n")
        static let space = UInt8(ascii: " ")
        static let tab = UInt8(ascii: "\t")
    }

    private enum Phase {
        case unstarted
        case header
        case body
    }

    private var inputStream: InputStream
    private var sourceURL: URL? = nil
    private var header: PLYHeader? = nil
    private var body = Data()
    private var bodyOffset: Int = 0
    private var currentElementGroup: Int = 0
    private var currentElementCountInGroup: Int = 0
    private var reusableElement = PLYElement(properties: [])

    public init(_ inputStream: InputStream) {
        self.inputStream = inputStream
    }

    public convenience init(_ url: URL) throws {
        guard let inputStream = InputStream(url: url) else {
            throw Error.cannotOpenSource(url)
        }
        self.init(inputStream)
        self.sourceURL = url
    }

    public func read(to delegate: PLYReaderDelegate) {
        header = nil
        body = Data()
        bodyOffset = 0
        currentElementGroup = 0
        currentElementCountInGroup = 0

        // Use adaptive buffer sizing based on file size when available
        let bufferSize: Int
        if let url = sourceURL,
           let resourceValues = try? url.resourceValues(forKeys: [.fileSizeKey]),
           let size = resourceValues.fileSize {
            // Adaptive buffering: larger files get larger buffers
            switch size {
            case 0..<(1024 * 1024):  // < 1MB
                bufferSize = 8 * 1024    // 8KB for small files
            case (1024 * 1024)..<(10 * 1024 * 1024):  // 1MB - 10MB
                bufferSize = 256 * 1024  // 256KB for medium files
            default:  // > 10MB
                bufferSize = 1024 * 1024 // 1MB for large files
            }
        } else {
            bufferSize = 256 * 1024  // 256KB default (32x improvement from 8KB)
        }
        let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: bufferSize)
        defer { buffer.deallocate() }
        var headerData = Data()

        inputStream.open()
        defer { inputStream.close() }

        var phase: Phase = .unstarted

        while true {
            let readResult = inputStream.read(buffer, maxLength: bufferSize)
            let bytesRead: Int
            switch readResult {
            case -1:
                delegate.didFailReading(withError: Error.readError)
                return
            case 0:
                switch phase {
                case .unstarted:
                    delegate.didFailReading(withError: Error.unexpectedEndOfFile)
                    return
                case .header:
                    delegate.didFailReading(withError: Error.headerEndMissing)
                    return
                case .body:
                    // Reprocess the remaining data, now with isEOF = true, since that might mean a successful completion (e.g. ASCII data missing a final EOL)
                    do {
                        try processBody(delegate: delegate, isEOF: true)
                    } catch {
                        delegate.didFailReading(withError: error)
                        return
                    }
                    if isComplete {
                        delegate.didFinishReading()
                        return
                    }
                }
                delegate.didFailReading(withError: Error.unexpectedEndOfFile)
                return
            default:
                bytesRead = readResult
            }

            var bufferIndex = 0
            while bufferIndex < bytesRead {
                switch phase {
                case .unstarted:
                    headerData.append(buffer[bufferIndex])
                    bufferIndex += 1

                    // Check header size limit to prevent memory exhaustion
                    if headerData.count >= Constants.maxHeaderSize {
                        delegate.didFailReading(withError: Error.headerTooLarge)
                        return
                    }

                    if let line = Self.latestCompletedHeaderLine(in: headerData) {
                        if line.elementsEqual(Constants.headerStartKeyword) {
                            // Found header start token. Continue to read actual header
                            phase = .header
                        } else {
                            // Beginning of stream didn't match header start keyword; fail
                            delegate.didFailReading(withError: Error.headerStartMissing)
                            return
                        }
                    }
                case .header:
                    // Check header size limit to prevent memory exhaustion
                    if headerData.count >= Constants.maxHeaderSize {
                        delegate.didFailReading(withError: Error.headerTooLarge)
                        return
                    }
                    headerData.append(buffer[bufferIndex])
                    bufferIndex += 1
                    if let line = Self.latestCompletedHeaderLine(in: headerData),
                       line.elementsEqual(Constants.headerEndKeyword) {
                        do {
                            let header = try PLYHeader.decodeASCII(from: headerData)
                            self.header = header
                            phase = .body
                            delegate.didStartReading(withHeader: header)
                            advancePastEmptyElementGroups()
                            if isComplete {
                                delegate.didFinishReading()
                                return
                            }
                        } catch {
                            delegate.didFailReading(withError: error)
                            return
                        }
                    }
                case .body:
                    if bufferIndex == 0 {
                        body.append(buffer, count: bytesRead)
                    } else if bufferIndex < bytesRead {
                        body.append(buffer + bufferIndex, count: bytesRead - bufferIndex)
                    }
                    bufferIndex = bytesRead
                    do {
                        try processBody(delegate: delegate, isEOF: false)
                    } catch {
                        delegate.didFailReading(withError: error)
                        return
                    }
                    if isComplete {
                        delegate.didFinishReading()
                        return
                    }
                    reclaimBodyIfNeeded()
                }
            }
        }
    }

    /// Returns the most recently completed header line, excluding trailing newline and optional carriage return.
    /// Only returns a line when `data` ends with `\n`.
    private static func latestCompletedHeaderLine(in data: Data) -> Data.SubSequence? {
        guard !data.isEmpty, data.last == Constants.lf else { return nil }

        let lineFeedIndex = data.index(before: data.endIndex)
        let contentSearchEnd = lineFeedIndex
        let lineStart = data[..<contentSearchEnd].lastIndex(of: Constants.lf).map { data.index(after: $0) } ?? data.startIndex

        // Ignore trailing whitespace (including the CR of CRLF), as some writers emit "end_header ".
        var lineEnd = contentSearchEnd
        while lineEnd > lineStart && [Constants.cr, Constants.space, Constants.tab].contains(data[data.index(before: lineEnd)]) {
            lineEnd = data.index(before: lineEnd)
        }

        return data[lineStart..<lineEnd]
    }

    private var isComplete: Bool {
        guard let header else { return false }
        return currentElementGroup == header.elements.count
    }

    private func advancePastEmptyElementGroups() {
        guard let header else { return }
        while !isComplete && currentElementCountInGroup == header.elements[currentElementGroup].count {
            currentElementGroup += 1
            currentElementCountInGroup = 0
        }
    }

    // Maybe remove already-processed bytes from body, to reclaim memory
    private func reclaimBodyIfNeeded() {
        // Amortized O(1) reclamation strategy:
        // removeSubrange(0..<N) is O(M) where M = remaining bytes.
        // By only compacting when consumed bytes >= remaining bytes,
        // we ensure each byte is copied at most once per "doubling",
        // giving O(N) total copy operations instead of O(N²).
        guard bodyOffset > 0 else { return }

        let remaining = body.count - bodyOffset

        // Reclaim when:
        // 1. Buffer is large enough to be worth compacting
        // 2. Consumed portion >= remaining (amortization condition)
        guard body.count >= Constants.bodySizeForReclaim,
              bodyOffset >= remaining else { return }

        body.removeSubrange(0..<bodyOffset)
        bodyOffset = body.startIndex
    }

    private func processBody(delegate: PLYReaderDelegate,
                             isEOF: Bool) throws {
        guard let header else {
            throw Error.internalConsistency
        }

        switch header.format {
        case .ascii:
            let startOffset = bodyOffset
            let totalBodyCount = body.count
            guard startOffset < totalBodyCount else { return }
            var consumedBytes = 0
            defer { bodyOffset += consumedBytes }
            try body.withUnsafeMutableBytes { (bodyUnsafeRawBufferPointer: UnsafeMutableRawBufferPointer) in
                guard let baseBytePointer = bodyUnsafeRawBufferPointer.bindMemory(to: UInt8.self).baseAddress else {
                    // Empty buffer - nothing to process
                    return
                }
                let bodyUnsafeBytePointer = baseBytePointer + startOffset
                var bodyUnsafeBytePointerOffset = 0
                let bodyUnsafeBytePointerCount = totalBodyCount - startOffset
                while !isComplete {
                    let elementHeader = header.elements[self.currentElementGroup]

                    let lineStart = bodyUnsafeBytePointerOffset
                    var firstNewlineIndex = lineStart
                    var newlineFound = false
                    while !newlineFound && firstNewlineIndex < bodyUnsafeBytePointerCount {
                        let byte = (bodyUnsafeBytePointer + firstNewlineIndex).pointee
                        newlineFound = byte == Constants.cr || byte == Constants.lf
                        if !newlineFound {
                            firstNewlineIndex += 1
                        }
                    }

                    let lineLength = firstNewlineIndex - lineStart
                    if firstNewlineIndex < bodyUnsafeBytePointerCount {
                        bodyUnsafeBytePointerOffset = firstNewlineIndex + 1
                    } else if isEOF {
                        bodyUnsafeBytePointerOffset = bodyUnsafeBytePointerCount
                    } else {
                        return
                    }

                    consumedBytes += (bodyUnsafeBytePointerOffset - lineStart)

                    if lineLength == 0 {
                        continue
                    }

                    try reusableElement.decodeASCII(type: elementHeader,
                                                    fromMutable: bodyUnsafeBytePointer,
                                                    at: lineStart,
                                                    bodySize: lineLength,
                                                    elementIndex: currentElementCountInGroup)

                    delegate.didRead(element: reusableElement, typeIndex: self.currentElementGroup, withHeader: elementHeader)
                    currentElementCountInGroup += 1
                    advancePastEmptyElementGroups()
                }
            }
        case .binaryBigEndian, .binaryLittleEndian:
            let startOffset = bodyOffset
            let totalBodyCount = body.count
            guard startOffset < totalBodyCount else { return }
            var consumedBytes = 0
            defer { bodyOffset += consumedBytes }
            try body.withUnsafeBytes { (bodyUnsafeRawBufferPointer: UnsafeRawBufferPointer) in
                guard let baseRawPointer = bodyUnsafeRawBufferPointer.baseAddress else {
                    // Empty buffer - nothing to process
                    return
                }
                let bodyUnsafeRawPointer = baseRawPointer + startOffset
                let availableCount = totalBodyCount - startOffset
                var bodyUnsafeRawPointerOffset = 0
                while !isComplete {
                    let elementHeader = header.elements[self.currentElementGroup]

                    guard let bytesConsumed = try reusableElement.tryDecodeBinary(type: elementHeader,
                                                                                  from: bodyUnsafeRawPointer,
                                                                                  at: bodyUnsafeRawPointerOffset,
                                                                                  bodySize: availableCount - bodyUnsafeRawPointerOffset,
                                                                                  bigEndian: header.format == .binaryBigEndian) else {
                        // Insufficient data available
                        return
                    }
                    guard bytesConsumed > 0 else {
                        // Zero-byte element would cause infinite loop - treat as corrupted file
                        throw Error.internalConsistency
                    }
                    consumedBytes += bytesConsumed
                    bodyUnsafeRawPointerOffset += bytesConsumed

                    delegate.didRead(element: reusableElement, typeIndex: currentElementGroup, withHeader: elementHeader)
                    currentElementCountInGroup += 1
                    advancePastEmptyElementGroups()
                }
            }
        }
    }
}

fileprivate extension Data {
    func hasSuffix(_ data: Data) -> Bool {
        count >= data.count && self[(count - data.count)...] == data
    }
}
