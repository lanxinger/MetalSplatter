import Foundation
import simd
import ZIPFoundation

public class SplatSOGSZipReader: SplatSceneReader {
    public enum SOGSZipError: Error {
        case notAZipFile
        case failedToExtract
        case missingMetaJson
        case invalidSOGSStructure
        case unsafeEntryPath(String)
    }
    
    private let zipURL: URL
    private let extractedURL: URL
    private var actualReader: SplatSOGSSceneReader?
    
    public init(_ zipURL: URL) throws {
        self.zipURL = zipURL

        // Create a temporary directory for extraction
        let tempDir = FileManager.default.temporaryDirectory
        self.extractedURL = tempDir.appendingPathComponent("sogs_\(UUID().uuidString)")

        print("SplatSOGSZipReader: Initializing with ZIP: \(zipURL.path)")
        print("SplatSOGSZipReader: Will extract to: \(extractedURL.path)")

        // Validate it's a ZIP file
        guard zipURL.pathExtension.lowercased() == "zip" else {
            throw SOGSZipError.notAZipFile
        }

        // Ensure cleanup on any failure after extraction directory is created
        var extractionSucceeded = false
        defer {
            if !extractionSucceeded {
                cleanupExtractedFiles()
            }
        }

        // Extract the ZIP file
        try extractZipFile()

        // Find and validate meta.json
        let metaURL = try findMetaJson()

        // Create the actual SOGS reader with the extracted files
        self.actualReader = try SplatSOGSSceneReader(metaURL)

        extractionSucceeded = true
    }
    
    deinit {
        // Clean up extracted files
        cleanupExtractedFiles()
    }
    
    private func extractZipFile() throws {
        print("SplatSOGSZipReader: Extracting ZIP file...")

        // Create extraction directory
        try FileManager.default.createDirectory(at: extractedURL, withIntermediateDirectories: true)

        // Use ZIPFoundation to extract the archive
        let archive: Archive
        do {
            archive = try Archive(url: zipURL, accessMode: .read)
        } catch {
            throw SOGSZipError.failedToExtract
        }

        // Resolve the extraction directory to a canonical path for comparison
        let canonicalExtractedPath = extractedURL.standardizedFileURL.path
        let canonicalPrefix = canonicalExtractedPath.hasSuffix("/") ? canonicalExtractedPath : canonicalExtractedPath + "/"
        let maxTotalUncompressedBytes: UInt64 = 1024 * 1024 * 1024 // 1 GB safety limit
        var totalUncompressedBytes: UInt64 = 0

        for entry in archive {
            // Zip Slip protection: reject symlinks and unsafe paths
            if entry.type == .symlink {
                throw SOGSZipError.unsafeEntryPath(entry.path)
            }

            let entryPath = entry.path

            // Reject absolute paths and path traversal components
            if entryPath.hasPrefix("/") || entryPath.contains("\\") {
                throw SOGSZipError.unsafeEntryPath(entryPath)
            }
            let components = entryPath.split(separator: "/", omittingEmptySubsequences: false)
            if components.contains("..") {
                throw SOGSZipError.unsafeEntryPath(entryPath)
            }

            let entryURL = extractedURL.appendingPathComponent(entryPath)

            // Final check: ensure the resolved path is strictly under the extraction directory
            let canonicalEntryPath = entryURL.standardizedFileURL.path
            guard canonicalEntryPath.hasPrefix(canonicalPrefix) else {
                throw SOGSZipError.unsafeEntryPath(entryPath)
            }

            if entry.type == .directory {
                try FileManager.default.createDirectory(at: entryURL, withIntermediateDirectories: true)
                continue
            }

            let (newTotal, overflow) = totalUncompressedBytes.addingReportingOverflow(entry.uncompressedSize)
            guard !overflow, newTotal <= maxTotalUncompressedBytes else {
                throw SOGSZipError.failedToExtract
            }
            totalUncompressedBytes = newTotal

            // Create intermediate directories if needed
            let entryDirectory = entryURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: entryDirectory, withIntermediateDirectories: true)

            // Extract the file
            _ = try archive.extract(entry, to: entryURL)
            print("SplatSOGSZipReader: Extracted: \(entry.path)")
        }

        print("SplatSOGSZipReader: Successfully extracted ZIP")
    }
    
    private func findMetaJson() throws -> URL {
        print("SplatSOGSZipReader: Looking for meta.json in extracted files...")
        
        let fileManager = FileManager.default
        let enumerator = fileManager.enumerator(at: extractedURL, 
                                               includingPropertiesForKeys: nil,
                                               options: [.skipsHiddenFiles])
        
        while let fileURL = enumerator?.nextObject() as? URL {
            if fileURL.lastPathComponent.lowercased() == "meta.json" {
                print("SplatSOGSZipReader: Found meta.json at: \(fileURL.path)")
                
                // Validate it's a SOGS meta.json
                if let data = try? Data(contentsOf: fileURL),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   json["means"] != nil && json["scales"] != nil && json["quats"] != nil {
                    return fileURL
                }
            }
        }
        
        throw SOGSZipError.missingMetaJson
    }
    
    private func cleanupExtractedFiles() {
        do {
            if FileManager.default.fileExists(atPath: extractedURL.path) {
                try FileManager.default.removeItem(at: extractedURL)
                print("SplatSOGSZipReader: Cleaned up extracted files")
            }
        } catch {
            print("SplatSOGSZipReader: Failed to cleanup extracted files: \(error)")
        }
    }
    
    /// Whether `meta.json` asks for antialiased (mip) rendering.
    public var isAntialiased: Bool {
        actualReader?.isAntialiased ?? false
    }

    public func readScene() throws -> [SplatScenePoint] {
        guard let reader = actualReader else {
            throw SOGSZipError.invalidSOGSStructure
        }
        return try reader.readScene()
    }
    
    public func read(to delegate: SplatSceneReaderDelegate) {
        guard let reader = actualReader else {
            delegate.didFailReading(withError: SOGSZipError.invalidSOGSStructure)
            return
        }
        reader.read(to: delegate)
    }
}
