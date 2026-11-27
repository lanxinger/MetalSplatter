import Foundation
import MetalSplatter
import SplatIO
import os

#if canImport(UIKit)
import UIKit
#endif

/// Shared cache for loaded models to avoid duplicate loading between renderers
@MainActor
final class ModelCache {
    static let shared = ModelCache()
    
    private var cache: [ModelIdentifier: CachedModel] = [:]
    private let log = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "com.metalsplatter.sampleapp",
        category: "ModelCache"
    )
    
    private init() {
        // Setup memory pressure monitoring (iOS only)
        #if canImport(UIKit)
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.clearCache()
            }
        }
        #endif
    }
    
    /// Get cached model or load if not cached
    /// - Parameters:
    ///   - identifier: The model identifier
    ///   - securityScopedURL: Optional URL that needs security-scoped access. If provided, the cache will manage the access lifecycle.
    ///   - hasSecurityScopedAccess: Whether startAccessingSecurityScopedResource() has already been called on the URL
    func getModel(_ identifier: ModelIdentifier, securityScopedURL: URL? = nil, hasSecurityScopedAccess: Bool = false) async throws -> CachedModel {
        if var cached = cache[identifier] {
            cached.lastAccessed = Date()
            cache[identifier] = cached // Update the cache with new timestamp
            log.info("Using cached model: \(identifier)")
            // If caller passed a security-scoped URL but we're using cache, release the caller's access
            // since the cached model already has its own access (or doesn't need it)
            if hasSecurityScopedAccess, let url = securityScopedURL {
                url.stopAccessingSecurityScopedResource()
                log.debug("Released redundant security-scoped access for cached model")
            }
            return cached
        }

        log.info("Loading new model: \(identifier)")
        let model = try await loadModel(identifier, securityScopedURL: securityScopedURL, hasSecurityScopedAccess: hasSecurityScopedAccess)
        if let existing = cache.removeValue(forKey: identifier) {
            releaseSecurityAccess(for: existing)
        }
        cache[identifier] = model

        // Clean old/LRU entries if cache exceeds maximum size
        if cache.count > 3 {
            cleanOldEntries(preserving: identifier)
        }

        return model
    }
    
    /// Load model from file
    /// File I/O is performed off the main actor to avoid blocking UI
    private func loadModel(_ identifier: ModelIdentifier, securityScopedURL: URL?, hasSecurityScopedAccess: Bool) async throws -> CachedModel {
        defer {
            // File contents are fully loaded into memory by readScene(), so release
            // security-scoped resource access immediately on both success and failure.
            if hasSecurityScopedAccess, let url = securityScopedURL {
                url.stopAccessingSecurityScopedResource()
                log.debug("Released security-scoped access after load for: \(url.lastPathComponent)")
            }
        }

        switch identifier {
        case .gaussianSplat(let url):
            // Perform file I/O and parsing off the main actor
            let (points, renderMode) = try await Task.detached(priority: .userInitiated) {
                let reader = try AutodetectSceneReader(url)
                let pts = try reader.readScene()
                let renderMode: SplatRenderer.SplatRenderMode =
                    reader.renderMode == .mip ? .mip : .standard
                return (pts, renderMode)
            }.value

            return CachedModel(
                identifier: identifier,
                points: points,
                lastAccessed: Date(),
                securityScopedURL: nil,
                hasSecurityScopedAccess: false,
                renderMode: renderMode
            )

        case .sampleBox:
            return CachedModel(
                identifier: identifier,
                points: [],
                lastAccessed: Date(),
                securityScopedURL: nil,
                hasSecurityScopedAccess: false
            )
        }
    }
    
    /// Clean old cache entries and enforce LRU size bound
    private func cleanOldEntries(preserving newestKey: ModelIdentifier? = nil, maxEntries: Int = 3) {
        let cutoff = Date().addingTimeInterval(-300) // 5 minutes
        let oldKeys = cache.compactMap { key, model in
            (key != newestKey && model.lastAccessed < cutoff) ? key : nil
        }

        for key in oldKeys {
            if let model = cache.removeValue(forKey: key) {
                releaseSecurityAccess(for: model)
                log.info("Removed old cached model: \(key)")
            }
        }

        if cache.count > maxEntries {
            let lruKeys = cache
                .filter { $0.key != newestKey }
                .sorted { $0.value.lastAccessed < $1.value.lastAccessed }
                .map(\.key)
            let excessCount = cache.count - maxEntries
            for key in lruKeys.prefix(excessCount) {
                if let model = cache.removeValue(forKey: key) {
                    releaseSecurityAccess(for: model)
                    log.info("Evicted LRU cached model: \(key)")
                }
            }
        }
    }

    /// Release security-scoped resource access for a model
    private func releaseSecurityAccess(for model: CachedModel) {
        if model.hasSecurityScopedAccess, let url = model.securityScopedURL {
            url.stopAccessingSecurityScopedResource()
            log.debug("Released security-scoped access for: \(url.lastPathComponent)")
        }
    }
    
    /// Clear all cached models
    func clearCache() {
        let count = cache.count
        // Release security-scoped access for all cached models before clearing
        for model in cache.values {
            releaseSecurityAccess(for: model)
        }
        cache.removeAll()
        if count > 0 {
            log.info("Cleared \(count) cached models due to memory pressure")
        }
    }
    
    /// Remove specific model from cache
    func invalidate(_ identifier: ModelIdentifier) {
        if let model = cache.removeValue(forKey: identifier) {
            releaseSecurityAccess(for: model)
            log.info("Invalidated cached model: \(identifier)")
        }
    }
}

/// Cached model data
struct CachedModel {
    let identifier: ModelIdentifier
    let points: [SplatScenePoint]
    var lastAccessed: Date
    /// Security-scoped URL that should be released when this model is evicted
    let securityScopedURL: URL?
    /// Whether security-scoped access was started for this URL
    let hasSecurityScopedAccess: Bool
    /// Brush-compatible render mode derived from source metadata.
    var renderMode: SplatRenderer.SplatRenderMode = .standard
}
