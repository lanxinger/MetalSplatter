import Foundation

/// Error thrown when scene reading times out or fails without a specific error
public enum SplatSceneReaderError: LocalizedError {
    case timeout
    case unknown

    public var errorDescription: String? {
        switch self {
        case .timeout:
            return "Scene reading timed out"
        case .unknown:
            return "Scene reading failed with an unknown error"
        }
    }
}

/// Default implementation of `readScene()` for existing readers that use the delegate pattern
extension SplatSceneReader {
    public func readScene() throws -> [SplatScenePoint] {
        let collector = PointCollector()
        read(to: collector)

        // Wait for completion (handles both sync and potential async implementations)
        // Current implementations are synchronous, so this returns immediately.
        // Timeout of 5 minutes handles very large files while preventing infinite hangs.
        try collector.waitForCompletion(timeout: 300.0)

        let result = collector.takeResult()
        if let error = result.error {
            throw error
        }

        return result.points
    }

    /// Reads the scene and reorders points using Morton code ordering for improved GPU cache coherency.
    ///
    /// Morton ordering clusters spatially nearby 3D points together in memory, which can significantly
    /// improve rendering performance for large scenes by reducing GPU cache misses.
    ///
    /// - Parameter useParallel: If true, uses parallel computation for large datasets (>100K points)
    /// - Returns: Array of splat scene points reordered by Morton code
    public func readSceneWithMortonOrdering(useParallel: Bool = true) throws -> [SplatScenePoint] {
        let points = try readScene()

        guard points.count > 1 else { return points }

        // Use parallel version for large datasets
        if useParallel && points.count > 100_000 {
            return MortonOrder.reorderParallel(points)
        } else {
            return MortonOrder.reorder(points)
        }
    }
}

/// Helper class to collect points from a delegate-based reader
private final class PointCollector: SplatSceneReaderDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var points: [SplatScenePoint] = []
    private var error: Error?
    private let semaphore = DispatchSemaphore(value: 0)
    private var completed = false

    /// The count comes from a file header, before any data backs it, so a corrupt one could ask
    /// for an impossible allocation. Reserve at most this many points; larger scenes grow.
    private static let maximumReservation = 1 << 22

    func didStartReading(withPointCount pointCount: UInt32?) {
        if let count = pointCount {
            lock.lock()
            points.reserveCapacity(min(Int(count), Self.maximumReservation))
            lock.unlock()
        }
    }

    func didRead(points: [SplatScenePoint]) {
        lock.lock()
        self.points.append(contentsOf: points)
        lock.unlock()
    }

    func didFinishReading() {
        lock.lock()
        let shouldSignal = !completed
        completed = true
        lock.unlock()
        if shouldSignal {
            semaphore.signal()
        }
    }

    func didFailReading(withError error: Error?) {
        lock.lock()
        let shouldSignal = !completed
        self.error = error ?? SplatSceneReaderError.unknown
        completed = true
        lock.unlock()
        if shouldSignal {
            semaphore.signal()
        }
    }

    /// Wait for the reading to complete with a timeout
    func waitForCompletion(timeout: TimeInterval) throws {
        lock.lock()
        let alreadyCompleted = completed
        lock.unlock()
        // If already completed (synchronous read), return immediately
        if alreadyCompleted { return }

        let result = semaphore.wait(timeout: .now() + timeout)
        if result == .timedOut {
            throw SplatSceneReaderError.timeout
        }
    }

    func takeResult() -> (points: [SplatScenePoint], error: Error?) {
        lock.lock()
        defer { lock.unlock() }
        return (points, error)
    }
}
