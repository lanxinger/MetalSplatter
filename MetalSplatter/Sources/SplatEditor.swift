import Foundation
import simd
import SplatIO

public struct EditableSplatState: OptionSet, Sendable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public static let selected = EditableSplatState(rawValue: 1 << 0)
    public static let hidden = EditableSplatState(rawValue: 1 << 1)
    public static let locked = EditableSplatState(rawValue: 1 << 2)
    public static let deleted = EditableSplatState(rawValue: 1 << 3)
}

public enum SelectionCombineMode: UInt32, Sendable {
    case replace = 0
    case add = 1
    case subtract = 2
}

public enum SplatCutPlaneSide: String, Sendable {
    case negative
    case positive
}

public struct SplatCutPlane: Sendable {
    public var point: SIMD3<Float>
    public var normal: SIMD3<Float>

    public init(point: SIMD3<Float>, normal: SIMD3<Float>) {
        self.point = point

        let length = simd_length(normal)
        if length > .ulpOfOne {
            self.normal = normal / length
        } else {
            self.normal = SIMD3<Float>(0, 1, 0)
        }
    }
}

public enum SplatSelectionQuery: Sendable {
    case point(normalized: SIMD2<Float>, radius: Float = 0.04)
    case rect(normalizedMin: SIMD2<Float>, normalizedMax: SIMD2<Float>)
    case mask(alphaMask: Data, size: SIMD2<Int>)
    case sphere(center: SIMD3<Float>, radius: Float)
    case box(center: SIMD3<Float>, extents: SIMD3<Float>)
}

public struct SplatEditTransform: Sendable {
    public var translation: SIMD3<Float>
    public var rotation: simd_quatf
    public var scale: SIMD3<Float>

    public init(
        translation: SIMD3<Float> = .zero,
        rotation: simd_quatf = simd_quatf(angle: 0, axis: SIMD3<Float>(0, 1, 0)),
        scale: SIMD3<Float> = SIMD3<Float>(repeating: 1)
    ) {
        self.translation = translation
        self.rotation = rotation.normalized
        self.scale = scale
    }

    public static let identity = SplatEditTransform()
}

public enum SplatTransformPreviewScope: Sendable {
    case selection
    case selectionOrVisible
}

public struct SplatSelectionBounds: Sendable {
    public var min: SIMD3<Float>
    public var max: SIMD3<Float>

    public init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    public var center: SIMD3<Float> {
        (min + max) * 0.5
    }
}

public enum OutlierSelectionScope: Sendable {
    case selectionIfAvailable
    case selectionOnly
    case visibleOnly
}

public enum OutlierVoxelConnectivity: Sendable {
    case axisAligned
    case allNeighbors
}

public struct OutlierSelectionConfig: Sendable {
    public var scope: OutlierSelectionScope
    public var voxelFractionOfBounds: Float
    public var minimumVoxelSize: Float
    public var maximumVoxelSize: Float
    public var scaleInfluence: Float
    public var coreDensityThreshold: Float
    public var annexDensityThreshold: Float
    public var largeSplatPenalty: Float
    public var minimumOpacityWeight: Float
    public var connectivity: OutlierVoxelConnectivity

    public init(
        scope: OutlierSelectionScope = .selectionIfAvailable,
        voxelFractionOfBounds: Float = 0.035,
        minimumVoxelSize: Float = 0.02,
        maximumVoxelSize: Float = 0.25,
        scaleInfluence: Float = 1.5,
        coreDensityThreshold: Float = 0.35,
        annexDensityThreshold: Float = 0.08,
        largeSplatPenalty: Float = 1.0,
        minimumOpacityWeight: Float = 0.05,
        connectivity: OutlierVoxelConnectivity = .allNeighbors
    ) {
        self.scope = scope
        self.voxelFractionOfBounds = voxelFractionOfBounds
        self.minimumVoxelSize = minimumVoxelSize
        self.maximumVoxelSize = maximumVoxelSize
        self.scaleInfluence = scaleInfluence
        self.coreDensityThreshold = coreDensityThreshold
        self.annexDensityThreshold = annexDensityThreshold
        self.largeSplatPenalty = largeSplatPenalty
        self.minimumOpacityWeight = minimumOpacityWeight
        self.connectivity = connectivity
    }
}

public struct SplatEditorSnapshot: Sendable {
    public var totalCount: Int
    public var visibleCount: Int
    public var selectedCount: Int
    public var hiddenCount: Int
    public var deletedCount: Int
    public var lockedCount: Int
    public var visibleBounds: SplatSelectionBounds?
    public var selectionBounds: SplatSelectionBounds?
}

public enum SplatEditorError: LocalizedError, Sendable {
    case rendererPointCountMismatch(renderer: Int, editor: Int)
    case previewTransformNotActive
    case invalidMaskSize
    case selectionEngineUnavailable
    case unsupportedSphericalHarmonicCoefficientCount(Int)

    public var errorDescription: String? {
        switch self {
        case let .unsupportedSphericalHarmonicCoefficientCount(count):
            return "Cannot rotate spherical harmonics with \(count) coefficients; supported degrees are zero through four"
        case let .rendererPointCountMismatch(renderer, editor):
            return "Renderer/editor point count mismatch: renderer has \(renderer), editor has \(editor)"
        case .previewTransformNotActive:
            return "No preview transform is active"
        case .invalidMaskSize:
            return "Mask data does not match the declared dimensions"
        case .selectionEngineUnavailable:
            return "The Metal selection engine is unavailable"
        }
    }
}

struct EditableSplatStateChange: Sendable {
    var index: Int
    var oldState: EditableSplatState
    var newState: EditableSplatState
}

struct EditableSplatPointChange: Sendable {
    var index: Int
    var oldPoint: SplatScenePoint
    var newPoint: SplatScenePoint
}

struct EditableSplatStoreSnapshot: Sendable {
    var points: [SplatScenePoint]
    var states: [EditableSplatState]
    var sceneIndices: [UInt32]
}

enum SplatEditHistoryEntry: Sendable {
    case states([EditableSplatStateChange])
    case points([EditableSplatPointChange])
    case snapshot(before: EditableSplatStoreSnapshot, after: EditableSplatStoreSnapshot)
}

struct EditableSplatStore: Sendable {
    private struct VoxelKey: Hashable, Sendable {
        var x: Int32
        var y: Int32
        var z: Int32
    }

    private struct OutlierVoxel: Sendable {
        var score: Float = 0
        var indices: [Int] = []
    }

    struct ProjectedCandidate: Sendable {
        var index: Int
        var normalized: SIMD2<Float>
        var opacity: Float
        var radius: Float
    }

    var points: [SplatScenePoint]
    var states: [EditableSplatState]
    var sceneIndices: [UInt32]
    private var selectedIndexSet: Set<Int>

    init(points: [SplatScenePoint], sceneIndices: [UInt32]? = nil) {
        self.points = points
        self.states = Array(repeating: [], count: points.count)
        self.selectedIndexSet = []
        if let sceneIndices, sceneIndices.count == points.count {
            self.sceneIndices = sceneIndices
        } else {
            self.sceneIndices = Array(repeating: 0, count: points.count)
        }
    }

    var snapshot: EditableSplatStoreSnapshot {
        EditableSplatStoreSnapshot(points: points, states: states, sceneIndices: sceneIndices)
    }

    mutating func restore(_ snapshot: EditableSplatStoreSnapshot) {
        points = snapshot.points
        states = snapshot.states
        sceneIndices = snapshot.sceneIndices
        rebuildSelectionIndexSet()
    }

    var selectedIndices: [Int] {
        selectedIndexSet.sorted()
    }

    var selectableIndices: [Int] {
        states.indices.filter(isSelectable)
    }

    var visiblePoints: [SplatScenePoint] {
        points.enumerated().compactMap { index, point in
            let state = states[index]
            guard !state.contains(.hidden), !state.contains(.deleted) else {
                return nil
            }
            return point
        }
    }

    func snapshotSummary() -> SplatEditorSnapshot {
        var visibleCount = 0
        var selectedCount = 0
        var hiddenCount = 0
        var deletedCount = 0
        var lockedCount = 0
        var visibleMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var visibleMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var hasVisibleBounds = false
        var selectionMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var selectionMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var hasSelectionBounds = false

        for (index, point) in points.enumerated() {
            let state = states[index]
            if state.contains(.selected) {
                selectedCount += 1
                selectionMin = simd_min(selectionMin, point.position)
                selectionMax = simd_max(selectionMax, point.position)
                hasSelectionBounds = true
            }
            if state.contains(.hidden) {
                hiddenCount += 1
            }
            if state.contains(.deleted) {
                deletedCount += 1
            }
            if state.contains(.locked) {
                lockedCount += 1
            }
            if !state.contains(.hidden), !state.contains(.deleted) {
                visibleCount += 1
                visibleMin = simd_min(visibleMin, point.position)
                visibleMax = simd_max(visibleMax, point.position)
                hasVisibleBounds = true
            }
        }

        return SplatEditorSnapshot(
            totalCount: points.count,
            visibleCount: visibleCount,
            selectedCount: selectedCount,
            hiddenCount: hiddenCount,
            deletedCount: deletedCount,
            lockedCount: lockedCount,
            visibleBounds: hasVisibleBounds ? SplatSelectionBounds(min: visibleMin, max: visibleMax) : nil,
            selectionBounds: hasSelectionBounds ? SplatSelectionBounds(min: selectionMin, max: selectionMax) : nil
        )
    }

    mutating func applySelection(indices: [Int], mode: SelectionCombineMode) -> [EditableSplatStateChange] {
        let selectable = normalizedSelectableIndices(indices)

        var changes: [EditableSplatStateChange] = []
        switch mode {
        case .replace:
            let previousSelection = selectedIndices
            var previousCursor = 0
            var selectableCursor = 0

            while previousCursor < previousSelection.count || selectableCursor < selectable.count {
                if selectableCursor >= selectable.count {
                    let index = previousSelection[previousCursor]
                    previousCursor += 1
                    recordStateChange(at: index, into: &changes) { state in
                        state.remove(.selected)
                    }
                } else if previousCursor >= previousSelection.count {
                    let index = selectable[selectableCursor]
                    selectableCursor += 1
                    recordStateChange(at: index, into: &changes) { state in
                        state.insert(.selected)
                    }
                } else {
                    let previous = previousSelection[previousCursor]
                    let next = selectable[selectableCursor]
                    if previous == next {
                        previousCursor += 1
                        selectableCursor += 1
                    } else if previous < next {
                        previousCursor += 1
                        recordStateChange(at: previous, into: &changes) { state in
                            state.remove(.selected)
                        }
                    } else {
                        selectableCursor += 1
                        recordStateChange(at: next, into: &changes) { state in
                            state.insert(.selected)
                        }
                    }
                }
            }
        case .add:
            for index in selectable {
                recordStateChange(at: index, into: &changes) { state in
                    state.insert(.selected)
                }
            }
        case .subtract:
            for index in selectable {
                recordStateChange(at: index, into: &changes) { state in
                    state.remove(.selected)
                }
            }
        }

        return changes
    }

    mutating func hideSelection() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in Array(selectedIndexSet) {
            recordStateChange(at: index, into: &changes) { state in
                state.insert(.hidden)
                state.remove(.selected)
            }
        }
        return changes
    }

    mutating func lockSelection() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in Array(selectedIndexSet) {
            recordStateChange(at: index, into: &changes) { state in
                state.insert(.locked)
                state.remove(.selected)
            }
        }
        return changes
    }

    mutating func selectAllVisible() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in states.indices where isSelectable(index) {
            recordStateChange(at: index, into: &changes) { state in
                state.insert(.selected)
            }
        }
        return changes
    }

    mutating func clearSelection() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in Array(selectedIndexSet) {
            recordStateChange(at: index, into: &changes) { state in
                state.remove(.selected)
            }
        }
        return changes
    }

    mutating func invertSelection() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in states.indices where isSelectable(index) {
            recordStateChange(at: index, into: &changes) { state in
                if state.contains(.selected) {
                    state.remove(.selected)
                } else {
                    state.insert(.selected)
                }
            }
        }
        return changes
    }

    mutating func unhideAll() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in states.indices {
            recordStateChange(at: index, into: &changes) { state in
                state.remove(.hidden)
            }
        }
        return changes
    }

    mutating func unlockAll() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in states.indices {
            recordStateChange(at: index, into: &changes) { state in
                state.remove(.locked)
            }
        }
        return changes
    }

    mutating func restoreDeleted() -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in states.indices {
            recordStateChange(at: index, into: &changes) { state in
                state.remove(.deleted)
            }
        }
        return changes
    }

    mutating func deleteSelection() -> [EditableSplatStateChange] {
        delete(indices: Array(selectedIndexSet))
    }

    mutating func delete(indices: [Int]) -> [EditableSplatStateChange] {
        var changes: [EditableSplatStateChange] = []
        for index in indices {
            guard states.indices.contains(index) else { continue }
            recordStateChange(at: index, into: &changes) { state in
                state.insert(.deleted)
                state.remove(.selected)
            }
        }
        return changes
    }

    mutating func applyCommittedTransform(_ transform: SplatEditTransform,
                                          pivot: SIMD3<Float>) throws -> [EditableSplatPointChange] {
        try applyCommittedTransform(transform, pivot: pivot, indices: selectedIndices)
    }

    mutating func applyCommittedTransform(_ transform: SplatEditTransform,
                                          pivot: SIMD3<Float>,
                                          indices: [Int]) throws -> [EditableSplatPointChange] {
        guard !indices.isEmpty else { return [] }

        let shRotation = SphericalHarmonicRotation(rotation: transform.rotation)
        if !shRotation.isIdentity {
            for index in indices {
                if case let .sphericalHarmonic(coefficients) = points[index].color, coefficients.count > 25 {
                    throw SplatEditorError.unsupportedSphericalHarmonicCoefficientCount(coefficients.count)
                }
            }
        }
        var changes: [EditableSplatPointChange] = []
        for index in indices {
            let oldPoint = points[index]
            let newPoint = oldPoint.applying(transform: transform, around: pivot, shRotation: shRotation)
            points[index] = newPoint
            changes.append(EditableSplatPointChange(index: index, oldPoint: oldPoint, newPoint: newPoint))
        }

        return changes
    }

    mutating func duplicateSelection() -> [Int] {
        let sourceIndices = selectedIndices
        guard !sourceIndices.isEmpty else { return [] }

        let insertionStart = points.count
        let duplicates = sourceIndices.map { points[$0] }
        points.append(contentsOf: duplicates)
        sceneIndices.append(contentsOf: sourceIndices.map { sceneIndices[$0] })

        for index in sourceIndices {
            states[index].remove(.selected)
        }

        let duplicateStates = sourceIndices.map { index in
            var state = states[index]
            state.remove([.hidden, .deleted, .locked, .selected])
            state.insert(.selected)
            return state
        }
        states.append(contentsOf: duplicateStates)
        rebuildSelectionIndexSet()

        return Array(insertionStart..<(insertionStart + duplicateStates.count))
    }

    mutating func separateSelection() -> Bool {
        let sourceIndices = selectedIndices
        guard !sourceIndices.isEmpty else { return false }

        points = sourceIndices.map { points[$0] }
        sceneIndices = sourceIndices.map { sceneIndices[$0] }
        states = sourceIndices.map { index in
            var state = states[index]
            state.remove([.hidden, .deleted, .locked])
            state.insert(.selected)
            return state
        }
        rebuildSelectionIndexSet()
        return true
    }

    mutating func applyStateChanges(_ changes: [EditableSplatStateChange], useNewValues: Bool) {
        for change in changes {
            states[change.index] = useNewValues ? change.newState : change.oldState
        }
        rebuildSelectionIndexSet()
    }

    mutating func applyPointChanges(_ changes: [EditableSplatPointChange], useNewValues: Bool) {
        for change in changes {
            points[change.index] = useNewValues ? change.newPoint : change.oldPoint
        }
    }

    func colorMatchIndices(referenceIndex: Int, threshold: Float) -> [Int] {
        guard points.indices.contains(referenceIndex), isSelectable(referenceIndex) else { return [] }

        let clampedThreshold = max(0, min(threshold, 1))
        let reference = points[referenceIndex].color.asLinearFloat

        return points.indices.filter { index in
            guard isSelectable(index) else { return false }
            let color = points[index].color.asLinearFloat
            let delta = simd_abs(color - reference)
            return delta.x <= clampedThreshold && delta.y <= clampedThreshold && delta.z <= clampedThreshold
        }
    }

    func floodFillIndices(seedIndex: Int,
                          threshold: Float,
                          viewport: SplatRenderer.ViewportDescriptor) -> [Int] {
        let candidates = projectedCandidates(viewport: viewport)
        guard let seed = candidates.first(where: { $0.index == seedIndex }) else { return [] }

        let clampedThreshold = max(0.001, min(threshold, 1))
        let cellSize = max(seed.radius * 1.5, 0.01)
        let candidateLookup = Dictionary(uniqueKeysWithValues: candidates.indices.map { (candidates[$0].index, $0) })

        var cells: [SIMD2<Int32>: [Int]] = [:]
        cells.reserveCapacity(candidates.count)

        for candidateIndex in candidates.indices {
            let cell = Self.gridCell(for: candidates[candidateIndex].normalized, cellSize: cellSize)
            cells[cell, default: []].append(candidateIndex)
        }

        var visited: Set<Int> = [seed.index]
        var pending: [Int] = [seed.index]
        var result: [Int] = []

        while let currentPointIndex = pending.popLast(),
              let currentCandidateIndex = candidateLookup[currentPointIndex] {
            let current = candidates[currentCandidateIndex]
            result.append(current.index)

            let searchRadius = max(current.radius * 2.5, cellSize)
            let cellRange = min(max(1, Int(ceil(Double(searchRadius / cellSize)))), 64)
            let currentCell = Self.gridCell(for: current.normalized, cellSize: cellSize)

            for deltaY in -cellRange...cellRange {
                for deltaX in -cellRange...cellRange {
                    let neighborCell = SIMD2<Int32>(
                        currentCell.x + Int32(deltaX),
                        currentCell.y + Int32(deltaY)
                    )
                    guard let neighborIndices = cells[neighborCell] else { continue }

                    for neighborCandidateIndex in neighborIndices {
                        let neighbor = candidates[neighborCandidateIndex]
                        guard !visited.contains(neighbor.index) else { continue }
                        guard abs(neighbor.opacity - current.opacity) <= clampedThreshold else { continue }

                        let combinedRadius = max(searchRadius, neighbor.radius * 2.5)
                        guard simd_distance(current.normalized, neighbor.normalized) <= combinedRadius else { continue }

                        visited.insert(neighbor.index)
                        pending.append(neighbor.index)
                    }
                }
            }
        }

        return result
    }

    func planeSelectionIndices(plane: SplatCutPlane, side: SplatCutPlaneSide) -> [Int] {
        points.indices.filter { index in
            guard isSelectable(index) else { return false }
            let signedDistance = simd_dot(points[index].position - plane.point, plane.normal)
            let extent = selectionPlaneFootprintExtent(for: points[index])
            return side.contains(signedDistance: signedDistance, extent: extent)
        }
    }

    func bounds(for indices: [Int]) -> SplatSelectionBounds? {
        var minimum = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maximum = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var hasBounds = false

        for index in indices where points.indices.contains(index) {
            minimum = simd_min(minimum, points[index].position)
            maximum = simd_max(maximum, points[index].position)
            hasBounds = true
        }

        guard hasBounds else { return nil }
        return SplatSelectionBounds(min: minimum, max: maximum)
    }

    func outlierIndices(config: OutlierSelectionConfig = OutlierSelectionConfig()) -> [Int] {
        let candidateIndices = outlierCandidateIndices(scope: config.scope)
        guard candidateIndices.count > 1,
              let candidateBounds = bounds(for: candidateIndices) else {
            return []
        }

        let clampedVoxelFraction = max(config.voxelFractionOfBounds, 0.001)
        let clampedScaleInfluence = max(config.scaleInfluence, 0)
        let averageScale = averageRepresentativeScale(for: candidateIndices)
        let diagonal = simd_length(candidateBounds.max - candidateBounds.min)
        let unclampedVoxelSize = max(diagonal * clampedVoxelFraction, averageScale * clampedScaleInfluence)
        let voxelSize = min(
            max(unclampedVoxelSize, max(config.minimumVoxelSize, 0.0001)),
            max(config.maximumVoxelSize, config.minimumVoxelSize)
        )

        var voxels: [VoxelKey: OutlierVoxel] = [:]
        voxels.reserveCapacity(candidateIndices.count)

        let minimumOpacityWeight = max(config.minimumOpacityWeight, 0)
        let scaleReference = max(averageScale, 0.0001)

        for index in candidateIndices {
            let key = voxelKey(for: points[index].position, origin: candidateBounds.min, voxelSize: voxelSize)
            let representativeScale = maxRepresentativeScale(for: points[index])
            let oversizeRatio = max(representativeScale / scaleReference - 1, 0)
            let scaleWeight = 1 / (1 + max(config.largeSplatPenalty, 0) * oversizeRatio)
            let opacityWeight = max(points[index].opacity.asLinearFloat, minimumOpacityWeight)
            let pointWeight = opacityWeight * scaleWeight

            voxels[key, default: OutlierVoxel()].score += pointWeight
            voxels[key, default: OutlierVoxel()].indices.append(index)
        }

        guard let peakEntry = voxels.max(by: { lhs, rhs in
            if lhs.value.score == rhs.value.score {
                return lhs.value.indices.count < rhs.value.indices.count
            }
            return lhs.value.score < rhs.value.score
        }) else {
            return []
        }

        let peakKey = peakEntry.key
        let peakScore = max(peakEntry.value.score, 0.0001)
        let coreThreshold = peakScore * max(min(config.coreDensityThreshold, 1), 0)
        let annexThreshold = peakScore * max(min(config.annexDensityThreshold, 1), 0)

        let coreVoxels = Set(voxels.compactMap { key, voxel in
            voxel.score >= coreThreshold ? key : nil
        })
        guard coreVoxels.contains(peakKey) else {
            return []
        }

        let denseCore = connectedVoxelComponent(
            startingAt: peakKey,
            eligible: coreVoxels,
            connectivity: config.connectivity
        )

        let subjectVoxels = connectedVoxelComponent(
            startingFrom: denseCore,
            eligible: Set(voxels.compactMap { key, voxel in
                voxel.score >= annexThreshold ? key : nil
            }),
            connectivity: config.connectivity
        )

        let subjectIndices = Set(subjectVoxels.flatMap { voxels[$0]?.indices ?? [] })
        guard !subjectIndices.isEmpty else { return [] }

        return candidateIndices.filter { !subjectIndices.contains($0) }
    }

    private func isSelectable(_ index: Int) -> Bool {
        let state = states[index]
        return !state.contains(.hidden) && !state.contains(.deleted) && !state.contains(.locked)
    }

    private mutating func recordStateChange(at index: Int,
                                            into changes: inout [EditableSplatStateChange],
                                            update: (inout EditableSplatState) -> Void) {
        let oldState = states[index]
        var newState = oldState
        update(&newState)
        guard newState != oldState else { return }
        states[index] = newState
        let oldSelected = oldState.contains(.selected)
        let newSelected = newState.contains(.selected)
        if !oldSelected, newSelected {
            selectedIndexSet.insert(index)
        } else if oldSelected, !newSelected {
            selectedIndexSet.remove(index)
        }
        changes.append(EditableSplatStateChange(index: index, oldState: oldState, newState: newState))
    }

    private mutating func rebuildSelectionIndexSet() {
        selectedIndexSet.removeAll(keepingCapacity: true)
        for index in states.indices where states[index].contains(.selected) {
            selectedIndexSet.insert(index)
        }
    }

    private func normalizedSelectableIndices(_ indices: [Int]) -> [Int] {
        guard !indices.isEmpty else { return [] }

        var normalized = indices.filter { index in
            states.indices.contains(index) && isSelectable(index)
        }
        guard !normalized.isEmpty else { return [] }

        normalized.sort()
        var unique: [Int] = []
        unique.reserveCapacity(normalized.count)

        var previous: Int?
        for index in normalized where index != previous {
            unique.append(index)
            previous = index
        }

        return unique
    }

    private func projectedCandidates(viewport: SplatRenderer.ViewportDescriptor) -> [ProjectedCandidate] {
        let cameraRight = Self.cameraRightAxis(viewMatrix: viewport.viewMatrix)

        return points.indices.compactMap { index in
            guard isSelectable(index),
                  let normalized = Self.project(points[index].position, viewport: viewport) else {
                return nil
            }

            let scale = max(
                points[index].scale.asLinearFloat.x,
                max(points[index].scale.asLinearFloat.y, points[index].scale.asLinearFloat.z)
            )
            let offsetPosition = points[index].position + cameraRight * max(scale, 0.001)
            let offsetNormalized = Self.project(offsetPosition, viewport: viewport) ?? normalized
            let radius = max(simd_distance(normalized, offsetNormalized), 0.008)

            return ProjectedCandidate(
                index: index,
                normalized: normalized,
                opacity: points[index].opacity.asLinearFloat,
                radius: radius
            )
        }
    }

    private static func project(_ position: SIMD3<Float>,
                                viewport: SplatRenderer.ViewportDescriptor) -> SIMD2<Float>? {
        let clip = viewport.projectionMatrix * viewport.viewMatrix * SIMD4<Float>(position, 1)
        // Reject points behind or on the camera plane (clip.w <= 0)
        guard clip.w > .ulpOfOne else { return nil }

        let ndc = clip / clip.w
        return SIMD2<Float>(
            (ndc.x + 1) * 0.5,
            1 - ((ndc.y + 1) * 0.5)
        )
    }

    private static func cameraRightAxis(viewMatrix: simd_float4x4) -> SIMD3<Float> {
        let inverseView = simd_inverse(viewMatrix)
        let axis = SIMD3<Float>(inverseView.columns.0.x, inverseView.columns.0.y, inverseView.columns.0.z)
        let length = simd_length(axis)
        return length > .ulpOfOne ? axis / length : SIMD3<Float>(1, 0, 0)
    }

    private static func gridCell(for normalized: SIMD2<Float>, cellSize: Float) -> SIMD2<Int32> {
        SIMD2<Int32>(
            Int32(floor(normalized.x / cellSize)),
            Int32(floor(normalized.y / cellSize))
        )
    }

    private func outlierCandidateIndices(scope: OutlierSelectionScope) -> [Int] {
        switch scope {
        case .selectionIfAvailable:
            let selected = selectedIndices.filter(isSelectable)
            return selected.isEmpty ? selectableIndices : selected
        case .selectionOnly:
            return selectedIndices.filter(isSelectable)
        case .visibleOnly:
            return selectableIndices
        }
    }

    private func averageRepresentativeScale(for indices: [Int]) -> Float {
        guard !indices.isEmpty else { return 0.05 }

        let total = indices.reduce(Float.zero) { partialResult, index in
            partialResult + maxRepresentativeScale(for: points[index])
        }
        return max(total / Float(indices.count), 0.0001)
    }

    private func maxRepresentativeScale(for point: SplatScenePoint) -> Float {
        let scale = point.scale.asLinearFloat
        return max(scale.x, max(scale.y, scale.z))
    }

    private func selectionPlaneFootprintExtent(for point: SplatScenePoint) -> Float {
        // Deleting an entire splat is more destructive than just tinting it in the preview,
        // so keep a conservative margin beyond the nominal 3-sigma support to avoid
        // exposing interior splats above the user's crop plane.
        maxRepresentativeScale(for: point) * 3.75
    }

    private func voxelKey(for position: SIMD3<Float>, origin: SIMD3<Float>, voxelSize: Float) -> VoxelKey {
        VoxelKey(
            x: Int32(floor((position.x - origin.x) / voxelSize)),
            y: Int32(floor((position.y - origin.y) / voxelSize)),
            z: Int32(floor((position.z - origin.z) / voxelSize))
        )
    }

    private func connectedVoxelComponent(startingAt start: VoxelKey,
                                         eligible: Set<VoxelKey>,
                                         connectivity: OutlierVoxelConnectivity) -> Set<VoxelKey> {
        connectedVoxelComponent(startingFrom: [start], eligible: eligible, connectivity: connectivity)
    }

    private func connectedVoxelComponent(startingFrom starts: Set<VoxelKey>,
                                         eligible: Set<VoxelKey>,
                                         connectivity: OutlierVoxelConnectivity) -> Set<VoxelKey> {
        var visited: Set<VoxelKey> = []
        var queue = Array(starts.filter { eligible.contains($0) })
        var queueIndex = 0

        while queueIndex < queue.count {
            let current = queue[queueIndex]
            queueIndex += 1

            guard visited.insert(current).inserted else { continue }

            for neighbor in voxelNeighbors(for: current, connectivity: connectivity) where eligible.contains(neighbor) {
                if !visited.contains(neighbor) {
                    queue.append(neighbor)
                }
            }
        }

        return visited
    }

    private func voxelNeighbors(for key: VoxelKey,
                                connectivity: OutlierVoxelConnectivity) -> [VoxelKey] {
        switch connectivity {
        case .axisAligned:
            return [
                VoxelKey(x: key.x - 1, y: key.y, z: key.z),
                VoxelKey(x: key.x + 1, y: key.y, z: key.z),
                VoxelKey(x: key.x, y: key.y - 1, z: key.z),
                VoxelKey(x: key.x, y: key.y + 1, z: key.z),
                VoxelKey(x: key.x, y: key.y, z: key.z - 1),
                VoxelKey(x: key.x, y: key.y, z: key.z + 1)
            ]
        case .allNeighbors:
            var neighbors: [VoxelKey] = []
            neighbors.reserveCapacity(26)
            for dz in -1...1 {
                for dy in -1...1 {
                    for dx in -1...1 where !(dx == 0 && dy == 0 && dz == 0) {
                        neighbors.append(
                            VoxelKey(
                                x: key.x + Int32(dx),
                                y: key.y + Int32(dy),
                                z: key.z + Int32(dz)
                            )
                        )
                    }
                }
            }
            return neighbors
        }
    }
}

struct PreviewTransformState: Sendable {
    var pivot: SIMD3<Float>
    var transform: SplatEditTransform
}

public actor SplatEditor {
    private let renderer: SplatRenderer
    private let selectionEngine: SplatSelectionEngine
    private var store: EditableSplatStore
    private var previewTransform: PreviewTransformState?
    private var previewTransformIndices: [UInt32]
    private var previewTransformTouchedIndices: [Int]
    private var transformPalette: [simd_float4x4]
    private var undoStack: [SplatEditHistoryEntry] = []
    private var redoStack: [SplatEditHistoryEntry] = []

    public init(points: [SplatScenePoint], renderer: SplatRenderer) async throws {
        self.renderer = renderer
        self.selectionEngine = try SplatSelectionEngine(device: renderer.device)

        if renderer.splatCount == 0 {
            try renderer.add(points)
        } else if renderer.splatCount != points.count {
            throw SplatEditorError.rendererPointCountMismatch(renderer: renderer.splatCount, editor: points.count)
        }

        // add() may reorder points (Morton ordering), and selection/edit indices are
        // GPU buffer indices, so the store must mirror the renderer's order.
        let orderedPoints = renderer.sourceScenePoints.count == points.count
            ? renderer.sourceScenePoints
            : points
        let initialSceneIndices = renderer.animationSceneIndices.count == orderedPoints.count
            ? renderer.animationSceneIndices
            : Array(repeating: 0, count: orderedPoints.count)
        self.store = EditableSplatStore(points: orderedPoints, sceneIndices: initialSceneIndices)
        self.previewTransformIndices = Array(repeating: 0, count: orderedPoints.count)
        self.previewTransformTouchedIndices = []
        self.transformPalette = [matrix_identity_float4x4, matrix_identity_float4x4]

        try renderer.ensureEditingResources(pointCount: orderedPoints.count)
        try replaceRendererState()
    }

    public func select(_ query: SplatSelectionQuery,
                       mode: SelectionCombineMode,
                       viewport: SplatRenderer.ViewportDescriptor) async throws {
        let selected = try await selectionEngine.select(
            query: query,
            viewport: viewport,
            renderer: renderer
        )

        let changes = store.applySelection(indices: selected, mode: mode)
        try applyStateHistory(changes)
    }

    public func select(plane: SplatCutPlane,
                       side: SplatCutPlaneSide,
                       mode: SelectionCombineMode) async throws {
        let selected = store.planeSelectionIndices(plane: plane, side: side)
        let changes = store.applySelection(indices: selected, mode: mode)
        try applyStateHistory(changes)
    }

    public func selectOutliers(config: OutlierSelectionConfig = OutlierSelectionConfig(),
                               mode: SelectionCombineMode) async throws {
        let selected = store.outlierIndices(config: config)
        let changes = store.applySelection(indices: selected, mode: mode)
        try applyStateHistory(changes)
    }

    public func beginPreviewTransform(
        pivot: SIMD3<Float>,
        scope: SplatTransformPreviewScope = .selection
    ) async {
        try? clearPreviewTransformState()
        previewTransform = PreviewTransformState(pivot: pivot, transform: .identity)
        switch scope {
        case .selection:
            previewTransformTouchedIndices = store.selectedIndices
        case .selectionOrVisible:
            let selected = store.selectedIndices
            previewTransformTouchedIndices = selected.isEmpty ? store.selectableIndices : selected
        }
        for index in previewTransformTouchedIndices {
            previewTransformIndices[index] = 1
        }
        transformPalette[1] = matrix_identity_float4x4

        let values = Array(repeating: UInt32(1), count: previewTransformTouchedIndices.count)
        try? renderer.setPreviewTransformActive(!previewTransformTouchedIndices.isEmpty)
        renderer.beginInteraction()
        try? renderer.updateTransformIndices(at: previewTransformTouchedIndices, values: values)
        try? renderer.updateTransformPalette(transformPalette)
    }

    public func updatePreviewTransform(_ transform: SplatEditTransform) async throws {
        guard let current = previewTransform else {
            throw SplatEditorError.previewTransformNotActive
        }

        previewTransform = PreviewTransformState(pivot: current.pivot, transform: transform)
        transformPalette[1] = float4x4(transform: transform, pivot: current.pivot)
        try renderer.updateTransformPalette(transformPalette)
    }

    public func commitPreviewTransform() async throws {
        guard let current = previewTransform else {
            throw SplatEditorError.previewTransformNotActive
        }

        let changes = try store.applyCommittedTransform(
            current.transform,
            pivot: current.pivot,
            indices: previewTransformTouchedIndices
        )
        try clearPreviewTransformState()
        try applyPointHistory(changes)
    }

    public func applyTransform(_ transform: SplatEditTransform,
                               pivot: SIMD3<Float>) async throws {
        try clearPreviewTransformState()
        let changes = try store.applyCommittedTransform(transform, pivot: pivot)
        try applyPointHistory(changes)
    }

    public func alignmentBounds() async -> SplatSelectionBounds? {
        let indices = store.selectedIndices.isEmpty ? store.selectableIndices : store.selectedIndices
        return store.bounds(for: indices)
    }

    public func applyAlignmentTransform(_ transform: SplatEditTransform,
                                        pivot: SIMD3<Float>) async throws {
        try clearPreviewTransformState()
        let indices = store.selectedIndices.isEmpty ? store.selectableIndices : store.selectedIndices
        let changes = try store.applyCommittedTransform(transform, pivot: pivot, indices: indices)
        try applyPointHistory(changes)
    }

    public func cancelPreviewTransform() async {
        try? clearPreviewTransformState()
    }

    public func hideSelection() async throws {
        try applyStateHistory(store.hideSelection())
    }

    public func lockSelection() async throws {
        try applyStateHistory(store.lockSelection())
    }

    public func selectAll() async throws {
        try applyStateHistory(store.selectAllVisible())
    }

    public func clearSelection() async throws {
        try applyStateHistory(store.clearSelection())
    }

    public func invertSelection() async throws {
        try applyStateHistory(store.invertSelection())
    }

    public func unhideAll() async throws {
        try applyStateHistory(store.unhideAll())
    }

    public func unlockAll() async throws {
        try applyStateHistory(store.unlockAll())
    }

    public func restoreDeleted() async throws {
        try applyStateHistory(store.restoreDeleted())
    }

    public func deleteSelection() async throws {
        try applyStateHistory(store.deleteSelection())
    }

    public func cut(plane: SplatCutPlane,
                    side: SplatCutPlaneSide) async throws {
        let changes = store.delete(indices: store.planeSelectionIndices(plane: plane, side: side))
        try applyStateHistory(changes)
    }

    public func duplicateSelection() async throws {
        try clearPreviewTransformState()
        let before = store.snapshot
        let changedIndices = store.duplicateSelection()
        guard !changedIndices.isEmpty else { return }

        pushHistory(.snapshot(before: before, after: store.snapshot))
        try renderer.replaceAllSplats(with: store.points, sceneIndices: store.sceneIndices)
        previewTransformIndices = Array(repeating: 0, count: store.points.count)
        previewTransformTouchedIndices = []
        transformPalette[1] = matrix_identity_float4x4
        try replaceRendererState()
    }

    public func separateSelection() async throws {
        try clearPreviewTransformState()
        let before = store.snapshot
        guard store.separateSelection() else { return }

        pushHistory(.snapshot(before: before, after: store.snapshot))
        try renderer.replaceAllSplats(with: store.points, sceneIndices: store.sceneIndices)
        previewTransformIndices = Array(repeating: 0, count: store.points.count)
        previewTransformTouchedIndices = []
        transformPalette[1] = matrix_identity_float4x4
        try replaceRendererState()
    }

    public func undo() async throws {
        guard let entry = undoStack.popLast() else { return }
        try clearPreviewTransformState()
        try applyHistoryEntry(entry, useNewValues: false)
        redoStack.append(entry)
    }

    public func redo() async throws {
        guard let entry = redoStack.popLast() else { return }
        try clearPreviewTransformState()
        try applyHistoryEntry(entry, useNewValues: true)
        undoStack.append(entry)
    }

    public func exportVisiblePoints() async throws -> [SplatScenePoint] {
        store.visiblePoints
    }

    public func snapshot() async -> SplatEditorSnapshot {
        store.snapshotSummary()
    }

    public func selectFloodFill(normalized: SIMD2<Float>,
                                threshold: Float,
                                mode: SelectionCombineMode,
                                viewport: SplatRenderer.ViewportDescriptor) async throws {
        guard let seedIndex = try await pickNearestIndex(
            normalized: normalized,
            radius: 0.04,
            viewport: viewport
        ) else { return }

        let selected = store.floodFillIndices(
            seedIndex: seedIndex,
            threshold: threshold,
            viewport: viewport
        )
        let changes = store.applySelection(indices: selected, mode: mode)
        try applyStateHistory(changes)
    }

    public func selectColorMatch(normalized: SIMD2<Float>,
                                 threshold: Float,
                                 mode: SelectionCombineMode,
                                 viewport: SplatRenderer.ViewportDescriptor) async throws {
        guard let referenceIndex = try await pickNearestIndex(
            normalized: normalized,
            radius: 0.04,
            viewport: viewport
        ) else { return }

        let selected = store.colorMatchIndices(referenceIndex: referenceIndex, threshold: threshold)
        let changes = store.applySelection(indices: selected, mode: mode)
        try applyStateHistory(changes)
    }

    public func pickPoint(normalized: SIMD2<Float>,
                          radius: Float,
                          viewport: SplatRenderer.ViewportDescriptor) async throws -> SplatScenePoint? {
        let nearestIndex = try await pickNearestIndex(
            normalized: normalized,
            radius: radius,
            viewport: viewport
        )
        guard let nearestIndex else { return nil }
        return store.points[nearestIndex]
    }

    private func replaceRendererState() throws {
        let rawStates = store.states.map(\.rawValue)
        try renderer.replaceEditingState(
            rawStates,
            transformIndices: previewTransformIndices,
            transformPalette: transformPalette
        )
    }

    private func pushHistory(_ entry: SplatEditHistoryEntry) {
        undoStack.append(entry)
        redoStack.removeAll(keepingCapacity: true)
    }

    private func applyStateHistory(_ changes: [EditableSplatStateChange]) throws {
        guard !changes.isEmpty else { return }
        pushHistory(.states(changes))
        try renderer.updateEditStates(at: changes.map(\.index), values: changes.map(\.newState.rawValue))
    }

    private func applyPointHistory(_ changes: [EditableSplatPointChange]) throws {
        guard !changes.isEmpty else { return }
        pushHistory(.points(changes))
        try renderer.updateSplats(store.points, at: changes.map(\.index))
    }

    private func applyHistoryEntry(_ entry: SplatEditHistoryEntry, useNewValues: Bool) throws {
        switch entry {
        case .states(let changes):
            store.applyStateChanges(changes, useNewValues: useNewValues)
            let values = useNewValues ? changes.map(\.newState.rawValue) : changes.map(\.oldState.rawValue)
            try renderer.updateEditStates(at: changes.map(\.index), values: values)
        case .points(let changes):
            store.applyPointChanges(changes, useNewValues: useNewValues)
            try renderer.updateSplats(store.points, at: changes.map(\.index))
        case .snapshot(let before, let after):
            store.restore(useNewValues ? after : before)
            previewTransform = nil
            previewTransformIndices = Array(repeating: 0, count: store.points.count)
            previewTransformTouchedIndices = []
            transformPalette[1] = matrix_identity_float4x4
            try renderer.replaceAllSplats(with: store.points, sceneIndices: store.sceneIndices)
            try replaceRendererState()
        }
    }

    private func clearPreviewTransformState() throws {
        guard previewTransform != nil || !previewTransformTouchedIndices.isEmpty else { return }

        previewTransform = nil
        transformPalette[1] = matrix_identity_float4x4

        if !previewTransformTouchedIndices.isEmpty {
            for index in previewTransformTouchedIndices {
                previewTransformIndices[index] = 0
            }
            let values = Array(repeating: UInt32(0), count: previewTransformTouchedIndices.count)
            try renderer.updateTransformIndices(at: previewTransformTouchedIndices, values: values)
        }

        previewTransformTouchedIndices.removeAll(keepingCapacity: true)
        try renderer.updateTransformPalette(transformPalette)
        try renderer.setPreviewTransformActive(false)
        renderer.endInteraction()
    }

    private func pickNearestIndex(normalized: SIMD2<Float>,
                                  radius: Float,
                                  viewport: SplatRenderer.ViewportDescriptor) async throws -> Int? {
        try await selectionEngine.pickNearest(
            normalized: normalized,
            radius: radius,
            viewport: viewport,
            renderer: renderer
        )
    }
}

private extension SplatScenePoint {
    func applying(transform: SplatEditTransform, around pivot: SIMD3<Float>,
                  shRotation: SphericalHarmonicRotation) -> SplatScenePoint {
        let scaledOffset = (position - pivot) * transform.scale
        let rotatedOffset = transform.rotation.act(scaledOffset)
        let transformedPosition = pivot + rotatedOffset + transform.translation

        let transformedScale = scale.asLinearFloat * transform.scale
        let transformedRotation = (transform.rotation * rotation).normalized

        return SplatScenePoint(
            position: transformedPosition,
            color: shRotation.applying(to: color),
            opacity: opacity,
            scale: .linearFloat(transformedScale),
            rotation: transformedRotation
        )
    }
}

private extension SplatCutPlaneSide {
    func contains(signedDistance: Float, extent: Float = 0) -> Bool {
        switch self {
        case .negative:
            return signedDistance <= -extent
        case .positive:
            return signedDistance >= extent
        }
    }
}

private extension float4x4 {
    init(transform: SplatEditTransform, pivot: SIMD3<Float>) {
        let translateToOrigin = float4x4(translation: -pivot)
        let scale = float4x4(scale: transform.scale)
        let rotate = matrix_float4x4(transform.rotation)
        let translateBack = float4x4(translation: pivot + transform.translation)
        self = translateBack * rotate * scale * translateToOrigin
    }

    init(translation: SIMD3<Float>) {
        self = matrix_identity_float4x4
        columns.3 = SIMD4<Float>(translation.x, translation.y, translation.z, 1)
    }

    init(scale: SIMD3<Float>) {
        self = matrix_identity_float4x4
        columns.0.x = scale.x
        columns.1.y = scale.y
        columns.2.z = scale.z
    }
}
