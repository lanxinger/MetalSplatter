import XCTest
import simd
@testable import MetalSplatter

final class CountingSortBoundsTests: XCTestCase {
    func testRadialDepthBoundsClampNearDistanceToZeroInsideBounds() {
        let bounds = (
            min: SIMD3<Float>(-1, -1, -1),
            max: SIMD3<Float>(1, 1, 1)
        )

        let estimated = SplatRenderer.estimateCountingSortDepthBounds(
            from: bounds,
            cameraPosition: .zero,
            cameraForward: SIMD3<Float>(0, 0, -1),
            sortByDistance: true
        )

        XCTAssertEqual(estimated.min, 0, accuracy: 0.0001)
        XCTAssertEqual(estimated.max, sqrt(3) + sqrt(3) * 0.001, accuracy: 0.0001)
    }

    func testRadialDepthBoundsUseNearestPointAndFarthestCorner() {
        let bounds = (
            min: SIMD3<Float>(0, 0, 0),
            max: SIMD3<Float>(1, 1, 1)
        )
        let cameraPosition = SIMD3<Float>(2, 0.5, 0.5)

        let estimated = SplatRenderer.estimateCountingSortDepthBounds(
            from: bounds,
            cameraPosition: cameraPosition,
            cameraForward: SIMD3<Float>(0, 0, -1),
            sortByDistance: true
        )

        let nearestDistance: Float = 1
        let farthestDistance: Float = sqrt(4.0 + 0.25 + 0.25)
        let padding = max((farthestDistance - nearestDistance) * 0.001, 0.001)

        XCTAssertEqual(estimated.min, nearestDistance - padding, accuracy: 0.0001)
        XCTAssertEqual(estimated.max, farthestDistance + padding, accuracy: 0.0001)
    }

    func testLinearDepthBoundsProjectAABBAlongViewDirection() {
        let bounds = (
            min: SIMD3<Float>(-2, -1, -5),
            max: SIMD3<Float>(2, 1, -1)
        )

        let estimated = SplatRenderer.estimateCountingSortDepthBounds(
            from: bounds,
            cameraPosition: .zero,
            cameraForward: SIMD3<Float>(0, 0, -1),
            sortByDistance: false
        )

        let minimumDepth: Float = 1
        let maximumDepth: Float = 5
        let padding = (maximumDepth - minimumDepth) * 0.001

        XCTAssertEqual(estimated.min, minimumDepth - padding, accuracy: 0.0001)
        XCTAssertEqual(estimated.max, maximumDepth + padding, accuracy: 0.0001)
    }

    func testReverseZProjectionDetection() {
        // Standard right-hand perspective (near=0.1, far=100 -> ndc.z in [0, 1])
        let ys: Float = 1.0
        let xs: Float = 1.0
        let nearZ: Float = 0.1
        let farZ: Float = 100.0
        let standardZS = farZ / (nearZ - farZ)
        let standardPerspective = simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, standardZS, -1),
            SIMD4<Float>(0, 0, standardZS * nearZ, 0)
        ))
        XCTAssertFalse(SplatRenderer.isReverseZProjection(standardPerspective))

        // Reverse-Z right-hand perspective (near->1, far->0)
        let reverseZS = nearZ / (farZ - nearZ)
        let reversePerspective = simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, reverseZS, -1),
            SIMD4<Float>(0, 0, (farZ * nearZ) / (farZ - nearZ), 0)
        ))
        XCTAssertTrue(SplatRenderer.isReverseZProjection(reversePerspective))

        // Identity fallback is treated as standard-Z
        XCTAssertFalse(SplatRenderer.isReverseZProjection(matrix_identity_float4x4))
    }
}
