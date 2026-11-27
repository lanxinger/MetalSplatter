#if os(iOS)

import ARKit
import Foundation
@preconcurrency import Metal
@preconcurrency import MetalKit
@preconcurrency import MetalSplatter
import os
import simd
import SplatIO
import SwiftUI

@MainActor
class ARSceneRenderer: NSObject, MTKViewDelegate {
    private static let log = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "com.metalsplatter.sampleapp",
        category: "ARSceneRenderer"
    )
    
    let metalKitView: MTKView
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    private let commandBufferManager: CommandBufferManager

    var model: ModelIdentifier?
    private var arSplatRenderer: ARSplatRenderer?

    // Note: Semaphore removed - ARSplatRenderer's underlying SplatRenderer already manages concurrent frames

    var drawableSize: CGSize = .zero
    
    // AR Session state
    var isARSessionActive = false
    private var noRendererLogCount = 0
    private let maxNoRendererLogs = 3

    private nonisolated static func prepareGaussianSplatRenderer(
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        sampleCount: Int,
        maxSimultaneousRenders: Int,
        points: [SplatScenePoint]
    ) async throws -> SplatRenderer {
        try await Task.detached(priority: .userInitiated) {
            let hasSHData = points.contains { point in
                if case .sphericalHarmonic(let coeffs) = point.color, coeffs.count > 1 {
                    return true
                }
                return false
            }

            let renderer: SplatRenderer
            if hasSHData {
                let fastRenderer = try FastSHSplatRenderer(
                    device: device,
                    colorFormat: colorFormat,
                    depthFormat: depthFormat,
                    sampleCount: sampleCount,
                    maxViewCount: 1,
                    maxSimultaneousRenders: maxSimultaneousRenders
                )
                try await fastRenderer.loadSplatsWithSH(points)
                renderer = fastRenderer
            } else {
                let standardRenderer = try SplatRenderer(
                    device: device,
                    colorFormat: colorFormat,
                    depthFormat: depthFormat,
                    sampleCount: sampleCount,
                    maxViewCount: 1,
                    maxSimultaneousRenders: maxSimultaneousRenders
                )
                try standardRenderer.add(points)
                renderer = standardRenderer
            }

            renderer.prewarmRenderPipelines()
            return renderer
        }.value
    }
    
    init?(_ metalKitView: MTKView) {
        guard let device = metalKitView.device else { return nil }
        self.device = device
        guard let queue = self.device.makeCommandQueue() else { return nil }
        self.commandQueue = queue
        self.commandBufferManager = CommandBufferManager(commandQueue: queue)
        self.metalKitView = metalKitView
        
        // Configure MTKView for AR
        metalKitView.colorPixelFormat = MTLPixelFormat.bgra8Unorm_srgb
        metalKitView.depthStencilPixelFormat = MTLPixelFormat.invalid // AR doesn't use depth
        metalKitView.sampleCount = 1
        metalKitView.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        metalKitView.framebufferOnly = false // Allow texture reading for composition
    }
    
    func load(_ model: ModelIdentifier?) async throws {
        Self.log.info("AR: Loading model \(String(describing: model))")
        guard model != self.model else { 
            Self.log.info("AR: Model already loaded, skipping")
            return 
        }
        self.model = model
        
        // Stop existing AR session
        stopARSession()
        arSplatRenderer = nil
        
        do {
        switch model {
        case .gaussianSplat(let url):
            Self.log.info("AR: Loading gaussian splat from \(url.lastPathComponent)")
            
            // Get cached model data
            let cachedModel = try await ModelCache.shared.getModel(.gaussianSplat(url))
            
            // Capture needed values from main actor context
            let deviceRef = device
            let colorPixelFormat = metalKitView.colorPixelFormat
            let depthStencilPixelFormat = metalKitView.depthStencilPixelFormat
            let sampleCount = metalKitView.sampleCount
            let maxSimultaneousRenders = Constants.maxSimultaneousRenders

            let points = cachedModel.points // Explicit copy for isolation
            let preparedRenderer = try await Self.prepareGaussianSplatRenderer(
                device: deviceRef,
                colorFormat: colorPixelFormat,
                depthFormat: depthStencilPixelFormat,
                sampleCount: sampleCount,
                maxSimultaneousRenders: maxSimultaneousRenders,
                points: points
            )
            let renderer = try ARSplatRenderer(
                device: deviceRef,
                colorFormat: colorPixelFormat,
                depthFormat: depthStencilPixelFormat,
                sampleCount: sampleCount,
                maxViewCount: 1,
                maxSimultaneousRenders: maxSimultaneousRenders,
                preparedCoreRenderer: preparedRenderer
            )
            renderer.setSourceFormat(url: url)  // Set format for coordinate transformation
            
            arSplatRenderer = renderer
            noRendererLogCount = 0 // Reset log throttling
            Self.log.info("AR: Successfully created AR splat renderer using cached data")
            
        case .sampleBox:
            Self.log.info("AR: Creating sample box for AR")

            // Direct construction - both ARSceneRenderer and ARSplatRenderer are @MainActor
            let renderer = try ARSplatRenderer(
                device: device,
                colorFormat: metalKitView.colorPixelFormat,
                depthFormat: metalKitView.depthStencilPixelFormat,
                sampleCount: metalKitView.sampleCount,
                maxViewCount: 1,
                maxSimultaneousRenders: Constants.maxSimultaneousRenders
            )

            arSplatRenderer = renderer
            noRendererLogCount = 0 // Reset log throttling
            Self.log.info("AR: Successfully created AR renderer for sample box")
            
        case .none:
            Self.log.info("AR: No model specified")
            break
        }
        } catch {
            self.model = nil
            throw error
        }
    }
    
    func startARSession() {
        guard let arSplatRenderer = arSplatRenderer else {
            Self.log.error("Cannot start AR session without a loaded splat model")
            // Schedule a retry after a short delay
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                guard let self = self else { return }
                if self.arSplatRenderer != nil && !self.isARSessionActive {
                    Self.log.info("Retrying AR session start after model load")
                    self.startARSession()
                }
            }
            return
        }
        
        // Prevent duplicate starts
        guard !isARSessionActive else {
            Self.log.info("AR session already active, skipping start")
            return
        }
        
        arSplatRenderer.startARSession()
        isARSessionActive = true
        Self.log.info("AR session started successfully")
    }
    
    func stopARSession() {
        arSplatRenderer?.stopARSession()
        isARSessionActive = false
        Self.log.info("AR session stopped")
    }
    
    func draw(in view: MTKView) {
        guard let arSplatRenderer = arSplatRenderer else {
            if noRendererLogCount < maxNoRendererLogs {
                Self.log.error("No AR splat renderer available")
                noRendererLogCount += 1
                if noRendererLogCount == maxNoRendererLogs {
                    Self.log.info("Suppressing further 'No AR splat renderer' messages")
                }
            }
            return 
        }
        
        guard isARSessionActive else { 
            return 
        }
        
        guard let drawable = view.currentDrawable else {
            Self.log.error("No drawable available")
            return
        }

        let effectiveSize = (drawableSize.width > 0 && drawableSize.height > 0)
            ? drawableSize
            : CGSize(width: drawable.texture.width, height: drawable.texture.height)

        do {
            try arSplatRenderer.render(to: drawable, viewportSize: effectiveSize)
            // Removed excessive per-frame logging
        } catch {
            Self.log.error("Unable to render AR scene: \(error.localizedDescription)")
            // Fallback: Clear to a visible color so we know rendering is working
            guard let commandBuffer = commandBufferManager.makeCommandBuffer() else { return }
            let renderPassDescriptor = MTLRenderPassDescriptor()
            renderPassDescriptor.colorAttachments[0].texture = drawable.texture
            renderPassDescriptor.colorAttachments[0].loadAction = .clear
            renderPassDescriptor.colorAttachments[0].storeAction = .store
            renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0.5, blue: 0, alpha: 1) // Green screen
            
            if let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) {
                renderEncoder.endEncoding()
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
    
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
    }
    
    // MARK: - AR Session Management
    
    func pauseARSession() {
        arSplatRenderer?.stopARSession()
        isARSessionActive = false
    }
    
    func resumeARSession() {
        guard arSplatRenderer != nil else { return }
        startARSession()
    }
    
    func isARTrackingNormal() -> Bool {
        return arSplatRenderer?.isARTrackingNormal ?? false
    }
    
    func isWaitingForSurfaceDetection() -> Bool {
        return arSplatRenderer?.isWaitingForSurfaceDetection() ?? false
    }
    
    // MARK: - Touch Handling for AR Interaction
    
    // MARK: - Gesture Handlers
    
    func handleTap(at location: CGPoint) {
        guard let arSplatRenderer = arSplatRenderer else { 
            Self.log.error("No AR splat renderer for tap gesture")
            return 
        }
        
        // Get the view bounds in points (not pixels)
        let viewBounds = metalKitView.bounds.size
        
        Self.log.info("AR tap-to-place at location: \(location.x), \(location.y), view bounds: \(viewBounds.width)x\(viewBounds.height)")
        arSplatRenderer.placeSplatAtScreenPoint(location, viewportSize: viewBounds)
    }
    
    func handlePan(translation: CGPoint, velocity: CGPoint) {
        guard let arSplatRenderer = arSplatRenderer else { return }
        
        // Convert screen pan to world movement
        // Scale based on distance from camera for more intuitive movement
        let scale: Float = 0.0005 // Reduced sensitivity for more precise control
        let deltaX = Float(translation.x) * scale
        let deltaZ = Float(translation.y) * scale // Y translation affects Z movement (forward/back)
        
        arSplatRenderer.moveSplat(by: SIMD3<Float>(deltaX, 0, deltaZ))
    }
    
    func handlePinch(scale: CGFloat, velocity: CGFloat) {
        guard let arSplatRenderer = arSplatRenderer else { return }
        
        let scaleFactor = Float(scale)
        arSplatRenderer.scaleSplat(factor: scaleFactor)
    }
    
    func handleRotation(rotation: CGFloat, velocity: CGFloat) {
        guard let arSplatRenderer = arSplatRenderer else { return }
        
        let angle = Float(rotation)
        let yAxis = SIMD3<Float>(0, 1, 0) // Rotate around Y axis (vertical)
        arSplatRenderer.rotateSplat(by: angle, axis: yAxis)
        Self.log.info("AR: Rotating splat by \(angle) radians around Y axis")
    }
}

#endif // os(iOS)
