#include <metal_stdlib>
#include "ShaderCommon.h"
#include "SplatProcessing.h"
using namespace metal;

// =============================================================================
// Metal 4 Optimized Mesh Shaders for Gaussian Splat Rendering
// - User annotations for GPU profiling
// - SIMD-group reductions (faster than atomics)
// - Optimized threadgroup limits
// - Proper covariance computation for accurate Gaussians
// =============================================================================

// =============================================================================
// MARK: - Configuration
// =============================================================================

// Increased from 32 to 64 for better GPU occupancy and reduced dispatch overhead.
// Metal mesh shaders have a max of 256 vertices per mesh output, so with 4 vertices
// per splat, the maximum is 64 splats per meshlet (256/4 = 64).
// PlayCanvas uses 128 splats per instance but WebGL has different constraints.
constant constexpr uint SPLATS_PER_MESHLET = 64;
constant constexpr uint VERTICES_PER_SPLAT = 4;
constant constexpr uint TRIANGLES_PER_SPLAT = 2;
constant constexpr uint MAX_VERTICES = SPLATS_PER_MESHLET * VERTICES_PER_SPLAT;    // 256 (Metal limit)
constant constexpr uint MAX_PRIMITIVES = SPLATS_PER_MESHLET * TRIANGLES_PER_SPLAT; // 128
constant constexpr uint MAX_MESH_THREADGROUPS = 256;

// =============================================================================
// MARK: - Payload Structure (Object → Mesh)
// =============================================================================

struct MeshletPayload {
    uint visibleCount;
    uint meshletStartIndex;
    float3 viewPositions[SPLATS_PER_MESHLET];
    uint visibleLocalIndices[SPLATS_PER_MESHLET];
};

// =============================================================================
// MARK: - Mesh Vertex Output
// =============================================================================

struct MeshVertexOutput {
    float4 position [[position]];
    half2 relativePosition;
    half4 color [[flat]];
    half lodBand [[flat]];
    uint debugFlags [[flat]];
    uint splatID [[flat]];  // For temporal noise in Bayer dithering
};

// Mesh type alias
using SplatMeshType = metal::mesh<MeshVertexOutput, void, MAX_VERTICES, MAX_PRIMITIVES, metal::topology::triangle>;

inline void emitDegenerateMeshQuad(SplatMeshType outputMesh, uint threadIndex) {
    uint vertexBase = threadIndex * VERTICES_PER_SPLAT;
    uint triangleBase = threadIndex * TRIANGLES_PER_SPLAT;
    MeshVertexOutput deg;
    deg.position = float4(1.0f, 1.0f, 0.0f, 1.0f);
    deg.relativePosition = half2(0);
    deg.color = half4(0);
    deg.lodBand = half(0);
    deg.debugFlags = 0u;
    deg.splatID = 0u;
    outputMesh.set_vertex(vertexBase + 0, deg);
    outputMesh.set_vertex(vertexBase + 1, deg);
    outputMesh.set_vertex(vertexBase + 2, deg);
    outputMesh.set_vertex(vertexBase + 3, deg);
    outputMesh.set_index(triangleBase * 3 + 0, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 1, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 2, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 3, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 4, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 5, vertexBase + 0);
}

// =============================================================================
// MARK: - Helper Functions
// =============================================================================

// kDivisionEpsilon is defined in ShaderCommon.h

inline float3 meshCalcCovariance2D(float3 viewPos,
                                    packed_half3 cov3Da,
                                    packed_half3 cov3Db,
                                    float4x4 viewMatrix,
                                    float4x4 projectionMatrix,
                                    uint2 screenSize,
                                    float covarianceBlur,
                                    uint renderMode,
                                    thread float &opacityScale) {
    // Guard against division by zero
    float safeViewPosZ = (abs(viewPos.z) < kDivisionEpsilon) ? copysign(kDivisionEpsilon, viewPos.z) : viewPos.z;
    float invViewPosZ = 1.0f / safeViewPosZ;
    float invViewPosZSquared = invViewPosZ * invViewPosZ;

    // Guard projection matrix diagonal elements
    float proj00 = (abs(projectionMatrix[0][0]) < kDivisionEpsilon) ? kDivisionEpsilon : projectionMatrix[0][0];
    float proj11 = (abs(projectionMatrix[1][1]) < kDivisionEpsilon) ? kDivisionEpsilon : projectionMatrix[1][1];
    float tanHalfFovX = 1.0f / proj00;
    float tanHalfFovY = 1.0f / proj11;
    float limX = 1.3f * tanHalfFovX;
    float limY = 1.3f * tanHalfFovY;
    viewPos.x = clamp(viewPos.x * invViewPosZ, -limX, limX) * viewPos.z;
    viewPos.y = clamp(viewPos.y * invViewPosZ, -limY, limY) * viewPos.z;

    float focalX = float(screenSize.x) * projectionMatrix[0][0] * 0.5f;
    float focalY = float(screenSize.y) * projectionMatrix[1][1] * 0.5f;

    float3x3 J = float3x3(
        focalX * invViewPosZ, 0, 0,
        0, focalY * invViewPosZ, 0,
        -(focalX * viewPos.x) * invViewPosZSquared, -(focalY * viewPos.y) * invViewPosZSquared, 0
    );
    float3x3 W = float3x3(viewMatrix[0].xyz, viewMatrix[1].xyz, viewMatrix[2].xyz);
    float3x3 T = J * W;
    float3x3 Vrk = float3x3(
        cov3Da.x, cov3Da.y, cov3Da.z,
        cov3Da.y, cov3Db.x, cov3Db.y,
        cov3Da.z, cov3Db.y, cov3Db.z
    );
    float3x3 cov = T * Vrk * transpose(T);
    float3 covStart = float3(cov[0][0], cov[0][1], cov[1][1]);
    float3 covEnd = applyCovarianceBlur(covStart, covarianceBlur);
    opacityScale = opacityCompensation(covStart, covEnd, renderMode);
    return covEnd;
}

inline void meshDecomposeCovariance(float3 cov2D, thread float2 &v1, thread float2 &v2) {
    float a = cov2D.x;
    float b = cov2D.y;
    float d = cov2D.z;
    float mean = 0.5f * (a + d);
    float halfDiff = 0.5f * (a - d);
    float dist = fast::sqrt(halfDiff * halfDiff + b * b);

    float lambda1 = max(0.0f, mean + dist);
    float lambda2 = max(0.0f, mean - dist);

    float2 eigenvector1;
    if (b == 0.0f) {
        eigenvector1 = (a >= d) ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
    } else {
        float2 unnormalized = float2(b, d - lambda2);
        float lenSq = dot(unnormalized, unnormalized);
        eigenvector1 = (lenSq > 1e-24f) ? (unnormalized * fast::rsqrt(lenSq)) : float2(1.0f, 0.0f);
    }

    float2 eigenvector2 = float2(eigenvector1.y, -eigenvector1.x);
    v1 = eigenvector1 * fast::sqrt(lambda1);
    v2 = eigenvector2 * fast::sqrt(lambda2);
}

// =============================================================================
// MARK: - Object Shader (Metal 4 Optimized)
// - User annotation for GPU profiling
// - SIMD-group reduction instead of atomics (faster)
// - max_total_threadgroups_per_mesh_grid for dispatch optimization
// =============================================================================

#if __METAL_VERSION__ >= 400
[[user_annotation("splat_object_shader_metal4")]]
#endif
[[object,
  max_total_threads_per_threadgroup(SPLATS_PER_MESHLET),
  max_total_threadgroups_per_mesh_grid(MAX_MESH_THREADGROUPS)]]
void splatObjectShader(
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint meshletIndex [[threadgroup_position_in_grid]],
    const device Splat* splatArray [[buffer(BufferIndexSplat)]],
    constant UniformsArray& uniformsArray [[buffer(BufferIndexUniforms)]],
    const device int32_t* sortedIndices [[buffer(BufferIndexSortedIndices)]],
    object_data MeshletPayload& payload [[payload]],
    mesh_grid_properties meshGridProps
) {
    Uniforms uniforms = uniformsArray.uniforms[0];
    
    uint meshletStartIndex = meshletIndex * SPLATS_PER_MESHLET;
    uint localIndex = threadIndex;
    uint globalSortedIndex = meshletStartIndex + localIndex;
    
    payload.meshletStartIndex = meshletStartIndex;
    
    // Check validity and visibility
    bool isValid = globalSortedIndex < uniforms.splatCount;
    bool isVisible = false;
    float3 viewPos = float3(0);
    
    if (isValid) {
        uint actualSplatIndex = uint(sortedIndices[globalSortedIndex]);
        if (actualSplatIndex < uniforms.totalSplatCount) {
            Splat splat = splatArray[actualSplatIndex];

            float3 splatPos = float3(splat.position);
            viewPos = uniforms.viewMatrix[0].xyz * splatPos.x +
                      uniforms.viewMatrix[1].xyz * splatPos.y +
                      uniforms.viewMatrix[2].xyz * splatPos.z +
                      uniforms.viewMatrix[3].xyz;

            // Cull if behind camera
            if (viewPos.z < 0.0f) {
                float4 projectedCenter = uniforms.projectionMatrix * float4(viewPos, 1.0f);
                // Guard against division by zero
                float safeW = (abs(projectedCenter.w) < kDivisionEpsilon) ? copysign(kDivisionEpsilon, projectedCenter.w) : projectedCenter.w;
                float3 ndc = projectedCenter.xyz / safeW;

                // Frustum check with margin
                if (ndc.z <= 1.0f && all(abs(ndc.xy) <= 1.5f)) {
                    isVisible = true;
                }
            }
        } else {
            isValid = false;
        }
    }
    
    // =======================================================================
    // SIMD-group reduction for visible count (faster than atomics!)
    // Uses simd_sum to count visible splats within each SIMD-group
    // Then uses threadgroup memory to combine SIMD-group results
    // =======================================================================
    
    uint isVisibleUint = isVisible ? 1u : 0u;
    
    // SIMD-group prefix sum to get local index within SIMD-group
    uint simdVisibleCount = simd_sum(isVisibleUint);
    uint simdPrefixSum = simd_prefix_exclusive_sum(isVisibleUint);
    
    // Threadgroup memory to accumulate SIMD-group results
    // With 64 threads and SIMD width 32, we have 2 SIMD-groups
    // (Max 4 SIMD-groups if SIMD width is 16 on some devices)
    threadgroup uint simdGroupCounts[4];
    threadgroup uint simdGroupOffsets[4];

    // Initialize shared arrays to avoid reading stale threadgroup memory
    // when fewer than 4 SIMD-groups are active on a device.
    if (threadIndex < 4) {
        simdGroupCounts[threadIndex] = 0;
        simdGroupOffsets[threadIndex] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // First lane of each SIMD-group writes its count
    if (simdLaneId == 0) {
        simdGroupCounts[simdGroupId] = simdVisibleCount;
    }
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Thread 0 computes prefix sums for SIMD-group offsets
    uint totalVisible = 0;
    if (threadIndex == 0) {
        uint offset = 0;
        for (uint i = 0; i < 4; i++) {
            simdGroupOffsets[i] = offset;
            offset += simdGroupCounts[i];
        }
        totalVisible = offset;
        payload.visibleCount = totalVisible;
    }
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // Each visible thread writes to payload
    if (isVisible) {
        uint globalSlot = simdGroupOffsets[simdGroupId] + simdPrefixSum;
        if (globalSlot < SPLATS_PER_MESHLET) {
            payload.visibleLocalIndices[globalSlot] = localIndex;
            payload.viewPositions[globalSlot] = viewPos;
        }
    }
    
    // First thread dispatches mesh shader
    if (threadIndex == 0) {
        if (payload.visibleCount > 0) {
            meshGridProps.set_threadgroups_per_grid(uint3(1, 1, 1));
        } else {
            meshGridProps.set_threadgroups_per_grid(uint3(0, 0, 0));
        }
    }
}

// =============================================================================
// MARK: - Mesh Shader (Metal 4 Optimized)
// - User annotation for GPU profiling
// - Proper covariance computation (1x per splat, not 4x!)
// =============================================================================

#if __METAL_VERSION__ >= 400
[[user_annotation("splat_mesh_shader_metal4")]]
#endif
[[mesh, max_total_threads_per_threadgroup(SPLATS_PER_MESHLET)]]
void splatMeshShader(
    SplatMeshType outputMesh,
    const object_data MeshletPayload& payload [[payload]],
    const device Splat* splatArray [[buffer(BufferIndexSplat)]],
    constant UniformsArray& uniformsArray [[buffer(BufferIndexUniforms)]],
    const device int32_t* sortedIndices [[buffer(BufferIndexSortedIndices)]],
    uint threadIndex [[thread_index_in_threadgroup]]
) {
    Uniforms uniforms = uniformsArray.uniforms[0];

    // First thread sets primitive count
    if (threadIndex == 0) {
        outputMesh.set_primitive_count(payload.visibleCount * TRIANGLES_PER_SPLAT);
    }

    if (threadIndex >= payload.visibleCount) {
        return;
    }

    uint localIndex = payload.visibleLocalIndices[threadIndex];
    uint globalSortedIndex = payload.meshletStartIndex + localIndex;
    if (globalSortedIndex >= uniforms.splatCount) {
        emitDegenerateMeshQuad(outputMesh, threadIndex);
        return;
    }
    uint actualSplatIndex = uint(sortedIndices[globalSortedIndex]);
    if (actualSplatIndex >= uniforms.totalSplatCount) {
        emitDegenerateMeshQuad(outputMesh, threadIndex);
        return;
    }

    Splat splat = splatArray[actualSplatIndex];
    float3 viewPos = payload.viewPositions[threadIndex];

    // Compute 2D covariance ONCE per splat (key optimization vs vertex shader)
    float opacityScale = 1.0f;
    float3 cov2D = meshCalcCovariance2D(viewPos, splat.covA, splat.covB,
                                        uniforms.viewMatrix, uniforms.projectionMatrix, uniforms.screenSize,
                                        uniforms.covarianceBlur, uniforms.renderMode, opacityScale);

    float2 axis1, axis2;
    meshDecomposeCovariance(cov2D, axis1, axis2);

    float4 projectedCenter = uniforms.projectionMatrix * float4(viewPos, 1.0f);

    // Pre-compute scale factor ONCE in float2 to avoid half overflow & screen-size quantization
    float2 scaleFactor = (2.0f * float(kBoundsRadius)) / float2(uniforms.screenSize);
    float2 scaledAxis1 = axis1 * scaleFactor;
    float2 scaledAxis2 = axis2 * scaleFactor;

    half4 splatColor = unpackSplat(splat);
    splatColor.rgb = colorForBlending(splatColor.rgb);
    splatColor.a = min(splatColor.a * half(opacityScale), half(1.5625));
    uint debugFlags = uniforms.debugFlags;
    float projW = projectedCenter.w;

    half lodBand = half(0);
    if ((debugFlags & DebugFlagLodTint) != 0) {
        float dist = length(viewPos);
        if (dist > uniforms.lodThresholds.z) lodBand = half(3);
        else if (dist > uniforms.lodThresholds.y) lodBand = half(2);
        else if (dist > uniforms.lodThresholds.x) lodBand = half(1);
    }

    uint vertexBase = threadIndex * VERTICES_PER_SPLAT;

    // Generate 4 vertices for this splat's quad (unrolled)
    {
        float2 screenDelta = -scaledAxis1 - scaledAxis2;
        MeshVertexOutput v0;
        v0.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v0.relativePosition = half2(-kBoundsRadius, -kBoundsRadius);
        v0.color = splatColor;
        v0.lodBand = lodBand;
        v0.debugFlags = debugFlags;
        v0.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 0, v0);
    }

    {
        float2 screenDelta = -scaledAxis1 + scaledAxis2;
        MeshVertexOutput v1;
        v1.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v1.relativePosition = half2(-kBoundsRadius, kBoundsRadius);
        v1.color = splatColor;
        v1.lodBand = lodBand;
        v1.debugFlags = debugFlags;
        v1.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 1, v1);
    }

    {
        float2 screenDelta = scaledAxis1 - scaledAxis2;
        MeshVertexOutput v2;
        v2.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v2.relativePosition = half2(kBoundsRadius, -kBoundsRadius);
        v2.color = splatColor;
        v2.lodBand = lodBand;
        v2.debugFlags = debugFlags;
        v2.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 2, v2);
    }

    {
        float2 screenDelta = scaledAxis1 + scaledAxis2;
        MeshVertexOutput v3;
        v3.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v3.relativePosition = half2(kBoundsRadius, kBoundsRadius);
        v3.color = splatColor;
        v3.lodBand = lodBand;
        v3.debugFlags = debugFlags;
        v3.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 3, v3);
    }

    // Generate 2 triangles for this splat's quad
    uint triangleBase = threadIndex * TRIANGLES_PER_SPLAT;
    
    outputMesh.set_index(triangleBase * 3 + 0, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 1, vertexBase + 1);
    outputMesh.set_index(triangleBase * 3 + 2, vertexBase + 2);
    outputMesh.set_index(triangleBase * 3 + 3, vertexBase + 1);
    outputMesh.set_index(triangleBase * 3 + 4, vertexBase + 2);
    outputMesh.set_index(triangleBase * 3 + 5, vertexBase + 3);
}

#if __METAL_VERSION__ >= 400
[[user_annotation("splat_mesh_shader_precomputed")]]
[[mesh, max_total_threads_per_threadgroup(SPLATS_PER_MESHLET)]]
void splatMeshShaderPrecomputed(
    SplatMeshType outputMesh,
    const object_data MeshletPayload& payload [[payload]],
    const device Splat* splatArray [[buffer(BufferIndexSplat)]],
    constant UniformsArray& uniformsArray [[buffer(BufferIndexUniforms)]],
    const device int32_t* sortedIndices [[buffer(BufferIndexSortedIndices)]],
    const device PrecomputedSplat* precomputed [[buffer(BufferIndexPrecomputed)]],
    uint threadIndex [[thread_index_in_threadgroup]]
) {
    Uniforms uniforms = uniformsArray.uniforms[0];

    // First thread sets primitive count
    if (threadIndex == 0) {
        outputMesh.set_primitive_count(payload.visibleCount * TRIANGLES_PER_SPLAT);
    }

    if (threadIndex >= payload.visibleCount) {
        return;
    }

    uint localIndex = payload.visibleLocalIndices[threadIndex];
    uint globalSortedIndex = payload.meshletStartIndex + localIndex;
    if (globalSortedIndex >= uniforms.splatCount) {
        emitDegenerateMeshQuad(outputMesh, threadIndex);
        return;
    }
    uint actualSplatIndex = uint(sortedIndices[globalSortedIndex]);
    if (actualSplatIndex >= uniforms.totalSplatCount) {
        emitDegenerateMeshQuad(outputMesh, threadIndex);
        return;
    }

    PrecomputedSplat pre = precomputed[actualSplatIndex];
    if (pre.visible == 0) {
        emitDegenerateMeshQuad(outputMesh, threadIndex);
        return;
    }

    float2 axis1 = pre.axis1;
    float2 axis2 = pre.axis2;
    float4 projectedCenter = pre.clipPosition;

    half4 splatColor = unpackSplat(splatArray[actualSplatIndex]);
    splatColor.rgb = colorForBlending(splatColor.rgb);
    splatColor.a = min(splatColor.a * half(pre.opacityScale), half(1.5625));
    uint debugFlags = uniforms.debugFlags;
    float projW = projectedCenter.w;

    float2 scaleFactor = (2.0f * float(kBoundsRadius)) / float2(uniforms.screenSize);
    float2 scaledAxis1 = axis1 * scaleFactor;
    float2 scaledAxis2 = axis2 * scaleFactor;

    uint vertexBase = threadIndex * VERTICES_PER_SPLAT;

    {
        float2 screenDelta = -scaledAxis1 - scaledAxis2;
        MeshVertexOutput v0;
        v0.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v0.relativePosition = half2(-kBoundsRadius, -kBoundsRadius);
        v0.color = splatColor;
        v0.lodBand = half(0);
        v0.debugFlags = debugFlags;
        v0.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 0, v0);
    }

    {
        float2 screenDelta = -scaledAxis1 + scaledAxis2;
        MeshVertexOutput v1;
        v1.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v1.relativePosition = half2(-kBoundsRadius, kBoundsRadius);
        v1.color = splatColor;
        v1.lodBand = half(0);
        v1.debugFlags = debugFlags;
        v1.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 1, v1);
    }

    {
        float2 screenDelta = scaledAxis1 - scaledAxis2;
        MeshVertexOutput v2;
        v2.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v2.relativePosition = half2(kBoundsRadius, -kBoundsRadius);
        v2.color = splatColor;
        v2.lodBand = half(0);
        v2.debugFlags = debugFlags;
        v2.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 2, v2);
    }

    {
        float2 screenDelta = scaledAxis1 + scaledAxis2;
        MeshVertexOutput v3;
        v3.position = float4(projectedCenter.x + screenDelta.x * projW,
                             projectedCenter.y + screenDelta.y * projW,
                             projectedCenter.z, projW);
        v3.relativePosition = half2(kBoundsRadius, kBoundsRadius);
        v3.color = splatColor;
        v3.lodBand = half(0);
        v3.debugFlags = debugFlags;
        v3.splatID = actualSplatIndex;
        outputMesh.set_vertex(vertexBase + 3, v3);
    }

    uint triangleBase = threadIndex * TRIANGLES_PER_SPLAT;
    outputMesh.set_index(triangleBase * 3 + 0, vertexBase + 0);
    outputMesh.set_index(triangleBase * 3 + 1, vertexBase + 1);
    outputMesh.set_index(triangleBase * 3 + 2, vertexBase + 2);
    outputMesh.set_index(triangleBase * 3 + 3, vertexBase + 1);
    outputMesh.set_index(triangleBase * 3 + 4, vertexBase + 2);
    outputMesh.set_index(triangleBase * 3 + 5, vertexBase + 3);
}
#endif

// =============================================================================
// MARK: - Fragment Shader (Metal 4 Optimized)
// =============================================================================

#if __METAL_VERSION__ >= 400
[[user_annotation("splat_mesh_fragment_metal4")]]
#endif
fragment half4 meshSplatFragmentShader(MeshVertexOutput in [[stage_in]]) {
    half alpha = splatFragmentAlpha(in.relativePosition, in.color.a);
    if (alpha == half(0)) {
        discard_fragment();
    }
    half3 color = in.color.rgb;
    
    if ((in.debugFlags & DebugFlagLodTint) != 0) {
        color = lodTintForBand(in.lodBand);
    }
    if ((in.debugFlags & DebugFlagOverdraw) != 0) {
        half intensity = clamp(alpha + 0.05h, 0.05h, 1.0h);
        color = half3(intensity);
    }
    
    return half4(color * alpha, alpha);
}
