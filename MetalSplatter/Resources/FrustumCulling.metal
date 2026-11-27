#include "ShaderCommon.h"

// Simplified frustum cull data using view-projection matrix directly
struct FrustumCullData {
    float4x4 viewProjectionMatrix;  // Combined view-projection for NDC transform
    float3 cameraPosition;
    float padding1;
    float maxDistance;
    float3 padding2;
};

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void frustumCullSplats(uint index [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tgSize [[threads_per_threadgroup]],
                             const device Splat* inputSplats [[ buffer(0) ]],
                             device uint* visibleIndices [[ buffer(1) ]],
                             device atomic_uint* visibleCount [[ buffer(2) ]],
                             constant FrustumCullData& cullData [[ buffer(3) ]],
                             const device uchar *editStates [[ buffer(4) ]],
                             constant uint& splatCount [[ buffer(5) ]]) {
    // Note: visibleIndices buffer must be at least splatCount elements (all could be visible)

    // Threadgroup memory for visible indices batching
    threadgroup uint localVisibleIndices[256];
    threadgroup atomic_uint localVisibleCount;

    // Initialize threadgroup counter - thread 0 always does this even if index >= splatCount
    if (tid == 0) {
        atomic_store_explicit(&localVisibleCount, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Early exit for out-of-bounds threads, but after barrier to ensure initialization
    bool inBounds = index < splatCount;

    bool visible = false;

    if (inBounds) {
        visible = true;
        if (editStates != nullptr) {
            uint editState = editStates[index];
            if ((editState & ((1u << 1) | (1u << 3))) != 0u) {
                visible = false;
            }
        }

        // Load splat position
        float3 splatPos = float3(inputSplats[index].position);

        // Distance culling (optional, skip if maxDistance is very large)
        if (cullData.maxDistance < 10000.0) {
            float3 toCam = splatPos - cullData.cameraPosition;
            float distanceSquared = dot(toCam, toCam);
            float maxDistanceSquared = cullData.maxDistance * cullData.maxDistance;

            if (distanceSquared > maxDistanceSquared) {
                visible = false;
            }
        }

        if (visible) {
            // === NDC-based frustum culling ===
            // Transform splat position to clip space
            float4 clipPos = cullData.viewProjectionMatrix * float4(splatPos, 1.0);

            // Only cull if clearly behind camera (conservative)
            // Use a negative threshold to allow splats that are very close
            if (clipPos.w < -0.1) {
                visible = false;
            }

            // For splats in front of camera, check X/Y bounds only
            // Skip near/far plane culling - it's too aggressive for gaussian splats
            if (visible && clipPos.w > 0.001) {
                // Perspective divide for X/Y only
                float invW = 1.0 / clipPos.w;
                float ndcX = clipPos.x * invW;
                float ndcY = clipPos.y * invW;

                // Very conservative margin - splats can be quite large
                float margin = 1.5;

                // Only cull if clearly outside left/right/top/bottom
                visible = (ndcX >= -1.0 - margin) && (ndcX <= 1.0 + margin) &&
                          (ndcY >= -1.0 - margin) && (ndcY <= 1.0 + margin);
            }
        }
    }

    // Store visible indices in threadgroup memory
    if (visible) {
        uint localIdx = atomic_fetch_add_explicit(&localVisibleCount, 1, memory_order_relaxed);
        if (localIdx < 256) {
            localVisibleIndices[localIdx] = index;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Flush visible indices to global memory in parallel.
    // Thread 0 reserves a contiguous block via a single atomic add,
    // then all threads cooperatively write their portion.
    threadgroup uint globalStartIdx;
    if (tid == 0) {
        uint localCount = min(atomic_load_explicit(&localVisibleCount, memory_order_relaxed), 256u);
        globalStartIdx = (localCount > 0) ?
            atomic_fetch_add_explicit(visibleCount, localCount, memory_order_relaxed) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint localCount = min(atomic_load_explicit(&localVisibleCount, memory_order_relaxed), 256u);
    // Each thread writes a subset of the local visible indices in parallel
    for (uint i = tid; i < localCount; i += tgSize) {
        uint globalIdx = globalStartIdx + i;
        if (globalIdx < splatCount) {
            visibleIndices[globalIdx] = localVisibleIndices[i];
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void frustumCullSplatsNoEdit(uint index [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tgSize [[threads_per_threadgroup]],
                                    const device Splat* inputSplats [[ buffer(0) ]],
                                    device uint* visibleIndices [[ buffer(1) ]],
                                    device atomic_uint* visibleCount [[ buffer(2) ]],
                                    constant FrustumCullData& cullData [[ buffer(3) ]],
                                    constant uint& splatCount [[ buffer(4) ]]) {
    threadgroup uint localVisibleIndices[256];
    threadgroup atomic_uint localVisibleCount;

    if (tid == 0) {
        atomic_store_explicit(&localVisibleCount, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool inBounds = index < splatCount;
    bool visible = false;

    if (inBounds) {
        visible = true;

        float3 splatPos = float3(inputSplats[index].position);

        if (cullData.maxDistance < 10000.0) {
            float3 toCam = splatPos - cullData.cameraPosition;
            float distanceSquared = dot(toCam, toCam);
            float maxDistanceSquared = cullData.maxDistance * cullData.maxDistance;

            if (distanceSquared > maxDistanceSquared) {
                visible = false;
            }
        }

        if (visible) {
            float4 clipPos = cullData.viewProjectionMatrix * float4(splatPos, 1.0);

            if (clipPos.w < -0.1) {
                visible = false;
            }

            if (visible && clipPos.w > 0.001) {
                float invW = 1.0 / clipPos.w;
                float ndcX = clipPos.x * invW;
                float ndcY = clipPos.y * invW;
                float margin = 1.5;

                visible = (ndcX >= -1.0 - margin) && (ndcX <= 1.0 + margin) &&
                          (ndcY >= -1.0 - margin) && (ndcY <= 1.0 + margin);
            }
        }
    }

    if (visible) {
        uint localIdx = atomic_fetch_add_explicit(&localVisibleCount, 1, memory_order_relaxed);
        if (localIdx < 256) {
            localVisibleIndices[localIdx] = index;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint globalStartIdx;
    if (tid == 0) {
        uint localCount = min(atomic_load_explicit(&localVisibleCount, memory_order_relaxed), 256u);
        globalStartIdx = (localCount > 0) ?
            atomic_fetch_add_explicit(visibleCount, localCount, memory_order_relaxed) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint localCount = min(atomic_load_explicit(&localVisibleCount, memory_order_relaxed), 256u);
    for (uint i = tid; i < localCount; i += tgSize) {
        uint globalIdx = globalStartIdx + i;
        if (globalIdx < splatCount) {
            visibleIndices[globalIdx] = localVisibleIndices[i];
        }
    }
}

// =============================================================================
// Indirect Draw Arguments Generation
// =============================================================================
// Converts visible count to MTLDrawIndexedPrimitivesIndirectArguments
// This enables fully GPU-driven rendering with zero CPU readback

struct DrawIndexedIndirectArguments {
    uint indexCount;
    uint instanceCount;
    uint indexStart;
    int  baseVertex;
    uint baseInstance;
};

[[kernel]]
kernel void generateIndirectDrawArguments(device DrawIndexedIndirectArguments* drawArgs [[buffer(0)]],
                                          device atomic_uint* visibleCount [[buffer(1)]],
                                          constant uint& indicesPerSplat [[buffer(2)]],   // 6 for triangles
                                          constant uint& maxIndexedSplatCount [[buffer(3)]],
                                          uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;

    // Read the visible count (set by frustumCullSplats)
    uint visible = atomic_load_explicit(visibleCount, memory_order_relaxed);
    
    // Calculate instance count based on indexed splat batching
    uint safeMax = max(maxIndexedSplatCount, 1u);
    uint indexedCount = min(visible, safeMax);
    uint instanceCount = (visible == 0) ? 0u : ((visible + safeMax - 1u) / safeMax);
    
    // Populate indirect draw arguments
    drawArgs->indexCount = indexedCount * indicesPerSplat;  // 6 indices per splat (2 triangles)
    drawArgs->instanceCount = instanceCount;
    drawArgs->indexStart = 0;
    drawArgs->baseVertex = 0;
    drawArgs->baseInstance = 0;
}

// Reset visible count before culling pass
[[kernel]]
kernel void resetVisibleCount(device atomic_uint* visibleCount [[buffer(0)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    atomic_store_explicit(visibleCount, 0, memory_order_relaxed);
}
