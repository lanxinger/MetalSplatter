#include "ShaderCommon.h"

// Camera-relative binned precision sorting inspired by PlayCanvas approach
// Allocates more sort precision to near-camera splats where visual quality matters most

constant uint NUM_BINS = 32;

struct BinParameters {
    uint binBase[NUM_BINS + 1];      // Starting index for each bin (extra entry for safety)
    uint binDivider[NUM_BINS + 1];   // Precision allocation per bin
};

// Weight tiers for camera-relative precision (distance from camera bin -> weight multiplier)
struct WeightTier {
    uint maxDistance;
    float weight;
};

constant WeightTier WEIGHT_TIERS[5] = {
    {0, 40.0},              // Camera bin
    {2, 20.0},              // Adjacent bins
    {5, 8.0},               // Nearby bins
    {10, 3.0},              // Medium distance
    {0xFFFFFFFF, 1.0}       // Far bins (maxDistance = UINT_MAX)
};

// Pre-calculate weight lookup table by distance from camera
kernel void setupCameraRelativeBins(constant float& minDist [[buffer(0)]],
                                   constant float& maxDist [[buffer(1)]],
                                   constant float3& cameraPosition [[buffer(2)]],
                                   constant bool& sortByDistance [[buffer(3)]],
                                   constant uint& compareBits [[buffer(4)]],
                                   device BinParameters& binParams [[buffer(5)]],
                                   uint index [[thread_position_in_grid]]) {
    if (index > 0) return; // Only one thread needed

    float range = maxDist - minDist;
    uint bucketCount = (1u << compareBits) + 1u;

    // Determine camera bin based on sort mode
    uint cameraBin;
    if (sortByDistance) {
        // For radial sort with inverted distances, camera (dist=0) maps to the last bin
        cameraBin = NUM_BINS - 1;
    } else if (range > 1e-6f) {
        // For linear sort, calculate where camera falls in the projected distance range
        float cameraOffsetFromRangeStart = -minDist;
        float cameraBinFloat = clamp((cameraOffsetFromRangeStart / range) * float(NUM_BINS), 0.0f, float(NUM_BINS - 1));
        cameraBin = min((uint)floor(cameraBinFloat), NUM_BINS - 1);
    } else {
        cameraBin = 0;
    }

    // Calculate weight by distance lookup
    float weightByDistance[NUM_BINS];
    for (uint dist = 0; dist < NUM_BINS; ++dist) {
        float weight = 1.0;
        for (uint j = 0; j < 5; ++j) {
            if (dist <= WEIGHT_TIERS[j].maxDistance) {
                weight = WEIGHT_TIERS[j].weight;
                break;
            }
        }
        weightByDistance[dist] = weight;
    }

    // Assign weights to bins based on distance from camera
    float bitsPerBin[NUM_BINS];
    for (uint i = 0; i < NUM_BINS; ++i) {
        uint distFromCamera = abs((int)i - (int)cameraBin);
        bitsPerBin[i] = weightByDistance[distFromCamera];
    }

    // Normalize to fit within budget
    float totalWeight = 0;
    for (uint i = 0; i < NUM_BINS; ++i) {
        totalWeight += bitsPerBin[i];
    }

    uint accumulated = 0;
    for (uint i = 0; i < NUM_BINS; ++i) {
        binParams.binDivider[i] = max(1u, (uint)floor((bitsPerBin[i] / totalWeight) * bucketCount));
        binParams.binBase[i] = accumulated;
        accumulated += binParams.binDivider[i];
    }

    // Adjust bins to fit within bucketCount without unsigned underflow
    if (accumulated > bucketCount) {
        uint excess = accumulated - bucketCount;
        for (int i = int(NUM_BINS) - 1; i >= 0 && excess > 0; --i) {
            uint reducible = binParams.binDivider[i] > 1u ? (binParams.binDivider[i] - 1u) : 0u;
            uint delta = min(reducible, excess);
            binParams.binDivider[i] -= delta;
            excess -= delta;
        }
        uint running = 0;
        for (uint i = 0; i < NUM_BINS; ++i) {
            binParams.binBase[i] = running;
            running += binParams.binDivider[i];
        }
    }

    // Add safety entry for edge case where bin >= numBins
    binParams.binBase[NUM_BINS] = binParams.binBase[NUM_BINS - 1] + binParams.binDivider[NUM_BINS - 1];
    binParams.binDivider[NUM_BINS] = 0;
}

// Compute binned distances with camera-relative precision
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void computeSplatDistancesBinned(uint index [[thread_position_in_grid]],
                                       const device Splat* splatArray [[buffer(0)]],
                                       device uint* binnedDistances [[buffer(1)]],
                                       constant float3& cameraPosition [[buffer(2)]],
                                       constant float3& cameraForward [[buffer(3)]],
                                       constant bool& sortByDistance [[buffer(4)]],
                                       constant uint& splatCount [[buffer(5)]],
                                       constant float& minDist [[buffer(6)]],
                                       constant float& range [[buffer(7)]],
                                       constant BinParameters& binParams [[buffer(8)]]) {

    if (index >= splatCount) return;

    Splat splat = splatArray[index];
    float3 splatPos = float3(splat.position);

    // Calculate raw distance normalized to [0, range]
    float dist;
    if (sortByDistance) {
        float3 delta = splatPos - cameraPosition;
        float radialDist = length(delta);
        // Invert for radial sort (far objects -> 0, camera/minDist -> range)
        dist = (minDist + range) - radialDist;
    } else {
        // Project onto forward vector for depth sorting
        float3 delta = splatPos - cameraPosition;
        dist = dot(delta, cameraForward) - minDist;
    }

    // Map to bin with precision allocation (clamped in float space before uint cast)
    float safeRange = max(range, 1e-6f);
    float d = clamp(dist * (float(NUM_BINS) / safeRange), 0.0f, float(NUM_BINS) - 1e-4f);
    uint bin = min((uint)d, NUM_BINS - 1);
    float binFraction = saturate(d - (float)bin);

    // Calculate sort key with camera-relative precision
    uint sortKey = binParams.binBase[bin] + (uint)(float(binParams.binDivider[bin]) * binFraction);

    binnedDistances[index] = sortKey;
}

// Simple version without binning for comparison
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void computeSplatDistancesSimple(uint index [[thread_position_in_grid]],
                                       const device Splat* splatArray [[buffer(0)]],
                                       device float* distances [[buffer(1)]],
                                       constant float3& cameraPosition [[buffer(2)]],
                                       constant float3& cameraForward [[buffer(3)]],
                                       constant bool& sortByDistance [[buffer(4)]],
                                       constant uint& splatCount [[buffer(5)]]) {

    if (index >= splatCount) return;

    Splat splat = splatArray[index];
    float3 splatPos = float3(splat.position);

    if (sortByDistance) {
        float3 delta = splatPos - cameraPosition;
        float distanceSquared = dot(delta, delta);
        distances[index] = distanceSquared;
    } else {
        // Project onto forward vector
        distances[index] = dot(splatPos - cameraPosition, cameraForward);
    }
}
