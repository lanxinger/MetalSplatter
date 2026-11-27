#import "SplatProcessing.h"

// Debug flags moved to SplatProcessing.h
// kDivisionEpsilon is defined in ShaderCommon.h (via SplatProcessing.h)

float3 calcCovariance2D(float3 viewPos,
                        float3 cov3Da,
                        float3 cov3Db,
                        float4x4 viewMatrix,
                        float focalX,
                        float focalY,
                        float tanHalfFovX,
                        float tanHalfFovY,
                        float covarianceBlur,
                        uint renderMode,
                        uint isOrthographic,
                        thread float &opacityScale) {
    float3x3 J;
    if (isOrthographic != 0u) {
        J = float3x3(
            focalX, 0, 0,
            0, focalY, 0,
            0, 0, 0
        );
    } else {
        // Guard against division by zero with epsilon
        float safeViewPosZ = (abs(viewPos.z) < kDivisionEpsilon) ? copysign(kDivisionEpsilon, viewPos.z) : viewPos.z;
        float invViewPosZ = fast::divide(1.0f, safeViewPosZ);
        float invViewPosZSquared = invViewPosZ * invViewPosZ;

        float limX = 1.3f * tanHalfFovX;
        float limY = 1.3f * tanHalfFovY;
        viewPos.x = clamp(viewPos.x * invViewPosZ, -limX, limX) * viewPos.z;
        viewPos.y = clamp(viewPos.y * invViewPosZ, -limY, limY) * viewPos.z;

        J = float3x3(
            focalX * invViewPosZ, 0, 0,
            0, focalY * invViewPosZ, 0,
            -(focalX * viewPos.x) * invViewPosZSquared, -(focalY * viewPos.y) * invViewPosZSquared, 0
        );
    }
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

// cov2D is a flattened 2d covariance matrix. Given
// covariance = | a b |
//              | c d |
// (where b == c because the Gaussian covariance matrix is symmetric),
// cov2D = ( a, b, d )
void decomposeCovariance(float3 cov2D, thread float2 &v1, thread float2 &v2) {
    float a = cov2D.x;
    float b = cov2D.y;
    float d = cov2D.z;
    float mean = 0.5f * (a + d);
    // Compute discriminant directly as 0.25*(a-d)^2 + b^2: strictly >= 0 and avoids cancellation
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

    // Gaussian axes are orthogonal
    float2 eigenvector2 = float2(eigenvector1.y, -eigenvector1.x);

    v1 = eigenvector1 * fast::sqrt(lambda1);
    v2 = eigenvector2 * fast::sqrt(lambda2);
}

// SplatRenderer.colorGrade, which is defined on display values. Colour stays above 1 as it does
// ungraded, or the smallest grade would visibly clamp a trained model's brightest splats.
inline half4 gradedSplatColor(half4 color, Uniforms uniforms) {
    float3 graded = max(uniforms.colorGradeMatrix * float3(color.rgb) + uniforms.colorGradeOffset, 0.0f);
    return half4(half3(graded),
                 min(color.a * half(uniforms.colorGradeOpacityScale), half(1.5625)));
}

static FragmentIn splatVertexInternal(Splat splat,
                                      half4 color,
                                      Uniforms uniforms,
                                      uint relativeVertexIndex,
                                      uint splatID,
                                      uint editState,
                                      const device ushort *transformIndices,
                                      const device float4x4 *transformPalette,
                                      float axisScale,
                                      bool selectedOnly,
                                      bool applySelectionTint,
                                      bool useSelectionColorOverride) {
    FragmentIn out;
    out.debugFlags = uniforms.debugFlags;
    out.lodBand = 0;
    out.splatID = splatID;

    bool isSelected = (editState & (1u << 0)) != 0u;
    if ((editState & ((1u << 1) | (1u << 3))) != 0u) {
        return culledFragment(splatID);
    }

    if (selectedOnly && !isSelected) {
        return culledFragment(splatID);
    }

    // Load position and 3D covariance in float precision (avoids half round-trip under edit transforms)
    float3 splatPos = float3(splat.position);
    float3 covA = float3(splat.covA);
    float3 covB = float3(splat.covB);

    uint transformIndex = 0u;
    if (transformIndices != nullptr) {
        transformIndex = transformIndices[splatID];
    }

    if (transformIndex != 0u && transformPalette != nullptr) {
        float4x4 editTransform = transformPalette[transformIndex];
        splatPos = (editTransform * float4(splatPos, 1.0)).xyz;

        float3x3 transform3x3 = float3x3(editTransform[0].xyz, editTransform[1].xyz, editTransform[2].xyz);
        float3x3 covariance3D = float3x3(
            covA.x, covA.y, covA.z,
            covA.y, covB.x, covB.y,
            covA.z, covB.y, covB.z
        );
        float3x3 transformedCovariance = transform3x3 * covariance3D * transpose(transform3x3);
        covA = float3(transformedCovariance[0][0],
                      transformedCovariance[0][1],
                      transformedCovariance[0][2]);
        covB = float3(transformedCovariance[1][1],
                      transformedCovariance[1][2],
                      transformedCovariance[2][2]);
    }

    // Pre-load matrix columns for coalesced access
    float3 viewMatrixCol0 = uniforms.viewMatrix[0].xyz;
    float3 viewMatrixCol1 = uniforms.viewMatrix[1].xyz;
    float3 viewMatrixCol2 = uniforms.viewMatrix[2].xyz;
    float3 viewMatrixCol3 = uniforms.viewMatrix[3].xyz;

    // SIMD-optimized matrix multiplication
    float3 viewPosition3 = viewMatrixCol0 * splatPos.x +
                           viewMatrixCol1 * splatPos.y +
                           viewMatrixCol2 * splatPos.z +
                           viewMatrixCol3;

    // Early exit for splats behind camera
    if (viewPosition3.z >= 0.0) {
        return culledFragment(splatID);
    }

    // Optimized projection matrix multiplication
    float4 projectedCenter = uniforms.projectionMatrix * float4(viewPosition3, 1.0);

    // Guard against division by zero
    float safeW = (abs(projectedCenter.w) < kDivisionEpsilon) ? copysign(kDivisionEpsilon, projectedCenter.w) : projectedCenter.w;
    float invW = fast::divide(1.0f, safeW);
    float3 ndc = projectedCenter.xyz * invW;
    // Combined frustum check: near/far depth + XY bounds in one condition
    if (ndc.z < 0.0f || ndc.z > 1.0f || any(abs(ndc.xy) > 1.2f)) {
        return culledFragment(splatID);
    }

    float opacityScale = 1.0f;
    float3 cov2D = calcCovariance2D(viewPosition3, covA, covB,
                                    uniforms.viewMatrix,
                                    uniforms.focalX, uniforms.focalY,
                                    uniforms.tanHalfFovX, uniforms.tanHalfFovY,
                                    uniforms.covarianceBlur,
                                    uniforms.renderMode,
                                    uniforms.isOrthographic,
                                    opacityScale);

    float2 axis1;
    float2 axis2;
    decomposeCovariance(cov2D, axis1, axis2);

    // Screen-space LOD culling - cull sub-pixel splats
    // Since axis1 and axis2 are orthogonal, |axis1 ± axis2| == sqrt(|axis1|^2 + |axis2|^2)
    float pixelRadius = fast::sqrt(dot(axis1, axis1) + dot(axis2, axis2)) * float(kBoundsRadius);
    if (pixelRadius < 0.5f) {
        return culledFragment(splatID);
    }

    // Quad corner coordinates
    const half2 relativeCoordinatesArray[] = { { -1, -1 }, { -1, 1 }, { 1, -1 }, { 1, 1 } };
    half2 relativeCoordinates = relativeCoordinatesArray[relativeVertexIndex];

    // Compute quad screen delta in float2 to prevent half overflow for close splats and quantization on >2048px displays
    float2 totalAxisContribution = float(relativeCoordinates.x) * axis1 + float(relativeCoordinates.y) * axis2;
    float2 projectedScreenDelta = totalAxisContribution * (axisScale * 2.0f * float(kBoundsRadius)) / float2(uniforms.screenSize);

    out.position = float4(projectedCenter.x + projectedScreenDelta.x * projectedCenter.w,
                          projectedCenter.y + projectedScreenDelta.y * projectedCenter.w,
                          projectedCenter.z,
                          projectedCenter.w);
    out.relativePosition = half(axisScale) * kBoundsRadius * relativeCoordinates;
    out.color = color;
    if (uniforms.colorGradeEnabled != 0u) {
        out.color = gradedSplatColor(out.color, uniforms);
    }
    // Locked and selection tints below are in the blend space too.
    out.color.rgb = colorForBlending(out.color.rgb);
    out.color.a = min(out.color.a * half(opacityScale), half(1.5625));
    if ((editState & (1u << 2)) != 0u) {
        constexpr half4 lockedTint = half4(1.0h, 0.72h, 0.22h, 0.65h);
        out.color.rgb = mix(out.color.rgb, lockedTint.rgb, lockedTint.a);
    }
    if (useSelectionColorOverride && isSelected) {
        out.color = half4(half3(uniforms.selectionTintColor.xyz), half(uniforms.selectionTintColor.w));
    } else if (applySelectionTint && uniforms.editingEnabled != 0u && isSelected) {
        out.color.rgb = mix(out.color.rgb, half3(uniforms.selectionTintColor.xyz), half(uniforms.selectionTintColor.w));
        out.color.a = max(out.color.a, half(uniforms.selectionMinimumOpacity));
    }

    if ((uniforms.debugFlags & DebugFlagLodTint) != 0) {
        float distance = length(viewPosition3);
        float3 thresholds = uniforms.lodThresholds;
        if (distance > thresholds.z) {
            out.lodBand = 3;
        } else if (distance > thresholds.y) {
            out.lodBand = 2;
        } else if (distance > thresholds.x) {
            out.lodBand = 1;
        } else {
            out.lodBand = 0;
        }
    }

    return out;
}

FragmentIn splatVertex(Splat splat,
                       Uniforms uniforms,
                       uint relativeVertexIndex,
                       uint splatID,
                       uint editState,
                       const device ushort *transformIndices,
                       const device float4x4 *transformPalette) {
    return splatVertexInternal(splat,
                               unpackSplat(splat),
                               uniforms,
                               relativeVertexIndex,
                               splatID,
                               editState,
                               transformIndices,
                               transformPalette,
                               1.0f,
                               false,
                               true,
                               false);
}

FragmentIn splatVertex(Splat splat,
                       half4 color,
                       Uniforms uniforms,
                       uint relativeVertexIndex,
                       uint splatID,
                       uint editState,
                       const device ushort *transformIndices,
                       const device float4x4 *transformPalette) {
    return splatVertexInternal(splat,
                               color,
                               uniforms,
                               relativeVertexIndex,
                               splatID,
                               editState,
                               transformIndices,
                               transformPalette,
                               1.0f,
                               false,
                               true,
                               false);
}

FragmentIn selectedOutlineVertex(Splat splat,
                                 Uniforms uniforms,
                                 uint relativeVertexIndex,
                                 uint splatID,
                                 uint editState,
                                 const device ushort *transformIndices,
                                 const device float4x4 *transformPalette) {
    return splatVertexInternal(splat,
                               unpackSplat(splat),
                               uniforms,
                               relativeVertexIndex,
                               splatID,
                               editState,
                               transformIndices,
                               transformPalette,
                               1.18f,
                               true,
                               false,
                               true);
}

FragmentIn splatVertex(Splat splat,
                       Uniforms uniforms,
                       uint relativeVertexIndex,
                       uint splatID) {
    return splatVertex(splat,
                       uniforms,
                       relativeVertexIndex,
                       splatID,
                       0u,
                       nullptr,
                       nullptr);
}

// Inline helper functions (splatFragmentAlpha, lodTintForBand, shadeSplat) moved to SplatProcessing.h

// MARK: - AR Background Rendering

struct ARBackgroundVertex {
    float2 position [[attribute(0)]];
    float2 texCoord [[attribute(1)]];
};

struct ARBackgroundVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

#if __METAL_VERSION__ >= 400
[[user_annotation("ar_camera_background")]]
#endif
vertex ARBackgroundVertexOut ar_background_vertex(const ARBackgroundVertex in [[stage_in]]) {
    ARBackgroundVertexOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.texCoord = in.texCoord;
    return out;
}

#if __METAL_VERSION__ >= 400
[[user_annotation("ar_camera_fragment")]]
#endif
fragment float4 ar_background_fragment(ARBackgroundVertexOut in [[stage_in]],
                                      texture2d<float> capturedImageTextureY [[texture(0)]],
                                      texture2d<float> capturedImageTextureCbCr [[texture(1)]]) {
    constexpr sampler colorSampler(mip_filter::linear, mag_filter::linear, min_filter::linear);
    
    // Use the same YUV to RGB conversion as the reference implementation
    const float4x4 ycbcrToRGBTransform = float4x4(float4(+1.0000f, +1.0000f, +1.0000f, +0.0000f),
                                                  float4(+0.0000f, -0.3441f, +1.7720f, +0.0000f),
                                                  float4(+1.4020f, -0.7141f, +0.0000f, +0.0000f),
                                                  float4(-0.7010f, +0.5291f, -0.8860f, +1.0000f));

    float4 color = ycbcrToRGBTransform * float4(capturedImageTextureY.sample(colorSampler, in.texCoord).r, 
                                               capturedImageTextureCbCr.sample(colorSampler, in.texCoord).rg, 
                                               1.0);
    
    // Clamp to [0, 1] before gamma curve to prevent pow(negative, 2.2) -> NaN
    color.rgb = pow(saturate(color.rgb), 2.2f);
    
    return color;
}

// MARK: - AR Composition

struct ARCompositionVertex {
    float2 position [[attribute(0)]];
    float2 texCoord [[attribute(1)]];
};

struct ARCompositionVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

#if __METAL_VERSION__ >= 400
[[user_annotation("ar_composition_vertex")]]
#endif
vertex ARCompositionVertexOut ar_composition_vertex(const ARCompositionVertex in [[stage_in]]) {
    ARCompositionVertexOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.texCoord = in.texCoord;
    return out;
}

#if __METAL_VERSION__ >= 400
[[user_annotation("ar_splat_composition")]]
#endif
fragment float4 ar_composition_fragment(ARCompositionVertexOut in [[stage_in]],
                                       texture2d<float> backgroundTexture [[texture(0)]],
                                       texture2d<float> contentTexture [[texture(1)]]) {
    constexpr sampler textureSampler(mip_filter::linear, mag_filter::linear, min_filter::linear);
    
    // Sample both textures
    float4 background = backgroundTexture.sample(textureSampler, in.texCoord);
    float4 content = contentTexture.sample(textureSampler, in.texCoord);
    
    // Premultiplied alpha blending: content over background
    float3 finalColor = content.rgb + background.rgb * (1.0f - content.a);
    
    return float4(finalColor, 1.0);
}
