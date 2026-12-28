#include "includes/compaction.slang"
#include "includes/core.slang"
#include "includes/sobol_burley.slang"
#include "includes/denoise_state.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    uint compactedCount;
    uint sampleIndex;
    uint maxSamples;
    uint bounceIndex;

    float *previousBounce;
    float *currentBounce;

    uint2 *compaction;
    LightmapInfo *lightmapsInfo;
    uint2 *texelTriangles;

    // Gets the result after the last sample. Null if it's denoised first, previousBounce is the state of the denoiser
    // then, and the samples of all bounces are added to currentBounce.
    float *lightmap;
    // The directional part is always added here, after the diffuse of all texels
    float *directional;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = threadID.x;

    if (index >= Push.compactedCount)
    {
        return;
    }

    uint sampleIndex = Push.sampleIndex;
    uint sampleCount = Push.maxSamples;
    uint bounceIndex = Push.bounceIndex;
    float sampleScale = 1.0 / float(sampleCount);

    float3 positionWS;
    float3 normalWS;
    float3 geometricNormalWS;
    uint3 indexing;
    ShadowTerminator terminator; // bounce rays are not shadow rays, unused
    uint triangleSample = sampleIndex;
    uint visibilityIndex = SelectTriangle(Push.texelTriangles, index, sampleCount, triangleSample);
    CreateSample(visibilityIndex, triangleSample, sampleCount, positionWS, normalWS, geometricNormalWS, indexing, terminator);

    uint dimension = DIMENSION_INDIRECT_BOUNCE + bounceIndex;
    float2 xiBounce = SobolBurleySample2D(indexing.x, dimension, indexing.y, indexing.z);

    Ray ray;
    ray.P = positionWS;
    ray.D = RandomDirectionInHemisphereCosine(normalWS, xiBounce);
    ray.tMin = 0;
    ray.tMax = RAY_MAX;

    float4 color = float4(0.0, 0.0, 0.0, 1.0);
    float3 throughput = float3(1.0);
    float4 dominantDirection = 0.0;
    SHProbeL2 sh = SHProbeL2::zero();

    float ao = 1.0;
    float aoRadius = AO_RANGE;

    float *previousBounce = Push.previousBounce;
    float *currentBounce = Push.currentBounce;

    Hit bounceHit;
    if (IsAboveSurface(ray.D, geometricNormalWS) && TraceRay(ray, bounceHit))
    {
        Surface surface = Surface::Get(bounceHit.primitiveID, bounceHit.bary, bounceHit.frontFace);

        if (bounceHit.t < aoRadius)
        {
            ao = 0.0;
        }

        if (!bounceHit.frontFace && !surface.backfaceGI)
        {
            color.a = 0;
        }

        float3 bounceAlbedo = SampleAlbedo(surface.coords, surface.lightmapGroup).rgb;
        uint compactIndex = GetCompactedIndex(surface.coords, surface.lightmapGroup, bounceHit.frontFace);
        if (compactIndex != uint::maxValue)
        {
            float3 previousDiffuse;
            [branch]
            if (Push.lightmap == nullptr)
            {
                previousDiffuse = LoadState((uint *)previousBounce, compactIndex, uint(DenoiseValue::BounceInput));
            }
            else
            {
                previousDiffuse = LoadTexel(previousBounce, compactIndex);
            }

            if (all(isfinite(previousDiffuse)))
            {
                float3 current = previousDiffuse * bounceAlbedo * color.a;
                current *= lerp(1.0, ao, AO_INTENSITY);
                color.rgb += current;

                // the bounce buffer stays unscaled, INDIRECT_INTENSITY only applies to the lightmap output
                float3 scaled = current * INDIRECT_INTENSITY;
                dominantDirection.xyz += ray.D * Luminance(scaled);

                AccumulateL1LightmapIndirect(sh, scaled, ray.D, normalWS);
            }
        }
        else
        {
            // debug only
            // color.rgb += float3(1, 0, 1);
        }
    }

    ValidateSampleColor(color);
    AddDirectional(Push.directional, index, Push.compactedCount, sh, dominantDirection.xyz, sampleScale);

    float *lightmap = Push.lightmap;
    if (lightmap == nullptr)
    {
        AddToTexel(currentBounce, index, color.rgb * sampleScale);
        return;
    }

    float4 previous = float4(
        currentBounce[index * 3 + 0],
        currentBounce[index * 3 + 1],
        currentBounce[index * 3 + 2],
        1.0);

    AccumulateColor(previous, sampleIndex, color);
    currentBounce[index * 3 + 0] = previous.r;
    currentBounce[index * 3 + 1] = previous.g;
    currentBounce[index * 3 + 2] = previous.b;

    bool last = Push.sampleIndex == (Push.maxSamples - 1);
    [branch]
    if (last)
    {
        previous.rgb *= INDIRECT_INTENSITY;

        lightmap[index * 3 + 0] += previous.r;
        lightmap[index * 3 + 1] += previous.g;
        lightmap[index * 3 + 2] += previous.b;
    }
}
