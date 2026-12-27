#include "includes/core.slang"
#include "includes/sobol_burley.slang"
#include "includes/light_tree.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    uint compactedCount;
    uint sampleIndex;
    uint maxSamples;
    uint pad0;

    float *lightmap;
    float4 *lightTree;
    uint *primitiveToLeaf;
    uint2 *texelTriangles;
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
    float sampleScale = 1.0 / float(sampleCount);
    float invPi = 1.0 / float.getPi();

    float3 positionWS;
    float3 normalWS;
    float3 geometricNormalWS;
    uint3 indexing;
    ShadowTerminator terminator;
    uint triangleSample = sampleIndex;
    uint visibilityIndex = SelectTriangle(Push.texelTriangles, index, sampleCount, triangleSample);
    CreateSample(visibilityIndex, triangleSample, sampleCount, positionWS, normalWS, geometricNormalWS, indexing, terminator);

    float4 color = float4(0.0, 0.0, 0.0, 1.0);
    float3 throughput = float3(1.0);
    float4 dominantDirection = 0.0;
    SHProbeL2 sh = SHProbeL2::zero();

    float2 xiBounce = SobolBurleySample2D(indexing.x, DIMENSION_BOUNCE, indexing.y, indexing.z);

    Ray ray;
    ray.P = positionWS;
    ray.D = RandomDirectionInHemisphereCosine(normalWS, xiBounce);
    ray.tMin = 0;
    ray.tMax = RAY_MAX;

    if (EMISSIVE_TRIANGLES_COUNT > 0)
    {
        float xiPick = SobolBurleySample1D(indexing.x, DIMENSION_LIGHT_PICK, indexing.y, indexing.z);
        float2 xiLight = SobolBurleySample2D(indexing.x, DIMENSION_TRIANGLE_LIGHT, indexing.y, indexing.z);

        uint emissivePrimitiveID;
        float selectionPmf;

        if (LightTreeSample(Push.lightTree, positionWS, normalWS, true, xiPick, emissivePrimitiveID, selectionPmf))
        {
            float3 L;
            float pdf = 0.0;
            float3 current = ShadeTriangleLight(emissivePrimitiveID, positionWS, normalWS, geometricNormalWS, xiLight, throughput, selectionPmf, pdf, L, false, terminator);
            float NoL = saturate(dot(L, normalWS));

            current *= MISWeight(pdf, NoL * invPi);
            color.rgb += current * NoL;
            dominantDirection.xyz += L * Luminance(current * NoL);
            AccumulateL1LightmapDirect(sh, current, L, normalWS);
        }
    }

    bool rayAboveSurface = IsAboveSurface(ray.D, geometricNormalWS);

    Hit hit;
    if (!rayAboveSurface)
    {
        // no contribution, see IsAboveSurface
    }
    else if (TraceRay(ray, hit))
    {
        Surface surface = Surface::Get(hit.primitiveID, hit.bary, hit.frontFace);

        if (!hit.frontFace)
        {
            if (!surface.backfaceGI)
            {
                color.a = 0.0;
            }
        }

        if (surface.emissive)
        {
            float3 emission = SampleSurfaceEmission(surface) * color.a;

            if (any(emission > 0.0))
            {
                float weight = 1.0;

                if (EMISSIVE_TRIANGLES_COUNT > 0)
                {
                    float selectionPmf = LightTreePmf(Push.lightTree, Push.primitiveToLeaf, hit.primitiveID, positionWS, normalWS, true);

                    if (selectionPmf > 0.0)
                    {
                        float lightPdf = selectionPmf * TriangleLightPdf(hit.primitiveID, positionWS, normalWS, surface.P, false);
                        float bsdfPdfH = saturate(dot(normalWS, ray.D)) * invPi;
                        weight = MISWeight(bsdfPdfH, lightPdf);
                    }
                }

                emission *= weight;
                color.rgb += emission;
                dominantDirection.xyz += ray.D * Luminance(emission);
                AccumulateL1LightmapIndirect(sh, emission, ray.D, normalWS);
            }
        }
    }
    else
    {
        float3 current = SampleSkybox(ray.D);
        color.rgb += current;
        dominantDirection.xyz += ray.D * Luminance(current);
        AccumulateL1LightmapIndirect(sh, current, ray.D, normalWS);
    }

    AddToTexel(Push.lightmap, index, max(color.rgb, 0.0) * sampleScale);
    AddDirectional(Push.lightmap, index, Push.compactedCount, sh, dominantDirection.xyz, sampleScale);
}
