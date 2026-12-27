#include "includes/core.slang"
#include "includes/sobol_burley.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    uint texelCount;
    uint sampleIndex;
    uint sampleCount;
    uint mixed;

    float *lightmap;
    uint2 *texelTriangles;

    Light *lights;
    uint lightsStart;
    uint lightsEnd;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = threadID.x;

    if (index >= Push.texelCount)
    {
        return;
    }

    uint sampleIndex = Push.sampleIndex;
    uint sampleCount = Push.sampleCount;
    uint lightsStart = Push.lightsStart;
    uint lightsEnd = Push.lightsEnd;
    bool mixed = Push.mixed == 1;
    float sampleScale = 1.0 / float(sampleCount);

    float3 positionWS;
    float3 normalWS;
    float3 geometricNormalWS;
    uint3 indexing;
    ShadowTerminator terminator;
    uint triangleSample = sampleIndex;
    uint visibilityIndex = SelectTriangle(Push.texelTriangles, index, sampleCount, triangleSample);
    CreateSample(visibilityIndex, triangleSample, sampleCount, positionWS, normalWS, geometricNormalWS, indexing, terminator);

    float2 xiLight = SobolBurleySample2D(indexing.x, DIMENSION_LIGHT, indexing.y, indexing.z);

    float4 color = float4(0.0, 0.0, 0.0, 1.0);
    float3 throughput = float3(1.0);
    float4 dominantDirection = 0.0;
    SHProbeL2 sh = SHProbeL2::zero();

    Light *lights = Push.lights;
    for (uint lightIndex = lightsStart; lightIndex < lightsEnd; lightIndex++)
    {
        Light light = LoadLight(lights, lightIndex);
        float3 L;
        float2 xi = DecorrelateSample2D(xiLight, lightIndex);
        float3 current = ShadeLightDirect(light, positionWS, normalWS, xi, throughput, L, false, terminator);
        float NoL = saturate(dot(L, normalWS));
        color.rgb += current * NoL;
        dominantDirection.xyz += L * Luminance(current * NoL);
        AccumulateL1LightmapDirect(sh, current, L, normalWS);
    }

    AddToTexel(Push.lightmap, index, max(color.rgb, 0.0) * sampleScale);
    if (!mixed)
    {
        AddDirectional(Push.lightmap, index, Push.texelCount, sh, dominantDirection.xyz, sampleScale);
    }
}
