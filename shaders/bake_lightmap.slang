#include "includes/core.slang"
#include "includes/denoise_state.slang"
#include "includes/path.slang"
#include "includes/sobol_burley.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    // tile of texels in this dispatch
    uint texelStart;
    uint texelEnd;
    uint texelCount; // in the whole lightmap

    // samples of each texel in this dispatch
    uint sampleStart;
    uint sampleEnd;
    uint sampleCount; // in all dispatches

    uint bounceCount;
    uint directionalCount;
    uint hasPathTree;
    // The denoiser filters indirect light on its own, it's stored after everything else then. Added to the direct light
    // otherwise.
    uint separateIndirect;

    float4 *lightmap;
    uint2 *texelTriangles;
    Light *lights;
    float4 *pathTree;
    uint *pathPrimitiveToLeaf;
};

Path StartPath(uint texel, uint sampleIndex)
{
    uint sampleCount = Push.sampleCount;
    uint triangleSample = sampleIndex;
    uint visibilityIndex = SelectTriangle(Push.texelTriangles, texel, sampleCount, triangleSample);

    Path path;
    CreateSample(visibilityIndex, triangleSample, sampleCount, path.P, path.N, path.Ng, path.indexing, path.terminator);
    path.throughput = 1.0;
    path.vertex = 0;
    return path;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = Push.texelStart + threadID.x;
    if (index >= Push.texelEnd)
    {
        return;
    }

    float3 direct = 0.0;
    float3 indirect = 0.0;
    float3 indirectDirection = 0.0;
    SHProbeL2 indirectSH = SHProbeL2::zero();

    uint sampleIndex = Push.sampleStart;
    Path path = StartPath(index, sampleIndex);
    float3 texelNormal = path.N;
    PathLight light = PathLight::zero();

    // A thread starts its next sample as soon as a path ends, instead of waiting for the longest one of the group
    while (true)
    {
        if (PathStep(path, Push.bounceCount, light))
        {
            continue;
        }

        if (all(isfinite(light.emission)))
        {
            direct += light.emission;
            light.dominantDirection += light.direction * Luminance(light.emission);
            AccumulateL1LightmapIndirect(light.sh, light.emission, light.direction, texelNormal);
        }
        if (all(isfinite(light.indirect)))
        {
            float3 current = max(light.indirect, 0.0) * INDIRECT_INTENSITY;
            indirect += current;
            indirectDirection += light.direction * Luminance(current);
            AccumulateL1LightmapIndirect(indirectSH, current, light.direction, texelNormal);
        }

        sampleIndex++;
        if (sampleIndex >= Push.sampleEnd)
        {
            break;
        }
        path = StartPath(index, sampleIndex);
        texelNormal = path.N;
        light.emission = 0.0;
        light.indirect = 0.0;
    }
    direct += light.direct;

    float sampleScale = 1.0 / float(Push.sampleCount);
    if (Push.separateIndirect != 0)
    {
        float4 *indirectLightmap = Push.lightmap + Push.texelCount * (1 + DirectionalCount());
        AddToTexel(indirectLightmap, index, indirect * sampleScale);
        AddDirectional(indirectLightmap, index, Push.texelCount, indirectSH, indirectDirection, sampleScale);
    }
    else
    {
        direct += indirect;
        light.dominantDirection += indirectDirection;
        for (uint i = 0; i < 4; i++)
        {
            light.sh.sh[i] += indirectSH.sh[i];
        }
    }
    AddToTexel(Push.lightmap, index, direct * sampleScale);
    AddDirectional(Push.lightmap, index, Push.texelCount, light.sh, light.dominantDirection, sampleScale);
}
