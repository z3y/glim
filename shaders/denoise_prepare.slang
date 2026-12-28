#include "includes/denoise.slang"

[[vk::push_constant]]
PushConstants Push;

// must match denoiser.rs
enum PreparePass : uint
{
    // copies the samples and surfaces of a region to the scratch buffer
    Load = 0,
    // noise of the samples
    Deviation = 1,
    // noise that is left after the first filter pass
    FirstDeviation = 2,
    // and after the second one
    SecondDeviation = 3,
    // writes the average of all samples without filtering
    Copy = 4,
    // usable texels of each patch
    Patch = 5,
};

void LoadSamples(int2 p)
{
    uint cell = CellIndex(DENOISE_LAYER_SAMPLES, p);
    uint index = RegionTexel(p);
    if (index == uint::maxValue)
    {
        StoreUInt4(Push.scratch, cell, DENOISE_INVALID);
        return;
    }

    float3 total = LoadTexel(Push.accumulated, index);
    float3 a = LoadTexel(Push.accumulated, index + Push.texelCount * (1 + DirectionalCount())) * Push.halfScale;
    float3 b = (total - a * Push.halfFraction) / (1.0 - Push.halfFraction);
    StoreUInt4(Push.scratch, cell, PackCell(a, max(b, 0.0), 0));

    TexelPlane plane = LoadTexelPlane(index);
    uint4 surface = uint4(asuint(plane.position), PackSurfaceNormal(plane.normal));
    StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, p), surface);
}

// Noise that is the same in both halves, from the differences to the texels on both sides. An edge or a gradient has none
// in the direction along it, noise has them in all four.
float3 SharedVariance(int2 p, uint layer, DenoiseCell cell, uint patchMask)
{
    // the first 8 texels of the patch are pairs on both sides, other charts have nothing to do with the noise
    if ((patchMask & 0xFF) != 0xFF)
    {
        return 0.0;
    }

    float3 center = cell.a + cell.b;
    float3 smallest = 1e30;
    for (uint i = 0; i < 4; i++)
    {
        uint4 packed0 = LoadUInt4(Push.scratch, CellIndex(layer, p + PATCH[i * 2]));
        uint4 packed1 = LoadUInt4(Push.scratch, CellIndex(layer, p + PATCH[i * 2 + 1]));
        if (packed0.w == DENOISE_INVALID || packed1.w == DENOISE_INVALID)
        {
            return 0.0;
        }
        DenoiseCell cell0 = UnpackCell(packed0);
        DenoiseCell cell1 = UnpackCell(packed1);
        smallest = min(smallest, abs(center - (cell0.a + cell0.b + cell1.a + cell1.b) * 0.5));
    }
    // of the sum of both halves, and with the noise of the other two texels
    float3 deviation = smallest * 0.5;
    return deviation * deviation * (1.0 / 1.5);
}

// The two halves are independent, so their difference is a measurement of the noise. It has a lot of noise by itself
// and is averaged with the texels around it.
void EstimateDeviation(int2 p, uint layer, int radius)
{
    uint index = RegionTexel(p);
    if (index == uint::maxValue)
    {
        return;
    }
    TexelPlane plane = LoadTexelPlane(index);

    float3 sum = 0.0;
    float3 sharedSum = 0.0;
    float weightSum = 0.0;
    float falloff = 1.0 / (0.5 * float(radius * radius) + 0.5);
    for (int y = -radius; y <= radius; y++)
    {
        for (int x = -radius; x <= radius; x++)
        {
            int2 q = p + int2(x, y);
            if (!IsInRegion(q))
            {
                continue;
            }
            uint4 packed = LoadUInt4(Push.scratch, CellIndex(layer, q));
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, q));
            float weight = plane.Weight(int2(x, y), asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            weight *= exp(-float(x * x + y * y) * falloff);

            DenoiseCell cell = UnpackCell(packed);
            float3 difference = cell.a - cell.b;
            sum += difference * difference * weight;
            if (weight > 0.0)
            {
                sharedSum += SharedVariance(q, layer, cell, surface.w >> 20) * weight;
            }
            weightSum += weight;
        }
    }

    // variance of the difference is twice the one of a half
    float3 deviation = weightSum > 0.0 ? sqrt(sum / weightSum * 0.5) : 0.0;
    if (weightSum > 0.0)
    {
        // Limited because it could also be detail. The smallest of four differences is less than the deviation.
        DenoiseCell center = UnpackCell(LoadUInt4(Push.scratch, CellIndex(layer, p)));
        float3 limit = layer == DENOISE_LAYER_SAMPLES ? deviation * 3.0 : (center.a + center.b) * 0.01;
        deviation = max(deviation, min(sqrt(sharedSum / weightSum) * 2.0, limit));
    }
    uint *cells = (uint *)Push.scratch;
    cells[CellIndex(layer, p) * 4 + 3] = PackDeviation(deviation);
}

// Charts next to this one can't be a part of the patch
void FindPatch(int2 p)
{
    uint index = RegionTexel(p);
    if (index == uint::maxValue)
    {
        return;
    }
    TexelPlane plane = LoadTexelPlane(index);

    uint mask = 0;
    for (uint i = 0; i < PATCH_COUNT; i++)
    {
        int2 q = p + PATCH[i];
        if (!IsInRegion(q) || LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, q)).w == DENOISE_INVALID)
        {
            continue;
        }
        float4 surface = asfloat(LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, q)));
        // the normal isn't needed, only 20 bits of w are written by the load pass and the rest can change here
        if (plane.Weight(PATCH[i], surface.xyz, plane.normal) > 0.0)
        {
            mask |= 1u << i;
        }
    }
    uint *cells = (uint *)Push.scratch;
    uint cell = CellIndex(DENOISE_LAYER_SURFACES, p) * 4 + 3;
    cells[cell] = PackSurfaceNormal(plane.normal) | (mask << 20);
}

void CopySamples(int2 p)
{
    uint index = RegionTexel(p);
    if (index == uint::maxValue)
    {
        return;
    }

    WriteResult(index, LoadTexel(Push.accumulated, index));
    for (uint i = 0; i < DirectionalCount(); i++)
    {
        uint offset = index + Push.texelCount * (1 + i);
        AddTexel(Push.lightmap, offset, LoadTexel(Push.accumulated, offset));
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    int2 p = DispatchTexel(threadID.xy);
    if (any(p >= int(Push.Size) + Push.Border))
    {
        return;
    }

    switch (PreparePass(Push.Pass))
    {
    case PreparePass::Load:
        LoadSamples(p);
        break;
    case PreparePass::Deviation:
        EstimateDeviation(p, DENOISE_LAYER_SAMPLES, 3);
        break;
    case PreparePass::FirstDeviation:
        EstimateDeviation(p, DENOISE_LAYER_FIRST, 2);
        break;
    case PreparePass::SecondDeviation:
        EstimateDeviation(p, DENOISE_LAYER_SECOND, 2);
        break;
    case PreparePass::Patch:
        FindPatch(p);
        break;
    case PreparePass::Copy:
        CopySamples(p);
        break;
    }
}
