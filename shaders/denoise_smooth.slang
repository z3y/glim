// Last two passes of the denoiser, for the blotches that are left after the other ones. Filters their result instead of
// the samples. The noise of it is known too because both halves were filtered separately, and it's a lot smaller, so only
// texels that are nearly the same are averaged. The first one skips texels to reach further, the second one fills the
// gaps (a-trous, Dammertz et al. 2010).

#include "includes/denoise.slang"

[[vk::push_constant]]
PushConstants Push;

enum SmoothPass : uint
{
    Wide = 0,
    Last = 1,
};

static const int WINDOW = 4;
static const float STRENGTH = 0.1;
static const int WIDE_STEP = 3;
static const int GROUP_SIZE = 8;
static const uint GROUP_THREADS = GROUP_SIZE * GROUP_SIZE;
static const uint MAX_TILE_SIZE = GROUP_SIZE + (WINDOW * WIDE_STEP + 1) * 2;

// All texels the group needs. The surfaces are only needed once for each texel of the window, there is no space for them
// with 32 KiB.
groupshared uint4 tileGuide[MAX_TILE_SIZE * MAX_TILE_SIZE];
groupshared uint groupTexels;

[shader("compute")]
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void main(uint3 groupID: SV_GroupID, uint3 localID: SV_GroupThreadID, uint localIndex: SV_GroupIndex)
{
    bool last = Push.Pass == uint(SmoothPass::Last);
    int step = last ? 1 : WIDE_STEP;
    uint sourceLayer = last ? DENOISE_LAYER_FIRST : DENOISE_LAYER_SECOND;

    int2 tileOrigin = DispatchTexel(groupID.xy * GROUP_SIZE);
    int2 local = int2(localID.xy);
    int2 p = tileOrigin + local;
    uint index = all(p < int(Push.Size) + Push.Border) ? RegionTexel(p) : uint::maxValue;

    if (localIndex == 0)
    {
        groupTexels = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (index != uint::maxValue)
    {
        InterlockedOr(groupTexels, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupTexels == 0)
    {
        return;
    }

    int tileBorder = WINDOW * step + 1;
    int tileSize = GROUP_SIZE + tileBorder * 2;
    for (uint i = localIndex; i < tileSize * tileSize; i += GROUP_THREADS)
    {
        int2 q = tileOrigin + int2(i % tileSize, i / tileSize) - tileBorder;
        tileGuide[i] = LoadUInt4(Push.scratch, CellIndex(sourceLayer, q));
    }
    GroupMemoryBarrierWithGroupSync();

    if (index == uint::maxValue)
    {
        return;
    }
    // position of the texel in the tile
    int tileCenter = (local.y + tileBorder) * tileSize + local.x + tileBorder;
    TexelPlane plane = LoadTexelPlane(index);

    // The surrounding texels, and the gradient like in the second pass
    LinearFit fit = {};
    WeightedValue gradientA = {};
    WeightedValue gradientB = {};
    DenoiseCell patch[9];
    uint patchMask = 0;
    for (int y = -2; y <= 2; y++)
    {
        for (int x = -2; x <= 2; x++)
        {
            int2 q = p + int2(x, y);
            uint4 packed = tileGuide[tileCenter + y * tileSize + x];
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, q));
            float weight = plane.Weight(int2(x, y), asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            if (weight <= 0.0)
            {
                continue;
            }
            DenoiseCell cell = UnpackCell(packed);
            fit.Add(weight, float2(x, y));
            gradientA.Add(weight, float2(x, y), cell.a);
            gradientB.Add(weight, float2(x, y), cell.b);
            if (all(abs(int2(x, y)) <= 1))
            {
                uint i = uint((y + 1) * 3 + x + 1);
                patch[i] = cell;
                patchMask |= 1u << i;
            }
        }
    }
    float2x3 slopeA = gradientA.Slope(fit);
    float2x3 slopeB = gradientB.Slope(fit);

    LinearFit fitA = {};
    LinearFit fitB = {};
    WeightedValue valueA = {};
    WeightedValue valueB = {};
    for (int y = -WINDOW; y <= WINDOW; y++)
    {
        for (int x = -WINDOW; x <= WINDOW; x++)
        {
            if (x * x + y * y > WINDOW * WINDOW + WINDOW)
            {
                continue;
            }
            int2 offset = int2(x, y) * step;
            int tileOther = tileCenter + offset.y * tileSize + offset.x;
            uint4 packed = tileGuide[tileOther];
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, p + offset));
            float weight = plane.Weight(offset, asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            if (weight <= 0.0)
            {
                continue;
            }
            DenoiseCell other = UnpackCell(packed);
            float3 trendA = slopeA[0] * float(offset.x) + slopeA[1] * float(offset.y);
            float3 trendB = slopeB[0] * float(offset.x) + slopeB[1] * float(offset.y);
            float2 distances = 0.0;
            float count = 0.0;
            uint mask = patchMask;
            while (mask != 0)
            {
                uint i = firstbitlow(mask);
                mask &= mask - 1;
                uint4 neighbor = tileGuide[tileOther + (int(i / 3) - 1) * tileSize + int(i % 3) - 1];
                if (neighbor.w != DENOISE_INVALID)
                {
                    distances += NoiseDistance(patch[i], UnpackCell(neighbor), STRENGTH, trendA, trendB);
                    count += 1.0;
                }
            }
            float2 weights = exp(-max(distances / count, 0.0)) * weight;

            float2 position = float2(x, y) / float(WINDOW);
            fitA.Add(weights.y, position);
            fitB.Add(weights.x, position);
            valueA.Add(weights.y, position, other.a);
            valueB.Add(weights.x, position, other.b);
        }
    }

    float3 a = max(valueA.Evaluate(fitA.Solve()), 0.0);
    float3 b = max(valueB.Evaluate(fitB.Solve()), 0.0);
    if (last)
    {
        WriteResult(index, lerp(b, a, Push.halfFraction));
    }
    else
    {
        StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_FIRST, p), PackCell(a, b, 0));
    }
}
