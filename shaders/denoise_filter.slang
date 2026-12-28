// Denoises the compacted texels of one lighting term (emission and sky, lights, area lights or one bounce).
//
// Every term is baked in two halves with independent noise. The difference between them is the real noise of a texel,
// so the filter only averages texels that are the same within it: non-local means weights with the variance removed
// (Rousselle et al. 2012). The weights of a half are from the other one, otherwise outliers would find each other.
// The result is a linear fit of the light around the texel instead of an average, which keeps gradients, contact
// shadows and the edges of charts (like NFOR, Bitterli et al. 2016).
//
// Runs twice. The second pass filters the noisy samples again, with the less noisy result of the first one as the guide.
// denoise_smooth.slang runs after it.

#include "includes/denoise.slang"

[[vk::push_constant]]
PushConstants Push;

enum FilterPass : uint
{
    First = 0,
    Second = 1,
};

// Largest difference that still counts as noise, relative to its variance
static const float DENOISE_STRENGTH_FIRST = 0.7;
static const float DENOISE_STRENGTH_SECOND = 0.5;

static const int WINDOW = 8;
static const int PATCH_EXTENT = 3;
static const int GRADIENT_RADIUS = 2;
static const int GROUP_SIZE = 8;
static const int TILE_BORDER = WINDOW + PATCH_EXTENT;
static const int TILE_SIZE = GROUP_SIZE + TILE_BORDER * 2;
static const uint TILE_CELLS = TILE_SIZE * TILE_SIZE;

// All texels the group needs, a texel is used by most of its threads
groupshared uint4 tileGuide[TILE_CELLS];
groupshared uint4 tileSurfaces[TILE_CELLS];

uint TileIndex(int2 p)
{
    return uint((p.y + TILE_BORDER) * TILE_SIZE + p.x + TILE_BORDER);
}

[shader("compute")]
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void main(uint3 threadID: SV_DispatchThreadID, uint3 groupID: SV_GroupID, uint3 local: SV_GroupThreadID, uint localIndex: SV_GroupIndex)
{
    bool second = Push.Pass == uint(FilterPass::Second);
    uint guideLayer = second ? DENOISE_LAYER_FIRST : DENOISE_LAYER_SAMPLES;
    uint outputLayer = second ? DENOISE_LAYER_SECOND : DENOISE_LAYER_FIRST;
    int2 tileOrigin = DispatchTexel(groupID.xy * GROUP_SIZE);

    for (uint i = localIndex; i < TILE_CELLS; i += GROUP_SIZE * GROUP_SIZE)
    {
        int2 p = tileOrigin + int2(i % TILE_SIZE, i / TILE_SIZE) - TILE_BORDER;
        uint4 guide = DENOISE_INVALID;
        uint4 surface = 0;
        if (IsInRegion(p))
        {
            guide = LoadUInt4(Push.scratch, CellIndex(guideLayer, p));
            surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, p));
        }
        tileGuide[i] = guide;
        tileSurfaces[i] = surface;
    }
    GroupMemoryBarrierWithGroupSync();

    int2 p = tileOrigin + int2(local.xy);
    if (any(p >= int(Push.Size) + Push.Border))
    {
        return;
    }

    uint4 packedCenter = tileGuide[TileIndex(local.xy)];
    if (packedCenter.w == DENOISE_INVALID)
    {
        StoreUInt4(Push.scratch, CellIndex(outputLayer, p), DENOISE_INVALID);
        return;
    }

    DenoiseCell centerSample = UnpackCell(LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, p)));
    uint index = RegionTexel(p);
    bool inside = all(p >= 0) && all(p < int(Push.Size));
    if (centerSample.IsNoiseFree())
    {
        StoreUInt4(Push.scratch, CellIndex(outputLayer, p), PackCell(centerSample.a, centerSample.b, 0));
        if (second && inside)
        {
            for (uint i = 0; i < DirectionalCount(); i++)
            {
                uint offset = index + Push.texelCount * (1 + i);
                AddTexel(Push.lightmap, offset, LoadTexel(Push.accumulated, offset));
            }
        }
        return;
    }

    TexelPlane plane = LoadTexelPlane(index);
    uint centerMask = tileSurfaces[TileIndex(local.xy)].w >> 20;

    const float strength = second ? DENOISE_STRENGTH_SECOND : DENOISE_STRENGTH_FIRST;
    const uint patchCount = second ? 4 : PATCH_COUNT;
    centerMask &= (1u << patchCount) - 1;

    LinearFit fitA = {};
    LinearFit fitB = {};
    WeightedValue valueA = {};
    WeightedValue valueB = {};
    LinearFit fitDirectional = {};
    WeightedValue directional[2] = {};

    // the texels of the patch around this one stay the same for the whole window
    DenoiseCell patch[PATCH_COUNT + 1];
    patch[PATCH_COUNT] = UnpackCell(packedCenter);
    for (uint i = 0; i < patchCount; i++)
    {
        if ((centerMask & (1u << i)) != 0)
        {
            patch[i] = UnpackCell(tileGuide[TileIndex(int2(local.xy) + PATCH[i])]);
        }
    }

    // Local gradient of the guide. Without it only the texels along a contour line would look similar on a smooth
    // gradient, which is visible as rings. The samples of the first pass are too noisy for it.
    float2x3 slopeA = 0.0;
    float2x3 slopeB = 0.0;
    if (second)
    {
        LinearFit fit = {};
        WeightedValue gradientA = {};
        WeightedValue gradientB = {};
        for (int y = -GRADIENT_RADIUS; y <= GRADIENT_RADIUS; y++)
        {
            for (int x = -GRADIENT_RADIUS; x <= GRADIENT_RADIUS; x++)
            {
                uint tileIndex = TileIndex(int2(local.xy) + int2(x, y));
                uint4 packed = tileGuide[tileIndex];
                if (packed.w == DENOISE_INVALID)
                {
                    continue;
                }
                uint4 surface = tileSurfaces[tileIndex];
                float weight = plane.Weight(int2(x, y), asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
                DenoiseCell cell = UnpackCell(packed);
                fit.Add(weight, float2(x, y));
                gradientA.Add(weight, float2(x, y), cell.a);
                gradientB.Add(weight, float2(x, y), cell.b);
            }
        }
        slopeA = gradientA.Slope(fit);
        slopeB = gradientB.Slope(fit);
    }

    float2 largest = 0.0;
    for (int y = -WINDOW; y <= WINDOW; y++)
    {
        for (int x = -WINDOW; x <= WINDOW; x++)
        {
            int2 offset = int2(x, y);
            if (x * x + y * y > WINDOW * WINDOW + WINDOW)
            {
                continue;
            }

            int2 q = int2(local.xy) + offset;
            uint tileIndex = TileIndex(q);
            // added at the end
            if (x == 0 && y == 0)
            {
                continue;
            }
            uint4 packed = tileGuide[tileIndex];
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = tileSurfaces[tileIndex];
            float surfaceWeight = plane.Weight(offset, asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            if (surfaceWeight <= 0.0)
            {
                continue;
            }

            DenoiseCell other = UnpackCell(packed);
            float3 trendA = slopeA[0] * float(x) + slopeA[1] * float(y);
            float3 trendB = slopeB[0] * float(x) + slopeB[1] * float(y);
            float2 distances = NoiseDistance(patch[PATCH_COUNT], other, strength, trendA, trendB);
            float count = 1.0;
            uint mask = centerMask & (surface.w >> 20);
            while (mask != 0)
            {
                uint i = firstbitlow(mask);
                mask &= mask - 1;
                DenoiseCell neighbor = UnpackCell(tileGuide[TileIndex(q + PATCH[i])]);
                distances += NoiseDistance(patch[i], neighbor, strength, trendA, trendB);
                count += 1.0;
            }
            float2 weights = exp(-max(distances / count, 0.0)) * surfaceWeight;
            if (all(weights < 1e-5))
            {
                continue;
            }

            largest = max(largest, weights);

            // the guide of the second pass is not what gets filtered
            if (second)
            {
                other = UnpackCell(LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, p + offset)));
            }

            // crossed, the weight of one half is from the other
            float2 position = float2(offset) / float(WINDOW);
            fitA.Add(weights.y, position);
            fitB.Add(weights.x, position);
            valueA.Add(weights.y, position, other.a);
            valueB.Add(weights.x, position, other.b);

            if (second && LIGHTMAP_MODE != LightmapMode::NonDirectional)
            {
                float weight = (weights.x + weights.y) * 0.5;
                uint otherIndex = RegionTexel(p + offset);
                fitDirectional.Add(weight, position);
                for (uint i = 0; i < DirectionalCount(); i++)
                {
                    directional[i].Add(weight, position, LoadTexel(Push.accumulated, otherIndex + Push.texelCount * (1 + i)));
                }
            }
        }
    }

    // The texel itself always looks the same, with the full weight an outlier in both halves would stay. Details smaller
    // than the noise can still be kept because there are no other weights then.
    {
        float2 weights = max(largest, 1e-2);
        fitA.Add(weights.y, 0.0);
        fitB.Add(weights.x, 0.0);
        valueA.Add(weights.y, 0.0, centerSample.a);
        valueB.Add(weights.x, 0.0, centerSample.b);
        if (second)
        {
            float weight = (weights.x + weights.y) * 0.5;
            fitDirectional.Add(weight, 0.0);
            for (uint i = 0; i < DirectionalCount(); i++)
            {
                directional[i].Add(weight, 0.0, LoadTexel(Push.accumulated, index + Push.texelCount * (1 + i)));
            }
        }
    }

    float3 a = max(valueA.Evaluate(fitA.Solve()), 0.0);
    float3 b = max(valueB.Evaluate(fitB.Solve()), 0.0);

    StoreUInt4(Push.scratch, CellIndex(outputLayer, p), PackCell(a, b, 0));

    if (second && inside)
    {
        float3 fit = fitDirectional.Solve();
        for (uint i = 0; i < DirectionalCount(); i++)
        {
            AddTexel(Push.lightmap, index + Push.texelCount * (1 + i), directional[i].Evaluate(fit));
        }
    }
}
