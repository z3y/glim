#pragma once

#include "bindings.slang"
#include "compaction.slang"
#include "sample_mask.slang"
#include "denoise_state.slang"

// Must match denoiser.rs
struct PushConstants
{
    RayTracingData rt;

    uint2 *compaction;
    LightmapInfo *lightmapsInfo;
    uint2 *texelTriangles;
    // sum of all samples of the term, followed by the directional part
    float *lightmap;
    // see denoise_state.slang
    uint *state;
    // Four layers with the size of the region, see DENOISE_LAYER
    uint4 *scratch;

    uint texelCount;

    // Square region of one lightmap
    uint origin; // x | y << 16
    // pass | border of this dispatch << 8 | size of the region << 16
    uint dispatch;
    uint lightmapGroup; // | front face << 31

    // samples in the first half
    float halfFraction;
    float outputScale;

    property uint Pass { get { return dispatch & 0xFF; } }
    // texels outside of the region that are part of the dispatch too
    property int Border { get { return int((dispatch >> 8) & 0xFF); } }
    property uint Size { get { return dispatch >> 16; } }
};

static const uint DENOISE_FRONT_FACE_BIT = 1u << 31;
static const uint DENOISE_LAYER_SAMPLES = 0;
static const uint DENOISE_LAYER_SURFACES = 1;
// Results of the first and the second pass. The last ones reuse the layer of the first pass.
static const uint DENOISE_LAYER_FIRST = 2;
static const uint DENOISE_LAYER_SECOND = 3;
// texels around the region that are in the scratch buffer too
static const int DENOISE_BORDER = 52;

// Index in a layer, p can be in the border
uint CellIndex(uint layer, int2 p)
{
    uint stride = Push.Size + DENOISE_BORDER * 2;
    return (layer * stride + uint(p.y + DENOISE_BORDER)) * stride + uint(p.x + DENOISE_BORDER);
}

bool IsInRegion(int2 p)
{
    return all(p >= -DENOISE_BORDER) && all(p < int(Push.Size) + DENOISE_BORDER);
}

// position in the region of a thread
int2 DispatchTexel(uint2 threadID)
{
    return int2(threadID) - Push.Border;
}

// Compacted index of a texel in the region, uint::maxValue if there isn't one
uint RegionTexel(int2 p)
{
    uint lightmapGroup = Push.lightmapGroup & ~DENOISE_FRONT_FACE_BIT;
    bool frontFace = (Push.lightmapGroup & DENOISE_FRONT_FACE_BIT) != 0;
    int2 coords = int2(Push.origin & 0xFFFF, Push.origin >> 16) + p;
    int2 resolution = int2(Push.lightmapsInfo[lightmapGroup].resolution);
    if (any(coords < 0) || any(coords >= resolution))
    {
        return uint::maxValue;
    }
    return GetCompactedIndex(uint2(coords), lightmapGroup, frontFace);
}

// The filtered light is added to the one of the terms before
void WriteResult(uint index, float3 color)
{
    AddState(Push.state, index, uint(DenoiseValue::Result), color * Push.outputScale);
}

void WriteDirectional(uint index, uint i, float3 value)
{
    AddState(Push.state, index, uint(DenoiseValue::Directional) + i, value);
}

float3 LoadDirectional(uint index, uint i)
{
    return LoadTexel(Push.lightmap, index + Push.texelCount * (1 + i));
}

// How the world position changes from one texel to the next one
struct TexelPlane
{
    float3 position;
    float3 normal;
    float3 geometricNormal;
    float3 dx;
    float3 dy;
    float texelSize;

    // Weight of another texel, 0 if it isn't a continuation of the same surface. Charts next to each other in the
    // lightmap are usually far away or have other axes, the position this texel should have doesn't match then.
    float Weight(int2 offset, float3 otherPosition, float3 otherNormal)
    {
        float cosine = dot(normal, otherNormal);
        float3 expected = position + dx * float(offset.x) + dy * float(offset.y);
        // positions are from the covered part of a texel, and curved surfaces bend away from the plane
        float tolerance = texelSize * (1.0 + 0.35 * length(float2(offset)));
        if (cosine < 0.2 || distance(expected, otherPosition) > tolerance)
        {
            return 0.0;
        }
        // Different surfaces can be closer together than a texel. The same one only leaves the plane as far as the
        // normal changes. Smooth normals can be tilted away from a flat face, where only the plane of the triangle
        // matches. On curved surfaces with large triangles it's the one of the smooth normal.
        float3 between = otherPosition - position;
        float sine = sqrt(saturate(1.0 - cosine * cosine));
        float planeDistance = min(abs(dot(between, normal)), abs(dot(between, geometricNormal)));
        if (planeDistance > length(between) * sine + texelSize * 0.25)
        {
            return 0.0;
        }
        return exp((cosine - 1.0) * 10.0);
    }

    [mutating]
    void Scale(float scale)
    {
        position *= scale;
        normal *= scale;
        geometricNormal *= scale;
        dx *= scale;
        dy *= scale;
        texelSize *= scale;
    }

    [mutating]
    void Add(TexelPlane other, float weight)
    {
        position += other.position * weight;
        normal += other.normal * weight;
        geometricNormal += other.geometricNormal * weight;
        dx += other.dx * weight;
        dy += other.dy * weight;
        texelSize += other.texelSize * weight;
    }

    static TexelPlane Create(uint visibilityIndex, bool frontFace)
    {
        float4 visibility = LoadFloat4(Push.rt.visibility, visibilityIndex);
        float2 bary = visibility.xy;
        Vertex v[3] = TriangleVertices(asuint(visibility.z));

        float3 edge1 = v[1].position - v[0].position;
        float3 edge2 = v[2].position - v[0].position;
        float3 normal = v[0].DecodeNormal() * (1.0 - bary.x - bary.y) + v[1].DecodeNormal() * bary.x + v[2].DecodeNormal() * bary.y;

        TexelPlane plane;
        plane.position = v[0].position + edge1 * bary.x + edge2 * bary.y;
        plane.normal = normalize(normal) * (frontFace ? 1.0 : -1.0);
        // only used for the distance to the plane, the side doesn't matter
        plane.geometricNormal = normalize(cross(edge1, edge2));

        TexelSpace space = TexelSpace::Create(v);
        float2 stepX = space.BaryStep(float2(1.0, 0.0));
        float2 stepY = space.BaryStep(float2(0.0, 1.0));
        plane.dx = edge1 * stepX.x + edge2 * stepX.y;
        plane.dy = edge1 * stepY.x + edge2 * stepY.y;
        plane.texelSize = (length(plane.dx) + length(plane.dy)) * 0.5;
        return plane;
    }
};

// Several triangles can share a texel, which has the average light of all of them. The plane is averaged with the same
// weights, otherwise texels on an edge would only be filtered with the ones on one side of it, and lose the anti
// aliasing. See SelectTriangle for the layout.
TexelPlane LoadTexelPlane(uint index)
{
    bool frontFace = (Push.lightmapGroup & DENOISE_FRONT_FACE_BIT) != 0;
    uint2 entry = LoadUInt2(Push.texelTriangles, index);
    TexelPlane plane = TexelPlane::Create(entry.x, frontFace);
    uint list = entry.y;
    if (list == 0)
    {
        return plane;
    }

    uint *lists = (uint *)Push.texelTriangles;
    uint last = lists[list] - 1;
    float end = last > 0 ? asfloat(lists[list + 1]) : 1.0;
    float weightSum = end;
    TexelPlane sum = plane;
    sum.Scale(end);
    for (uint i = 1; i <= last; i++)
    {
        float start = end;
        end = i < last ? asfloat(lists[list + 1 + i]) : 1.0;
        float weight = end - start;
        TexelPlane other = TexelPlane::Create(entry.x + i, frontFace);
        // only if it's a continuation of the same surface
        if (weight > 0.0 && dot(plane.normal, other.normal) > 0.0 && distance(plane.position, other.position) < plane.texelSize * 2.0)
        {
            sum.Add(other, weight);
            weightSum += weight;
        }
    }
    sum.Scale(1.0 / weightSum);
    sum.normal = normalize(sum.normal);
    sum.geometricNormal = normalize(sum.geometricNormal);
    return sum;
}

// Both halves of the samples as half floats, and the standard deviation of one half in w
struct DenoiseCell
{
    float3 a;
    float3 b;
    float3 deviation;

    // Lights without soft shadows, and everything they don't reach
    bool IsNoiseFree()
    {
        return all(deviation <= min(a, b) * 2e-3);
    }
};

static const uint DENOISE_INVALID = 0xFFFFFFFFu;

// RGB9E5
uint PackDeviation(float3 value)
{
    value = clamp(value, 0.0, 65000.0);
    float largest = max(max(value.x, value.y), value.z);
    if (largest < 1e-8)
    {
        return 0;
    }
    int exponent = clamp(int(floor(log2(largest))) + 1, -15, 16);
    float scale = exp2(float(9 - exponent));
    if (uint(largest * scale + 0.5) == 512)
    {
        scale *= 0.5;
        exponent++;
    }
    // one exponent less than the format has, so all bits set can't be a valid value
    uint3 mantissa = min(uint3(value * scale + 0.5), 511);
    return mantissa.x | (mantissa.y << 9) | (mantissa.z << 18) | (uint(min(exponent, 15) + 15) << 27);
}

float3 UnpackDeviation(uint packed)
{
    // 2^(exponent - 15 - 9)
    float scale = asfloat(((packed >> 27) + 103) << 23);
    return float3(packed & 511, (packed >> 9) & 511, (packed >> 18) & 511) * scale;
}

uint4 PackCell(float3 a, float3 b, uint deviation)
{
    // no infinity
    a = min(a, 65504.0);
    b = min(b, 65504.0);
    return uint4(PackHalf2(a.xy), PackHalf2(float2(a.z, b.x)), PackHalf2(b.yz), deviation);
}

DenoiseCell UnpackCell(uint4 packed)
{
    float2 middle = UnpackHalf2(packed.y);
    DenoiseCell cell;
    cell.a = float3(UnpackHalf2(packed.x), middle.x);
    cell.b = float3(middle.y, UnpackHalf2(packed.z));
    cell.deviation = UnpackDeviation(packed.w);
    return cell;
}

// Surface of a texel: position in xyz, normal and the usable texels of the patch around it in w
static const uint PATCH_COUNT = 12;
// Sparse 7x7 patch without the center, the first 8 are 3x3
static const int2 PATCH[PATCH_COUNT] = {
    int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
    int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1),
    int2(3, 1), int2(-3, -1), int2(-1, 3), int2(1, -3),
};

uint PackSurfaceNormal(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 e = n.z >= 0.0 ? n.xy : OctahedronWrap(n.xy);
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 1023.0));
    return q.x | (q.y << 10);
}

float3 UnpackSurfaceNormal(uint packed)
{
    float2 q = float2(packed & 1023, (packed >> 10) & 1023);
    return DecodeNormalOctahedron(q / 1023.0 * 2.0 - 1.0);
}

uint4 LoadUInt4(uint4 *data, uint index)
{
    return loadAligned<16>(data + index);
}

void StoreUInt4(uint4 *data, uint index, uint4 value)
{
    storeAligned<16>(data + index, value);
}

// Difference between two texels compared to their noise for both halves, on average 0 if there is nothing else.
// The trend is the expected change from p to q.
float2 NoiseDistance(DenoiseCell p, DenoiseCell q, float strength, float3 trendA, float3 trendB)
{
    float3 varianceP = p.deviation * p.deviation;
    float3 varianceQ = q.deviation * q.deviation;
    float3 variance = varianceP + varianceQ;
    float3 expected = varianceP + min(varianceP, varianceQ);
    // differences this small aren't visible, even if they aren't noise
    float3 scale = 1.0 / (variance * strength + p.a * p.b * 1e-5 + 1e-12);

    float3 differenceA = p.a + trendA - q.a;
    float3 differenceB = p.b + trendB - q.b;
    float2 distances = float2(dot(differenceA * differenceA - expected, scale),
                              dot(differenceB * differenceB - expected, scale));
    return clamp(distances * (1.0 / 3.0), -10.0, 1e4);
}

// Weighted least squares fit of a plane, evaluated at the texel in the center
struct LinearFit
{
    // sums of the weight times 1, x, y, xx, xy, yy
    float w;
    float2 wp;
    float3 wpp;

    [mutating]
    void Add(float weight, float2 p)
    {
        w += weight;
        wp += p * weight;
        wpp += float3(p.x * p.x, p.x * p.y, p.y * p.y) * weight;
    }

    // Multipliers for the sums of the weight times value, value * x and value * y
    float3 Solve()
    {
        float xx = wpp.x + w * 1e-3;
        float yy = wpp.z + w * 1e-3;
        float xy = wpp.y;
        float determinant = xx * yy - xy * xy;
        float2 slope = float2(wp.x * yy - wp.y * xy, wp.y * xx - wp.x * xy) / max(determinant, 1e-20);
        float remaining = w - dot(slope, wp);
        if (determinant <= 0.0 || remaining < w * 1e-3)
        {
            return float3(1.0 / max(w, 1e-20), 0.0, 0.0);
        }
        return float3(1.0, -slope) / remaining;
    }
};

struct WeightedValue
{
    float3 sum;
    float3 sumX;
    float3 sumY;

    [mutating]
    void Add(float weight, float2 p, float3 value)
    {
        value *= weight;
        sum += value;
        sumX += value * p.x;
        sumY += value * p.y;
    }

    float3 Evaluate(float3 fit)
    {
        return sum * fit.x + sumX * fit.y + sumY * fit.z;
    }

    // Change of the value for one step in x and y
    float2x3 Slope(LinearFit fit)
    {
        float2 center = fit.wp / fit.w;
        // small for charts that are a single texel wide
        float xx = fit.wpp.x - fit.wp.x * center.x + 1e-2 * fit.w;
        float yy = fit.wpp.z - fit.wp.y * center.y + 1e-2 * fit.w;
        float xy = fit.wpp.y - fit.wp.x * center.y;
        float3 x = sumX - sum * center.x;
        float3 y = sumY - sum * center.y;
        return float2x3(x * yy - y * xy, y * xx - x * xy) / (xx * yy - xy * xy);
    }
};
