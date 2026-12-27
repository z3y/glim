#pragma once

#include "bindings.slang"
#include "util.slang"

// visibility.w of a sample, written by adjust_samples.slang before the bake.
//
// The 25 lowest bits are the cells of a 5x5 grid that samples can start from. The grid is the lightmap texel,
// or for moved samples an area of the same size around their barycentrics. Without any cell the sample always
// starts exactly at its barycentrics.
//
// Moved samples keep their triangle, but the barycentrics are outside of it and extend its plane.
static const uint SAMPLE_GRID = 5;
static const uint SAMPLE_CELLS = SAMPLE_GRID * SAMPLE_GRID;
static const uint SAMPLE_ALL_CELLS = (1u << SAMPLE_CELLS) - 1u;
static const uint SAMPLE_MOVED_BIT = 1u << SAMPLE_CELLS;

// Converts between the barycentrics of a triangle and lightmap texels
struct TexelSpace
{
    float2 origin;
    float2 edge1;
    float2 edge2;
    // 0 for triangles without an area in the lightmap
    float invDet;

    static TexelSpace Create(Vertex v[3])
    {
        float2 duv1 = v[1].uv - v[0].uv;
        float2 duv2 = v[2].uv - v[0].uv;
        float det = duv1.x * duv2.y - duv1.y * duv2.x;
        float resolution = float(v[0].Resolution());

        TexelSpace space;
        space.origin = v[0].uv * resolution;
        space.edge1 = duv1 * resolution;
        space.edge2 = duv2 * resolution;
        space.invDet = abs(det) > 1e-12 ? 1.0 / (det * resolution * resolution) : 0.0;
        return space;
    }

    float2 Texel(float2 bary)
    {
        return origin + edge1 * bary.x + edge2 * bary.y;
    }

    // change of the barycentrics when moving by this many texels
    float2 BaryStep(float2 texels)
    {
        return float2(edge2.y * texels.x - edge2.x * texels.y, edge1.x * texels.y - edge1.y * texels.x) * invDet;
    }
};

// Corner of the grid in texels
float2 SampleGridMin(float2 texel, bool moved)
{
    return moved ? texel - 0.5 : floor(texel);
}

bool IsInsideTriangle(float2 bary)
{
    return bary.x > 0.0 && bary.y > 0.0 && (bary.x + bary.y) < 1.0;
}

// Point on the triangle for barycentrics outside of it
float2 ClampBarycentrics(float2 bary)
{
    bary = max(bary, 0.0);
    return bary / max(bary.x + bary.y, 1.0);
}

// Uniform point on the usable cells, in the [0, 1] range of the grid
float2 SampleCells(uint cells, float2 xi)
{
    uint count = countbits(cells);
    float scaled = xi.x * float(count);
    uint skip = min(uint(scaled), count - 1);
    xi.x = saturate(scaled - float(skip));

    for (uint i = 0; i < skip; i++)
    {
        cells &= cells - 1;
    }
    uint cell = firstbitlow(cells);
    return (float2(cell % SAMPLE_GRID, cell / SAMPLE_GRID) + xi) / float(SAMPLE_GRID);
}

// Moves the barycentrics to a random position on the usable part of the texel
float2 JitterBarycentrics(TexelSpace space, float2 bary, uint flags, float2 xi)
{
    uint cells = flags & SAMPLE_ALL_CELLS;
    if (cells == 0)
    {
        return bary;
    }

    bool moved = (flags & SAMPLE_MOVED_BIT) != 0;
    float2 texel = space.Texel(bary);
    float2 toGrid = SampleGridMin(texel, moved) - texel;

    // The first attempt uses the whole texel to keep the stratification of xi, the ones after it only pick usable
    // cells. Both are uniform on the usable area. A cell can be partly outside the triangle.
    float2 p = xi;
    const uint attempts = 10;
    [loop]
    for (uint i = 0; i < attempts; i++)
    {
        uint2 cell = min(uint2(p * float(SAMPLE_GRID)), SAMPLE_GRID - 1);
        if (i > 0 || (cells & (1u << (cell.y * SAMPLE_GRID + cell.x))) != 0)
        {
            float2 jittered = bary + space.BaryStep(toGrid + p);
            if (moved || IsInsideTriangle(jittered))
            {
                return jittered;
            }
        }

        xi = hash_float2_to_float2(xi);
        p = SampleCells(cells, xi);
    }
    return bary;
}
