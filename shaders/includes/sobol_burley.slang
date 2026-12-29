// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-FileCopyrightText: 2026 z3y
// SPDX-License-Identifier: Apache-2.0
//
// Adapted code from Blender Foundation

#pragma once

#include "constants.slang"
#include "util.slang"

// A shuffled, Owen-scrambled Sobol sampler, implemented with the
// techniques from the paper "Practical Hash-based Owen Scrambling"
// by Brent Burley, 2020, Journal of Computer Graphics Techniques.
//
// Note that unlike a standard high-dimensional Sobol sequence, this
// Sobol sampler uses padding to achieve higher dimensions, as described
// in Burley's paper.

// [0, uint_max] -> [0.0, 1.0)

// Performs base-2 Owen scrambling on a reversed-bit unsigned integer.
//
// This is equivalent to the Laine-Karras permutation, but much higher
// quality. See https://psychopath.io/post/2021_01_30_building_a_better_lk_hash
uint ReversedBitOwen(uint n, uint seed)
{
    n ^= n * 0x3d20adea;
    n += seed;
    n *= (seed >> 16) | 1;
    n ^= n * 0x05526c56;
    n ^= n * 0x53a22864;
    return n;
}

// Second Sobol dimension of a reversed-bit index, without the reversed-bit part of the first one.
// Its direction numbers are the rows of Pascal's triangle mod 2, (1 + x)^i. Combining them is the same as
// substituting x + 1 for x in the polynomial made of the index bits, which takes one step for every
// power of two instead of a loop over all set bits and a table.
uint SobolDimension1(uint revBitIndex)
{
    uint n = reversebits(revBitIndex);
    n ^= n >> 16;
    n ^= (n & 0xff00ff00) >> 8;
    n ^= (n & 0xf0f0f0f0) >> 4;
    n ^= (n & 0xcccccccc) >> 2;
    n ^= (n & 0xaaaaaaaa) >> 1;
    return n;
}

// Owen scrambles a Sobol dimension and converts it to [0, 1)
float SobolBurley(uint sobol, uint scrambleSeed)
{
    return UintToFloatExclusive(reversebits(ReversedBitOwen(sobol, scrambleSeed)));
}

static const uint DIMENSION_AA = 0;
static const uint DIMENSION_LIGHT = 1;
static const uint DIMENSION_BOUNCE = 2;
static const uint DIMENSION_LIGHT_PICK = 3;
static const uint DIMENSION_TRIANGLE_LIGHT = 4;
static const uint DIMENSION_PROBE_JITTER_XY = 5;
static const uint DIMENSION_PROBE_JITTER_Z = 6;
static const uint DIMENSION_INDIRECT_BOUNCE = 7; // + bounceIndex, keep last

// Only the first two dimensions are used, more of them are padded. The first is just van der Corput.
float SobolBurleySample1D(uint index, uint dimensionSet, uint seed, uint shuffledIndexMask)
{
    seed ^= HashHPUint(dimensionSet);

    index = ReversedBitOwen(reversebits(index), seed ^ 0xbff95bfe);
    index &= reversebits(shuffledIndexMask);

    return SobolBurley(reversebits(index), seed ^ 0x635d5b8d);
}

float2 SobolBurleySample2D(uint index, uint dimensionSet, uint seed, uint shuffledIndexMask)
{
    // Include the dimension set in the seed, so we get decorrelated
    // sequences for different dimension sets via shuffling.
    seed ^= HashHPUint(dimensionSet);

    // Shuffle and mask. The masking is just for better
    // performance at low sample counts.
    index = ReversedBitOwen(reversebits(index), seed ^ 0xf8ade99a);
    index &= reversebits(shuffledIndexMask);

    return float2(SobolBurley(reversebits(index), seed ^ 0xe0aaaf76),
                  SobolBurley(SobolDimension1(index), seed ^ 0x94964d4e));
}

float2 DecorrelateSample2D(float2 xi, uint key)
{
    uint2 shift = uint2(HashHPUint(key), HashHPUint(key ^ 0x9e3779b9u)) >> 8;
    uint2 q = uint2(xi * 16777216.0) ^ shift;
    return float2(q) * (1.0 / 16777216.0);
}

enum SamplingPattern
{
    SobolBurley = 0,
    BlueNoisePure = 1,
    BlueNoiseFirst = 2,
};

// Performs base-4 Owen scrambling on a reversed-bit unsigned integer.
// See https://psychopath.io/post/2022_08_14_a_fast_hash_for_base_4_owen_scrambling
uint reversed_bit_owen_base4(uint n, const uint seed)
{
    n ^= n * 0x3d20adea;
    n ^= (n >> 1) & (n << 1) & 0x55555555;
    n += seed;
    n *= (seed >> 16) | 1;
    n ^= (n >> 1) & (n << 1) & 0x55555555;
    n ^= n * 0x05526c56;
    n ^= n * 0x53a22864;

    return n;
}

uint nested_uniform_scramble_base4(const uint i, const uint seed)
{
    return reversebits(reversed_bit_owen_base4(reversebits(i), seed));
}

// 2D hash recommended from "Hash Functions for GPU Rendering" JCGT Vol. 9, No. 3, 2020
// See https://www.shadertoy.com/view/4tXyWN and https://www.shadertoy.com/view/XlGcRh
// http://www.jcgt.org/published/0009/03/02/paper.pdf
uint hash_iqnt2d(const uint x, const uint y)
{
    const uint qx = 1103515245U * ((x >> 1U) ^ (y));
    const uint qy = 1103515245U * ((y >> 1U) ^ (x));
    const uint n = 1103515245U * ((qx) ^ (qy >> 3U));

    return n;
}

uint RNGPixelInit(uint2 coords, SamplingPattern pattern)
{
    uint seed = 0;

    if (pattern == SamplingPattern::SobolBurley)
    {
        // The white-noise samplers use a random per-pixel hash to generate independent sequences
        return hash_iqnt2d(coords.x, coords.y) ^ seed;
    }

    seed = hash_uint(seed);
    // The blue-noise samplers use a single sequence for all pixels, but offset the index within
    // the sequence for each pixel. We use a hierarchically shuffled 2D morton curve to determine
    // each pixel's offset along the sequence.
    //
    // Based on:
    // https://psychopath.io/post/2022_07_24_owen_scrambling_based_dithered_blue_noise_sampling.
    return nested_uniform_scramble_base4(MortonEncode(coords), seed);
}

uint RNGPixelInit1D(uint index)
{
    uint seed = hash_uint(0);
    return nested_uniform_scramble_base4(index, seed);
}

// Mask covering [0, n), so mask + 1 is the smallest power of two >= n
uint IndexMaskForCount(uint n)
{
    uint m = max(n, 1u) - 1u;
    m |= m >> 1;
    m |= m >> 2;
    m |= m >> 4;
    m |= m >> 8;
    m |= m >> 16;
    return m;
}

uint3 BlueNoiseIndexing(uint pixelIndex,
                        uint sample,
                        uint sobolIndexMask,
                        uint blueNoiseSequenceLength,
                        SamplingPattern pattern)
{
    // Each pixel gets a slice of one global sequence. Slices must be power-of-two sized
    // and aligned, otherwise they straddle Sobol blocks and lose stratification.
    if (pattern == SamplingPattern::SobolBurley)
    {
        return uint3(sample, pixelIndex, sobolIndexMask);
    }
    else if (pattern == SamplingPattern::BlueNoisePure)
    {
        uint length = IndexMaskForCount(blueNoiseSequenceLength) + 1u;
        uint globalSampleIndex = sample + (pixelIndex * length);
        return uint3(globalSampleIndex, 0, 0xffffffff);
    }
    else // SamplingPattern::BlueNoiseFirst
    {
        if (sample == 0)
        {
            return uint3(pixelIndex, 0x0cd0519f, 0xffffffff);
        }
        // sample 0 is separate, the rest form an (N - 1) sample sequence
        uint length = IndexMaskForCount(max(blueNoiseSequenceLength, 2u) - 1u) + 1u;
        uint globalSampleIndex = (sample - 1) + (pixelIndex * length);
        return uint3(globalSampleIndex, 0, 0xffffffff);
    }
}

// Random numbers of the bounce direction. Traversal is faster if the rays traced at the same time have a similar
// direction, COHERENT_RAYS is how that's done:
// 0: independent directions
// 1, 2: the same direction in a workgroup, or for all texels. Only to measure the best case, the noise is correlated
// 3, 4: the unit square is split into one cell for each sample. A workgroup, or all texels, use the same cell in a
// dispatch, and every texel has its own position in it. Only the order of the cells is shared, every texel still
// uses all of them, so the noise of neighboring texels is not correlated.
// 5: same cells as 4, but the position in the cell is the one of the shared Sobol point with its lower bits xored with
// a value for each texel. That keeps the stratification of the sequence. The values of neighboring texels are from a
// Sobol sequence as well, in the same order as BlueNoiseIndexing uses.
float2 BounceSample(uint3 indexing, uint dimension, uint texel, uint sampleIndex, uint sampleCount)
{
    float2 xi = SobolBurleySample2D(indexing.x, dimension, indexing.y, indexing.z);
    // with fewer samples the shared cells are noise that the denoiser can't tell apart from lighting
    if (COHERENT_RAYS == 0 || sampleCount < 32)
    {
        return xi;
    }

    bool workgroup = COHERENT_RAYS == 1 || COHERENT_RAYS == 3;
    uint seed = hash_uint(workgroup ? texel / 64 : ~0u);
    float2 shared = SobolBurleySample2D(sampleIndex, dimension, seed, ~0u);
    if (COHERENT_RAYS <= 2)
    {
        return shared;
    }

    // the first 4^n samples of a Sobol sequence have exactly one in each cell of a 2^n x 2^n grid
    uint cellBits = firstbithigh(max(sampleCount, 1u)) / 2;
    if (COHERENT_RAYS == 5)
    {
        float2 shift = SobolBurleySample2D(RNGPixelInit1D(texel), dimension, 0x5bd1e995, ~0u);
        uint2 bits = uint2(shared * 16777216.0) ^ (uint2(shift * 16777216.0) >> cellBits);
        return float2(bits) * (1.0 / 16777216.0);
    }

    float cells = float(1u << cellBits);
    return min((floor(shared * cells) + xi) / cells, 0.99999994);
}
