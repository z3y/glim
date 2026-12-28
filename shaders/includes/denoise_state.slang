#pragma once

#include "constants.slang"

// What the denoiser keeps for each texel in addition to the lightmap, which has the samples of the current term.
// Everything is stored as half floats. All values of a texel are next to each other, so an odd number of them never
// shares a uint with another texel.
enum DenoiseValue : uint
{
    // sum of the first half of the samples, of all bounces together
    FirstHalf = 0,
    // light that the next bounce starts from
    BounceInput = 1,
    // the lightmap before the current bounce
    PreviousBounces = 2,
    // denoised light of all finished terms
    Result = 3,
    // one or two more with the denoised directional part
    Directional = 4,
};

// f32tof16 needs the shaderFloat16 and shaderInt16 features, these don't
uint PackHalf2(float2 value)
{
    return spirv_asm {
        result:$$uint = OpExtInst glsl450 PackHalf2x16 $value
    };
}

float2 UnpackHalf2(uint packed)
{
    return spirv_asm {
        result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $packed
    };
}

// Directional values of a texel, stored one after another for all texels
uint DirectionalCount()
{
    if (LIGHTMAP_MODE == LightmapMode::CombinedSH)
    {
        return 2;
    }
    return LIGHTMAP_MODE == LightmapMode::DominantDirection ? 1 : 0;
}

// uints for each texel, must match denoiser.rs
uint DenoiseStateStride()
{
    return (uint(DenoiseValue::Directional) + DirectionalCount()) * 3 + 1 >> 1;
}

float3 LoadState(uint *state, uint texel, uint value)
{
    uint offset = texel * DenoiseStateStride() + (value * 3 >> 1);
    float2 first = UnpackHalf2(state[offset]);
    float2 second = UnpackHalf2(state[offset + 1]);
    return (value & 1) == 0 ? float3(first, second.x) : float3(first.y, second);
}

void StoreState(uint *state, uint texel, uint value, float3 color)
{
    color = clamp(color, -65504.0, 65504.0);
    uint offset = texel * DenoiseStateStride() + (value * 3 >> 1);
    if ((value & 1) == 0)
    {
        state[offset] = PackHalf2(color.xy);
        state[offset + 1] = (state[offset + 1] & 0xFFFF0000u) | (PackHalf2(float2(color.z, 0.0)) & 0xFFFFu);
    }
    else
    {
        state[offset] = (state[offset] & 0xFFFFu) | (PackHalf2(float2(color.x, 0.0)) << 16);
        state[offset + 1] = PackHalf2(color.yz);
    }
}

void AddState(uint *state, uint texel, uint value, float3 color)
{
    StoreState(state, texel, value, LoadState(state, texel, value) + color);
}

float3 LoadTexel(float *texels, uint index)
{
    return float3(texels[index * 3 + 0], texels[index * 3 + 1], texels[index * 3 + 2]);
}

void StoreTexel(float *texels, uint index, float3 value)
{
    texels[index * 3 + 0] = value.x;
    texels[index * 3 + 1] = value.y;
    texels[index * 3 + 2] = value.z;
}
