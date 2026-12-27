// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-FileCopyrightText: 2026 z3y
// SPDX-License-Identifier: Apache-2.0
//
// Adapted code from Blender Foundation

#pragma once

// [0.0, 1.0)
float UintToFloatExclusive(const uint x)
{
    return (float)x * (1.0f / 4294967808.0f);
}

// [0.0, 1.0]
float UintToFloatInclusive(const uint x)
{
    return (float)x * (1.0f / (float)0xFFFFFFFFu);
}

uint CountLeadingZeros(uint x)
{
    return 31 - firstbithigh(x);
}

uint NextPowerOfTwo(const uint x)
{
    return x == 0 ? 1 : 1 << (32 - CountLeadingZeros(x));
}

// https://github.com/skeeto/hash-prospector
uint HashHPUint(uint i)
{
    i ^= i >> 16u;
    i *= 0x21f0aaad;
    i ^= i >> 15u;
    i *= 0xd35a2d97;
    i ^= i >> 15u;
    return i ^ 0xe6fe3beb;
}

uint3 HashPcg3d(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> 16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

#define rot(x, k) (((x) << (k)) | ((x) >> (32 - (k))))

#define final(a, b, c)   \
    {                    \
        c ^= b;          \
        c -= rot(b, 14); \
        a ^= c;          \
        a -= rot(c, 11); \
        b ^= a;          \
        b -= rot(a, 25); \
        c ^= b;          \
        c -= rot(b, 16); \
        a ^= c;          \
        a -= rot(c, 4);  \
        b ^= a;          \
        b -= rot(a, 14); \
        c ^= b;          \
        c -= rot(b, 24); \
    }

// Plain pointer loads are only marked as 4 byte aligned, see LoadFloat4
uint2 LoadUInt2(uint2 *data, uint index)
{
    return loadAligned<8>(data + index);
}

uint hash_uint(const uint kx)
{
    uint a;
    uint b;
    uint c;
    a = b = c = 0xdeadbeef + (1 << 2) + 13;

    a += kx;
    final(a, b, c);

    return c;
}

uint hash_uint2(const uint kx, const uint ky)
{
    uint a;
    uint b;
    uint c;
    a = b = c = 0xdeadbeef + (2 << 2) + 13;

    b += ky;
    a += kx;
    final(a, b, c);

    return c;
}

uint hash_uint3(const uint kx, const uint ky, const uint kz)
{
    uint a;
    uint b;
    uint c;
    a = b = c = 0xdeadbeef + (3 << 2) + 13;

    c += kz;
    b += ky;
    a += kx;
    final(a, b, c);

    return c;
}

#undef final
#undef rot

float uint_to_float_incl(const uint n)
{
    return (float)n * (1.0f / (float)0xFFFFFFFFu);
}

float hash_uint2_to_float(const uint kx, const uint ky)
{
    return uint_to_float_incl(hash_uint2(kx, ky));
}

float hash_float2_to_float(const float2 k)
{
    return hash_uint2_to_float(asuint(k.x), asuint(k.y));
}

float hash_uint3_to_float(const uint kx, const uint ky, const uint kz)
{
    return uint_to_float_incl(hash_uint3(kx, ky, kz));
}

float hash_float3_to_float(const float3 k)
{
    return hash_uint3_to_float(asuint(k.x), asuint(k.y), asuint(k.z));
}

float2 hash_float2_to_float2(const float2 k)
{
    return float2(hash_float2_to_float(k), hash_float3_to_float(float3(k.x, k.y, 1.0)));
}

uint InterleaveWithZero(uint x)
{
    x &= 0x0000ffff;
    x = (x ^ (x << 8)) & 0x00ff00ff;
    x = (x ^ (x << 4)) & 0x0f0f0f0f;
    x = (x ^ (x << 2)) & 0x33333333;
    x = (x ^ (x << 1)) & 0x55555555;
    return x;
}

uint DeinterleaveWithZero(uint x)
{
    x &= 0x55555555;
    x = (x ^ (x >> 1)) & 0x33333333;
    x = (x ^ (x >> 2)) & 0x0f0f0f0f;
    x = (x ^ (x >> 4)) & 0x00ff00ff;
    x = (x ^ (x >> 8)) & 0x0000ffff;
    return x;
}

uint MortonEncode(uint2 coord)
{
    return InterleaveWithZero(coord.x) | (InterleaveWithZero(coord.y) << 1);
}

uint2 MortonDecode(uint index)
{
    return uint2(DeinterleaveWithZero(index), DeinterleaveWithZero(index >> 1));
}
