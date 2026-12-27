#pragma once

#include "util.slang"

struct LightmapInfo
{
    uint2 resolution;
    uint compactionOffset;
    uint pad;
};

uint GetCompactedIndex(uint2 coords, uint lightmapGroup, bool frontFace, bool flipY = true)
{
    LightmapInfo info = loadAligned<16>(Push.lightmapsInfo + lightmapGroup + (frontFace ? 0 : LIGHTMAP_GROUP_COUNT));

    if (info.compactionOffset == uint::maxValue)
    {
        return uint::maxValue;
    }

    if (flipY)
    {
        coords.y = info.resolution.y - 1 - coords.y;
    }

    // texels are compacted in Morton order, see VisibilityTexel::cell in raster.rs
    uint index = MortonEncode(coords);

    uint word = index >> 5;
    uint bit = index & 31;

    uint2 *compaction = Push.compaction;
    uint2 entry = LoadUInt2(compaction, info.compactionOffset + word);

    if ((entry.x & (1u << bit)) == 0)
    {
        return uint::maxValue;
    }

    uint rank = countbits(entry.x & ((1u << bit) - 1));
    return entry.y + rank;
}
