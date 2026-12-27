float2 OctahedronWrap(float2 v)
{
    return (1.0 - abs(v.yx)) * select(v.xy >= 0.0, 1.0, -1.0);
}

float3 DecodeNormalOctahedron(float2 e)
{
    float3 v = float3(e.xy, 1.0 - abs(e.x) - abs(e.y));

    if (v.z < 0.0)
    {
        v.xy = OctahedronWrap(v.xy);
    }

    return normalize(v);
}

struct Vertex
{
    float3 position;
    uint flags;
    float2 normalOctahedron;
    float2 uv;

    static const uint BACKFACE_GI_BIT = 1 << 0;
    static const uint EMISSIVE_BIT = 1 << 1;
    static const uint FIX_SEAMS_BIT = 1 << 2;
    static const uint SHADOW_TERMINATOR_BIT = 1 << 3;

    float3 DecodeNormal()
    {
        return DecodeNormalOctahedron(this.normalOctahedron);
    }

    uint GetByte(uint index)
    {
        return (this.flags >> (index * 8u)) & 0xFFu;
    }

    uint LightmapGroup()
    {
        return GetByte(0u);
    }

    uint Resolution()
    {
        return 1u << GetByte(1u);
    }

    uint GetFlags()
    {
        return GetByte(2u);
    }

    bool BackfaceGI()
    {
        return (GetFlags() & BACKFACE_GI_BIT) != 0u;
    }

    bool Emissive()
    {
        return (GetFlags() & EMISSIVE_BIT) != 0u;
    }

    bool FixSeams()
    {
        return (GetFlags() & FIX_SEAMS_BIT) != 0u;
    }

    bool ShadowTerminator()
    {
        return (GetFlags() & SHADOW_TERMINATOR_BIT) != 0u;
    }
};

// Pointers only have the alignment of their components without this. All buffers with float4 data start at an
// aligned address, and loads that aren't marked as aligned can be split into one for each component.
float4 LoadFloat4(float4 *data, uint index)
{
    return loadAligned<16>(data + index);
}

Vertex LoadVertex(uint index)
{
    // two loads instead of one for each member
    float4 *data = (float4 *)Push.rt.vertices;
    float4 a = LoadFloat4(data, index * 2 + 0);
    float4 b = LoadFloat4(data, index * 2 + 1);

    Vertex v;
    v.position = a.xyz;
    v.flags = asuint(a.w);
    v.normalOctahedron = b.xy;
    v.uv = b.zw;
    return v;
}

Vertex[3] TriangleVertices(uint primitiveID)
{
    uint *indices = Push.rt.indices;

    uint i0 = indices[primitiveID * 3 + 0];
    uint i1 = indices[primitiveID * 3 + 1];
    uint i2 = indices[primitiveID * 3 + 2];

    return { LoadVertex(i0), LoadVertex(i1), LoadVertex(i2) };
}

struct Surface
{
    float3 P;
    float3 Ng;
    float3 N;
    // float2 uv;

    uint lightmapGroup;
    bool backfaceGI;
    bool emissive;
    bool shadowTerminator;
    // per renderer emission scale, use SampleSurfaceEmission
    float emissionMultiplier;
    uint resolution;

    uint2 coords;

    static Surface Get(uint primitiveID, float2 bary, bool frontFace = true)
    {
        return Get(TriangleVertices(primitiveID), primitiveID, bary, frontFace);
    }

    // vertices of primitiveID if they were already loaded
    static Surface Get(Vertex vertices[3], uint primitiveID, float2 bary, bool frontFace = true)
    {
        float u = bary.x;
        float v = bary.y;
        float w = 1.0 - u - v;

        Vertex v0 = vertices[0];
        Vertex v1 = vertices[1];
        Vertex v2 = vertices[2];

        float3 p0 = v0.position;
        float3 p1 = v1.position;
        float3 p2 = v2.position;

        float3 n0 = v0.DecodeNormal();
        float3 n1 = v1.DecodeNormal();
        float3 n2 = v2.DecodeNormal();

        float2 uv0 = v0.uv;
        float2 uv1 = v1.uv;
        float2 uv2 = v2.uv;

        float3 P = p0 * w + p1 * u + p2 * v;
        float3 Ng = normalize(cross(p1 - p0, p2 - p0));
        float3 N = normalize(n0 * w + n1 * u + n2 * v);

        float2 uv = uv0 * w + uv1 * u + uv2 * v;

        if (!frontFace)
        {
            N = -N;
            Ng = -Ng;
        }

        Surface surface;
        surface.P = P;
        surface.Ng = Ng;
        surface.N = N;
        // surface.uv = uv;
        surface.lightmapGroup = v0.LightmapGroup();
        surface.backfaceGI = v0.BackfaceGI();
        surface.emissive = v0.Emissive();
        surface.shadowTerminator = v0.ShadowTerminator();
        // stored in the free z of the third main uv entry, see mesh.rs
        surface.emissionMultiplier = surface.emissive ? LoadFloat4(Push.rt.mainUVs, primitiveID * 3 + 2).z : 0.0;
        surface.resolution = v0.Resolution();
        surface.coords = clamp(int2(floor(uv * surface.resolution)), 0, int2(surface.resolution) - 1);
        return surface;
    };
};
