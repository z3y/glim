#pragma once

#include "light_tree.slang"
#include "sobol_burley.slang"

// Path tracing shared by lightmaps and light probes. Push needs lights, pathTree, hasPathTree, pathPrimitiveToLeaf and
// directionalCount.

// each vertex of a path has its own dimensions
static const uint PATH_DIRECTION = 0;
static const uint PATH_LIGHT_PICK = 1;
static const uint PATH_LIGHT = 2;
static const uint PATH_ROULETTE = 3;
static const uint PATH_DIMENSIONS = 4;

// paths can end early once they hit this many surfaces
static const uint PATH_ROULETTE_START = 4;

struct Path
{
    float3 P;
    float3 N;
    float3 Ng;
    ShadowTerminator terminator;

    float3 throughput;
    uint3 indexing;
    // surfaces hit so far, 0 is the texel
    uint vertex;

    float2 Sample2D(uint dimension)
    {
        return SobolBurleySample2D(indexing.x, DIMENSION_PATH + vertex * PATH_DIMENSIONS + dimension, indexing.y, indexing.z);
    }

    float Sample1D(uint dimension)
    {
        return SobolBurleySample1D(indexing.x, DIMENSION_PATH + vertex * PATH_DIMENSIONS + dimension, indexing.y, indexing.z);
    }

    // Moves to a surface, call with the albedo already in throughput
    [mutating]
    void SetSurface(Hit hit, Surface surface)
    {
        P = RayOffset(surface.P, surface.Ng);
        N = surface.N;
        Ng = surface.Ng;
        terminator = ShadowTerminator::Create(hit.primitiveID, hit.bary, surface.Ng, hit.frontFace, surface.shadowTerminator);
    }
};

// What a path collects. The direct part is only from vertex 0, so light probes don't have one.
struct PathLight
{
    // emission and sky at the end of the first ray, it arrives from the same direction as the indirect light
    float3 emission;
    float3 indirect;
    float3 direction;

    // sampled lights, with their directional part
    float3 direct;
    float3 dominantDirection;
    SHProbeL2 sh;

    static PathLight zero()
    {
        PathLight light;
        light.emission = 0.0;
        light.indirect = 0.0;
        light.direction = 0.0;
        light.direct = 0.0;
        light.dominantDirection = 0.0;
        light.sh = SHProbeL2::zero();
        return light;
    }

    // color doesn't have the cosine
    [mutating]
    void AddSampled(Path path, float3 color, float3 L)
    {
        float3 current = color * saturate(dot(L, path.N));
        if (!all(isfinite(current)))
        {
            return;
        }
        if (path.vertex > 0)
        {
            indirect += current;
            return;
        }
        direct += current;
        dominantDirection += L * Luminance(current);
        AccumulateL1LightmapDirect(sh, color, L, path.N);
    }

    [mutating]
    void AddHit(Path path, float3 color)
    {
        if (path.vertex > 0)
        {
            indirect += path.throughput * color;
        }
        else
        {
            emission += path.throughput * color;
        }
    }
};

float PathBsdfPdf(Path path, float3 direction)
{
    return saturate(dot(path.N, direction)) / float.getPi();
}

// Light of all directional lights and one from the light tree, which has the emissive triangles and all other lights
void PathSampleLights(Path path, inout PathLight light)
{
    float2 xiLight = path.Sample2D(PATH_LIGHT);

    // these reach everything, there is nothing the tree could decide by
    for (uint lightIndex = 0; lightIndex < Push.directionalCount; lightIndex++)
    {
        Light directional = LoadLight(Push.lights, lightIndex);
        if (path.vertex == 0 && directional.Mixed())
        {
            continue;
        }
        float3 L;
        float2 xi = DecorrelateSample2D(xiLight, lightIndex);
        float3 current = ShadeLightDirect(directional, path.P, path.N, xi, path.throughput, L, false, path.terminator);
        light.AddSampled(path, current, L);
    }

    if (Push.hasPathTree == 0)
    {
        return;
    }

    uint id;
    float selectionPmf;
    if (!LightTreeSample(Push.pathTree, path.P, path.N, true, path.Sample1D(PATH_LIGHT_PICK), id, selectionPmf))
    {
        return;
    }

    // own key, light indices never reach ~0u
    float2 xi = DecorrelateSample2D(xiLight, ~0u);
    float3 L;
    float3 current;
    if ((id & LIGHT_TREE_LIGHT_BIT) != 0)
    {
        // rays can't hit these, so there is no MIS
        Light picked = LoadLight(Push.lights, id & ~LIGHT_TREE_LIGHT_BIT);
        if (path.vertex == 0 && picked.Mixed())
        {
            // direct light of these isn't baked
            return;
        }
        current = ShadeLightDirect(picked, path.P, path.N, xi, path.throughput / selectionPmf, L, false, path.terminator);
    }
    else
    {
        float pdf;
        current = ShadeTriangleLight(id, path.P, path.N, path.Ng, xi, path.throughput, selectionPmf, pdf, L, false, path.terminator);
        current *= MISWeight(pdf, PathBsdfPdf(path, L));
    }
    light.AddSampled(path, current, L);
}

// Adds the light that arrives at the current surface, then continues to the next one. Returns false if the path ended.
// The last surface is vertex maxVertices, its ray only looks for emission and sky.
bool PathStep(inout Path path, uint maxVertices, inout PathLight light)
{
    PathSampleLights(path, light);

    Ray ray;
    ray.P = path.P;
    ray.D = RandomDirectionInHemisphereCosine(path.N, path.Sample2D(PATH_DIRECTION));
    ray.tMin = 0;
    ray.tMax = RAY_MAX;
    if (path.vertex == 0)
    {
        light.direction = ray.D;
    }

    if (!IsAboveSurface(ray.D, path.Ng))
    {
        return false;
    }

    Hit hit;
    if (!TraceRay(ray, hit))
    {
        light.AddHit(path, SampleSkybox(ray.D));
        return false;
    }

    Surface surface = Surface::Get(hit.primitiveID, hit.bary, hit.frontFace);
    if (!hit.frontFace && !surface.backfaceGI)
    {
        return false;
    }

    if (surface.emissive)
    {
        float3 emission = SampleSurfaceEmission(surface);
        if (any(emission > 0.0))
        {
            float weight = 1.0;
            if (EMISSIVE_TRIANGLES_COUNT > 0)
            {
                float selectionPmf = LightTreePmf(Push.pathTree, Push.pathPrimitiveToLeaf, hit.primitiveID, path.P, path.N, true);
                if (selectionPmf > 0.0)
                {
                    float lightPdf = selectionPmf * TriangleLightPdf(hit.primitiveID, path.P, path.N, surface.P, false);
                    weight = MISWeight(PathBsdfPdf(path, ray.D), lightPdf);
                }
            }
            light.AddHit(path, emission * weight);
        }
    }

    if (path.vertex >= maxVertices)
    {
        return false;
    }

    path.throughput *= SampleAlbedo(surface.coords, surface.lightmapGroup).rgb;
    if (hit.t < AO_RANGE)
    {
        path.throughput *= 1.0 - AO_INTENSITY;
    }

    float survival = max(path.throughput.r, max(path.throughput.g, path.throughput.b));
    if (!(survival > 0.0))
    {
        return false;
    }

    path.vertex++;
    if (path.vertex >= PATH_ROULETTE_START && survival < 1.0)
    {
        if (path.Sample1D(PATH_ROULETTE) >= survival)
        {
            return false;
        }
        path.throughput /= survival;
    }

    path.SetSurface(hit, surface);
    return true;
}
