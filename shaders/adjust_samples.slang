#include "includes/bindings.slang"
#include "includes/core.slang"
#include "includes/sobol_burley.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    RayTracingData rt;

    float4 *visibility;
    uint compactedCount;
    LeakDetection leakDetection;
    uint start;
}

// must match bindings.rs
enum LeakDetection : uint
{
    Off = 0,
    BlockCompression = 1,
    Bilinear = 2,
};

static const uint INSIDE_RAYS = 32;
// A texel right behind the outer corner of two one sided walls only sees them in a quarter of the directions
static const uint INSIDE_MIN_BACKFACES = 5;
// distance to continue after a wall, in texels
static const float EXIT_OFFSET = 0.02;
// surfaces to follow in one direction
static const uint MAX_HITS = 4;

static const uint SEARCH_DIRECTIONS = 12;
static const float2 Directions[8] = {
    float2(1, 0),
    float2(-1, 0),
    float2(0, 1),
    float2(0, -1),
    float2(1, 1),
    float2(-1, -1),
    float2(1, -1),
    float2(-1, 1),
};

// Point on the plane of the triangle, bary can be outside of it
struct SamplePlane
{
    float3 p0;
    float3 edge1;
    float3 edge2;
    float3 Ng; // already flipped for back faces
    bool frontFace;

    float3 Position(float2 bary)
    {
        return RayOffset(p0 + edge1 * bary.x + edge2 * bary.y, Ng);
    }

    // World space offset for a change of the barycentrics
    float3 Offset(float2 baryStep)
    {
        return edge1 * baryStep.x + edge2 * baryStep.y;
    }

    // False for surfaces that don't count for leaks: double sided GI, and the neighbors of the triangle on a flat surface
    bool IsObstacle(Hit hit)
    {
        Surface surface = Surface::Get(hit.primitiveID, hit.bary, true);
        float3 frontNg = frontFace ? Ng : -Ng;
        return !surface.backfaceGI && dot(surface.Ng, frontNg) <= 0.999;
    }

    bool IsBlocked(float3 from, float3 to)
    {
        float3 d = to - from;
        float distance = length(d);
        if (!(distance > 0.0))
        {
            return false;
        }

        Ray ray;
        ray.P = from;
        ray.D = d / distance;
        ray.tMin = 0;
        ray.tMax = distance;
        Hit hit;
        return TraceRayAlphaTested(ray, hit) && IsObstacle(hit);
    }

    // Follows a ray through the objects it enters. True if it leaves one through a back face that it never entered, so it
    // started inside of it or behind a wall. nearest is the distance to the first surface.
    bool StartsBehindBackface(float3 position, float3 direction, float rayLength, float stepOffset, out float nearest)
    {
        nearest = float ::maxValue;

        Ray ray;
        ray.D = direction;
        ray.tMin = 0;

        int entered = 0;
        float travel = 0.0;
        [loop]
        for (uint i = 0; i < MAX_HITS && travel < rayLength; i++)
        {
            ray.P = position + direction * travel;
            ray.tMax = rayLength - travel;
            Hit hit;
            if (!TraceRayAlphaTested(ray, hit))
            {
                break;
            }

            travel += hit.t;
            if (IsObstacle(hit))
            {
                nearest = min(nearest, travel);
                entered += hit.frontFace ? 1 : -1;
                if (entered < 0)
                {
                    return true;
                }
            }
            travel += stepOffset;
        }
        return false;
    }

    // Number of rays over the hemisphere that start behind a back face, high inside closed geometry or behind a wall
    uint CountBackfaces(float3 position, float rayLength)
    {
        float3 tangent = normalize(edge1);
        float3 bitangent = cross(Ng, tangent);

        uint count = 0;
        [loop]
        for (uint i = 0; i < INSIDE_RAYS; i++)
        {
            // Fibonacci spiral
            float z = (float(i) + 0.5) / float(INSIDE_RAYS);
            float phi = float(i) * 2.39996323;
            float r = sqrt(1.0 - z * z);
            float3 direction = tangent * (cos(phi) * r) + bitangent * (sin(phi) * r) + Ng * z;

            float nearest;
            if (StartsBehindBackface(position, direction, rayLength, rayLength * 0.001, nearest))
            {
                count++;
            }
        }
        return count;
    }
};

// Largest part of the step that stays inside the triangle, up to 1
float MaxInsideTravel(float2 bary, float2 step)
{
    float s = 1.0;
    if (step.x < 0.0)
        s = min(s, -bary.x / step.x); // b.x > 0
    if (step.y < 0.0)
        s = min(s, -bary.y / step.y); // b.y > 0
    float sum = step.x + step.y;
    if (sum > 0.0)
        s = min(s, (1.0 - bary.x - bary.y) / sum); // b.x + b.y < 1
    return max(s, 0.0);
}

float TriangleEdgeDistance(float2 bary, uint edge)
{
    if (edge == 0)
        return bary.x;
    if (edge == 1)
        return bary.y;
    return 1.0 - bary.x - bary.y;
}

// Clips a cell with the triangle (Sutherland-Hodgman), all in barycentrics.
// center is the centroid of the covered part, false if the triangle doesn't cover the cell.
bool ClipCell(float2 cellMin, float2 stepU, float2 stepV, out float2 center)
{
    float2 polygon[8];
    polygon[0] = cellMin;
    polygon[1] = cellMin + stepU;
    polygon[2] = cellMin + stepU + stepV;
    polygon[3] = cellMin + stepV;
    uint count = 4;

    [loop]
    for (uint edge = 0; edge < 3; edge++)
    {
        float2 clipped[8];
        uint clippedCount = 0;
        [loop]
        for (uint i = 0; i < count; i++)
        {
            float2 a = polygon[i];
            float2 b = polygon[i + 1 < count ? i + 1 : 0];
            float da = TriangleEdgeDistance(a, edge);
            float db = TriangleEdgeDistance(b, edge);
            if (da >= 0.0 && clippedCount < 8)
            {
                clipped[clippedCount++] = a;
            }
            if ((da >= 0.0) != (db >= 0.0) && clippedCount < 8)
            {
                clipped[clippedCount++] = a + (b - a) * (da / (da - db));
            }
        }
        polygon = clipped;
        count = clippedCount;
    }

    center = 0.0;
    float area = 0.0;
    for (uint i = 1; i + 1 < count; i++)
    {
        float2 a = polygon[i] - polygon[0];
        float2 b = polygon[i + 1] - polygon[0];
        float weight = abs(a.x * b.y - a.y * b.x) * 0.5;
        area += weight;
        center += (a + b) / 3.0 * weight;
    }

    // smaller pieces are almost never hit by a random position
    float cellArea = abs(stepU.x * stepV.y - stepU.y * stepV.x);
    if (count < 3 || !(area > cellArea * 0.001))
    {
        return false;
    }
    center = polygon[0] + center / area;
    return true;
}

// Cells that samples can start from: covered by the triangle, and with nothing between them and bary.
// A solid object can only be entered through its surface, so this also skips everything inside of it, and all cells
// stay on the same side of a thin wall.
uint FindUsableCells(SamplePlane plane, TexelSpace space, float2 bary, bool moved, bool testGeometry)
{
    float2 texel = space.Texel(bary);
    float2 gridMin = bary + space.BaryStep(SampleGridMin(texel, moved) - texel);
    float cellSize = 1.0 / float(SAMPLE_GRID);
    float2 stepU = space.BaryStep(float2(cellSize, 0.0));
    float2 stepV = space.BaryStep(float2(0.0, cellSize));

    float2 gridU = stepU * float(SAMPLE_GRID);
    float2 gridV = stepV * float(SAMPLE_GRID);
    bool covered = moved || (IsInsideTriangle(gridMin) && IsInsideTriangle(gridMin + gridU) &&
                             IsInsideTriangle(gridMin + gridV) && IsInsideTriangle(gridMin + gridU + gridV));
    if (covered && !testGeometry)
    {
        return SAMPLE_ALL_CELLS;
    }

    float3 start = plane.Position(bary);
    uint cells = 0;
    [loop]
    for (uint cell = 0; cell < SAMPLE_CELLS; cell++)
    {
        float2 cellMin = gridMin + stepU * float(cell % SAMPLE_GRID) + stepV * float(cell / SAMPLE_GRID);
        float2 center = cellMin + (stepU + stepV) * 0.5;
        if (!covered && !ClipCell(cellMin, stepU, stepV, center))
        {
            continue;
        }

        if (testGeometry)
        {
            float3 position = plane.Position(center);
            bool blocked = plane.IsBlocked(start, position);
            // a straight wall that cuts the cell without its center always separates one of the corners
            for (uint corner = 0; corner < 4 && !blocked; corner++)
            {
                float2 toCorner = cellMin + stepU * float(corner & 1) + stepV * float(corner >> 1) - center;
                if (!moved)
                {
                    // surfaces next to the triangle are not in the way
                    toCorner *= MaxInsideTravel(center, toCorner);
                }
                blocked = plane.IsBlocked(position, plane.Position(center + toCorner));
            }
            if (blocked)
            {
                continue;
            }
        }

        cells |= 1u << cell;
    }
    return cells;
}

// One direction along the plane to look for geometry and a way out of it, in texels
struct SearchDirection
{
    float2 direction; // the longest component is 1
    float distance;

    // The search area has everything that can still be visible through the filtering or compression of this texel.
    // Bilinear filtering reads it until half a texel away, and the other end of a 4x4 block is up to 3 texels further.
    // It isn't aligned to the blocks, so the edge of the moved texels follows the shape of the object.
    // The last 4 directions go to its corners. If a convex object doesn't cover all of the area, at least one of the
    // corners is outside of it, so these always find a way out.
    static SearchDirection Get(uint index, float2 texel, LeakDetection mode)
    {
        float border = mode == LeakDetection::BlockCompression ? 3.5 : 0.5;
        float2 texelMin = floor(texel);
        float2 toMin = texelMin - border - texel;
        float2 toMax = texelMin + 1.0 + border - texel;

        SearchDirection search;
        if (index < 8)
        {
            search.direction = Directions[index];
            float2 limit = select(search.direction > 0.0, toMax, -toMin);
            search.distance = min(search.direction.x != 0.0 ? limit.x : float ::maxValue,
                                  search.direction.y != 0.0 ? limit.y : float ::maxValue);
        }
        else
        {
            float2 corner = float2((index & 1) != 0 ? toMax.x : toMin.x, (index & 2) != 0 ? toMax.y : toMin.y);
            search.distance = max(abs(corner.x), abs(corner.y));
            search.direction = corner / search.distance;
        }
        return search;
    }
};

// Follows the plane in each search direction to the closest point that isn't inside geometry, through several overlapping
// objects if needed. Returns false if there is none.
bool FindExit(SamplePlane plane, TexelSpace space, LeakDetection mode, float insideRayLength, uint backfaces, inout float2 bary)
{
    float2 texel = space.Texel(bary);
    float2 startBary = bary;
    float closest = float ::maxValue;
    // the position with less back faces than the start if all of them still see too many
    uint fewestBackfaces = backfaces;
    float2 fallbackBary = bary;

    [loop]
    for (uint i = 0; i < SEARCH_DIRECTIONS; i++)
    {
        SearchDirection search = SearchDirection::Get(i, texel, mode);
        float2 baryStep = space.BaryStep(search.direction);
        float3 offset = plane.Offset(baryStep);
        float worldPerTexel = length(offset);

        Ray ray;
        ray.D = offset / worldPerTexel;
        ray.tMin = 0;

        float travel = 0.0;
        [loop]
        for (uint j = 0; j < MAX_HITS; j++)
        {
            ray.P = plane.Position(startBary + baryStep * travel);
            ray.tMax = (search.distance - travel) * worldPerTexel;
            Hit hit;
            if (!TraceRayAlphaTested(ray, hit))
            {
                break;
            }

            travel += hit.t / worldPerTexel + EXIT_OFFSET;
            if (travel > search.distance || travel * worldPerTexel >= closest)
            {
                break;
            }
            if (hit.frontFace || !plane.IsObstacle(hit))
            {
                continue;
            }

            float2 exitBary = startBary + baryStep * travel;
            uint count = plane.CountBackfaces(plane.Position(exitBary), insideRayLength);
            if (count < INSIDE_MIN_BACKFACES)
            {
                closest = travel * worldPerTexel;
                bary = exitBary;
                break;
            }
            if (count < fewestBackfaces)
            {
                fewestBackfaces = count;
                fallbackBary = exitBary;
            }
        }
    }

    if (closest < float ::maxValue)
    {
        return true;
    }
    bary = fallbackBary;
    return fewestBackfaces < backfaces;
}

// Runs once before the bake. Finds the parts of the texel that samples can start from and moves samples that are
// inside geometry, see sample_mask.slang for the result.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = Push.start + threadID.x;

    if (index >= Push.compactedCount)
    {
        return;
    }

    float4 visibility = LoadFloat4(Push.visibility, index);
    float2 bary = visibility.xy;
    uint primitiveID = asuint(visibility.z);

    Vertex v[3] = TriangleVertices(primitiveID);
    TexelSpace space = TexelSpace::Create(v);

    // without an area in the lightmap there are no directions to trace
    if (space.invDet == 0.0)
    {
        visibility.w = asfloat(0u);
        Push.visibility[index] = visibility;
        return;
    }

    bool frontFace = index < BACKFACE_TEXEL_START;
    SamplePlane plane;
    plane.p0 = v[0].position;
    plane.edge1 = v[1].position - v[0].position;
    plane.edge2 = v[2].position - v[0].position;
    plane.Ng = Surface::Get(v, primitiveID, bary, frontFace).Ng;
    plane.frontFace = frontFace;

    bool moved = false;
    bool testGeometry = false;
    if (Push.leakDetection != LeakDetection::Off)
    {
        float2 texel = space.Texel(bary);
        bool backface = false;
        float longestRay = 0.0;

        float3 position = plane.Position(bary);
        [loop]
        for (uint i = 0; i < SEARCH_DIRECTIONS; i++)
        {
            SearchDirection search = SearchDirection::Get(i, texel, Push.leakDetection);
            float3 offset = plane.Offset(space.BaryStep(search.direction));
            float worldPerTexel = length(offset);
            float rayLength = search.distance * worldPerTexel;
            longestRay = max(longestRay, rayLength);

            float nearest;
            if (plane.StartsBehindBackface(position, offset / worldPerTexel, rayLength, EXIT_OFFSET * worldPerTexel, nearest))
            {
                backface = true;
            }
            testGeometry = testGeometry || nearest <= worldPerTexel;
        }

        if (backface)
        {
            // longer, so a wall at the end of the search distance still covers most of the directions behind it
            float insideRayLength = longestRay * 4.0;
            uint backfaces = plane.CountBackfaces(position, insideRayLength);
            if (backfaces >= INSIDE_MIN_BACKFACES && FindExit(plane, space, Push.leakDetection, insideRayLength, backfaces, bary))
            {
                // it can still be in the same texel, then the part of it outside the wall is used
                moved = !IsInsideTriangle(bary) || any(floor(space.Texel(bary)) != floor(texel));
                testGeometry = true;
            }
        }
    }

    uint flags = FindUsableCells(plane, space, bary, moved, testGeometry);
    if (moved)
    {
        flags |= SAMPLE_MOVED_BIT;
    }

    visibility.xy = bary;
    visibility.w = asfloat(flags);
    Push.visibility[index] = visibility;
}
