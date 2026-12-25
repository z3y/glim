using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Glim
{
    // Conservative rasterization without touching the material's shader.
    //
    // Every triangle is replaced by its exact conservative footprint in lightmap texel space: the triangle
    // grown by a half-texel square (Minkowski sum), i.e. the convex hull of each vertex ± (0.5, 0.5).
    // Rasterizing that polygon with regular point sampling hits every texel whose square overlaps the
    // triangle, which is what hardware conservative rasterization does, and nothing more (at most 0.5 texel
    // in x/y). All vertex attributes are linearly extrapolated with the hull vertices' barycentrics, so the
    // unmodified META shader sees the surface continuing past the original edges.
    //
    // Expanded meshes depend on the source mesh, the renderer's lightmap scale and the atlas resolution.
    // One cache is shared by the albedo and emission atlases of a group so each mesh is only built once.
    public class ConservativeMeshCache : IDisposable
    {
        const string DLL = "glim";

        [DllImport(DLL)]
        [return: MarshalAs(UnmanagedType.U1)]
        private static extern unsafe bool conservative_meshes_expand(ExpandMesh* meshes, uint meshCount);

        // Mirrored in src/conservative_mesh.rs. Pointers of missing attributes are null.
        [StructLayout(LayoutKind.Sequential)]
        unsafe struct ExpandMesh
        {
            public int* indices;
            public Vector2* lightmapUV;
            public Vector3* positions;
            public Vector3* normals;
            public Vector4* tangents;
            public Color* colors;
            public Vector4* uvs;

            public int* outIndices;
            public Vector3* outPositions;
            public Vector3* outNormals;
            public Vector4* outTangents;
            public Color* outColors;
            public Vector4* outUvs;

            public uint vertexCount;
            public uint triangleCount;
            public uint uvChannelCount;
            public Vector2 scale;
        }

        // Fixed output size per triangle, has to match src/conservative_mesh.rs.
        // A triangle ⊕ square footprint has at most 3 + 4 = 7 sides; one spare slot for float noise.
        const int MaxHullVertices = 8;
        const int MaxHullIndices = (MaxHullVertices - 2) * 3;
        const int MaxUVChannels = 8;

        readonly int _resolution;
        readonly Dictionary<(Mesh, Vector2), Mesh> _meshes = new();

        public ConservativeMeshCache(int resolution)
        {
            _resolution = resolution;
        }

        static Vector2 ScaleKey(Vector4 lightmapST)
        {
            return new Vector2(Mathf.Abs(lightmapST.x), Mathf.Abs(lightmapST.y));
        }

        public Mesh Get(Mesh src, Vector4 lightmapST)
        {
            var key = (src, ScaleKey(lightmapST));
            if (!_meshes.TryGetValue(key, out var mesh))
            {
                Build(new List<(Mesh, Vector4)> { (src, lightmapST) });
                _meshes.TryGetValue(key, out mesh);
            }
            return mesh; // null for meshes that can't be expanded
        }

        // Builds all missing expanded meshes at once: source data is read once per mesh, then all
        // triangles are expanded in parallel by the native library.
        public unsafe void Build(IReadOnlyList<(Mesh mesh, Vector4 lightmapST)> requests)
        {
            var keys = new List<(Mesh, Vector2)>();
            var seen = new HashSet<(Mesh, Vector2)>();
            foreach (var (mesh, st) in requests)
            {
                if (!mesh) continue;
                var key = (mesh, ScaleKey(st));
                if (_meshes.ContainsKey(key) || !seen.Add(key)) continue;
                keys.Add(key);
            }

            if (keys.Count == 0)
            {
                return;
            }

            var sources = new Dictionary<Mesh, SourceData>();
            var outputs = new OutputData[keys.Count];
            var expandMeshes = new List<ExpandMesh>(keys.Count);

            try
            {
                for (int i = 0; i < keys.Count; i++)
                {
                    var (mesh, scale) = keys[i];

                    if (!sources.TryGetValue(mesh, out var source))
                    {
                        source = SourceData.Read(mesh);
                        sources[mesh] = source;
                    }

                    if (!source.valid || source.triangleCount == 0)
                    {
                        continue;
                    }

                    var output = OutputData.Allocate(source);
                    outputs[i] = output;

                    expandMeshes.Add(new ExpandMesh
                    {
                        indices = GetPointer(source.indices),
                        lightmapUV = GetPointer(source.lightmapUV),
                        positions = GetPointer(source.positions),
                        normals = GetPointer(source.normals),
                        tangents = GetPointer(source.tangents),
                        colors = GetPointer(source.colors),
                        uvs = GetPointer(source.uvs),

                        outIndices = GetPointer(output.indices),
                        outPositions = GetPointer(output.positions),
                        outNormals = GetPointer(output.normals),
                        outTangents = GetPointer(output.tangents),
                        outColors = GetPointer(output.colors),
                        outUvs = GetPointer(output.uvs),

                        vertexCount = (uint)source.vertexCount,
                        triangleCount = (uint)source.triangleCount,
                        uvChannelCount = (uint)source.uvChannels.Length,
                        scale = scale * _resolution,
                    });
                }

                fixed (ExpandMesh* ptr = expandMeshes.ToArray())
                {
                    if (!conservative_meshes_expand(ptr, (uint)expandMeshes.Count))
                    {
                        throw new Exception("Bake failed, could not create the conservative meshes");
                    }
                }

                for (int i = 0; i < keys.Count; i++)
                {
                    var (mesh, _) = keys[i];
                    var source = sources[mesh];
                    _meshes[keys[i]] = outputs[i].allocated ? CreateMesh(mesh, source, outputs[i]) : null;
                }
            }
            finally
            {
                foreach (var output in outputs) output.Dispose();
                foreach (var source in sources.Values) source.Dispose();
            }
        }

        static unsafe T* GetPointer<T>(NativeArray<T> array) where T : unmanaged
        {
            return array.Length > 0 ? (T*)array.GetUnsafePtr() : null;
        }

        static Mesh CreateMesh(Mesh src, in SourceData source, in OutputData output)
        {
            var dst = new Mesh
            {
                name = src.name + " (Conservative)",
                hideFlags = HideFlags.HideAndDontSave,
                indexFormat = IndexFormat.UInt32,
            };

            int vc = output.vertexCount;
            dst.SetVertices(output.positions);
            if (output.normals.Length > 0) dst.SetNormals(output.normals);
            if (output.tangents.Length > 0) dst.SetTangents(output.tangents);
            if (output.colors.Length > 0) dst.SetColors(output.colors);
            for (int slot = 0; slot < source.uvChannels.Length; slot++)
            {
                dst.SetUVs(source.uvChannels[slot], output.uvs.GetSubArray(slot * vc, vc));
            }

            dst.subMeshCount = source.submeshTriangleStart.Length;
            for (int s = 0; s < source.submeshTriangleStart.Length; s++)
            {
                dst.SetIndices(output.indices,
                    source.submeshTriangleStart[s] * MaxHullIndices,
                    source.submeshTriangleCount[s] * MaxHullIndices,
                    MeshTopology.Triangles, s, false);
            }

            dst.bounds = src.bounds;
            dst.UploadMeshData(true);
            return dst;
        }

        public void Dispose()
        {
            foreach (var mesh in _meshes.Values)
            {
                if (mesh)
                {
                    Editor.DestroyImmediate(mesh);
                }
            }
            _meshes.Clear();
        }

        struct SourceData : IDisposable
        {
            public bool valid;
            public int vertexCount;
            public int triangleCount;

            // triangle indices of all triangle-topology submeshes, concatenated
            public NativeArray<int> indices;
            public int[] submeshTriangleStart;
            public int[] submeshTriangleCount;

            public NativeArray<Vector2> lightmapUV;
            public NativeArray<Vector3> positions;
            public NativeArray<Vector3> normals;  // empty if missing
            public NativeArray<Vector4> tangents; // empty if missing
            public NativeArray<Color> colors;    // empty if missing
            public NativeArray<Vector4> uvs;     // [slot * vertexCount + v], one slot per present channel
            public int[] uvChannels;            // slot -> uv channel

            public static SourceData Read(Mesh mesh)
            {
                var result = new SourceData();

                using var dataArray = Mesh.AcquireReadOnlyMeshData(mesh);
                var data = dataArray[0];

                int lightmapChannel = data.HasVertexAttribute(VertexAttribute.TexCoord1) ? 1
                    : data.HasVertexAttribute(VertexAttribute.TexCoord0) ? 0 : -1;
                if (lightmapChannel < 0)
                {
                    return result;
                }

                int vc = data.vertexCount;
                result.vertexCount = vc;

                result.lightmapUV = new NativeArray<Vector2>(vc, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                data.GetUVs(lightmapChannel, result.lightmapUV);

                result.positions = new NativeArray<Vector3>(vc, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                data.GetVertices(result.positions);

                bool hasNormals = data.HasVertexAttribute(VertexAttribute.Normal);
                result.normals = new NativeArray<Vector3>(hasNormals ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                if (hasNormals) data.GetNormals(result.normals);

                bool hasTangents = data.HasVertexAttribute(VertexAttribute.Tangent);
                result.tangents = new NativeArray<Vector4>(hasTangents ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                if (hasTangents) data.GetTangents(result.tangents);

                bool hasColors = data.HasVertexAttribute(VertexAttribute.Color);
                result.colors = new NativeArray<Color>(hasColors ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                if (hasColors) data.GetColors(result.colors);

                var channels = new List<int>(MaxUVChannels);
                for (int c = 0; c < MaxUVChannels; c++)
                {
                    if (data.HasVertexAttribute(VertexAttribute.TexCoord0 + c)) channels.Add(c);
                }
                result.uvChannels = channels.ToArray();
                result.uvs = new NativeArray<Vector4>(vc * channels.Count, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                for (int slot = 0; slot < channels.Count; slot++)
                {
                    data.GetUVs(channels[slot], result.uvs.GetSubArray(slot * vc, vc));
                }

                int submeshCount = data.subMeshCount;
                result.submeshTriangleStart = new int[submeshCount];
                result.submeshTriangleCount = new int[submeshCount];

                int totalIndices = 0;
                for (int s = 0; s < submeshCount; s++)
                {
                    var sm = data.GetSubMesh(s);
                    if (sm.topology == MeshTopology.Triangles)
                    {
                        totalIndices += sm.indexCount - sm.indexCount % 3;
                    }
                }

                result.indices = new NativeArray<int>(totalIndices, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);

                int offset = 0;
                for (int s = 0; s < submeshCount; s++)
                {
                    var sm = data.GetSubMesh(s);
                    result.submeshTriangleStart[s] = offset / 3;

                    if (sm.topology != MeshTopology.Triangles)
                    {
                        continue;
                    }

                    int count = sm.indexCount - sm.indexCount % 3;
                    if (count != sm.indexCount)
                    {
                        // GetIndices writes the whole submesh; read into a temp and copy the full triangles
                        using var temp = new NativeArray<int>(sm.indexCount, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                        data.GetIndices(temp, s);
                        NativeArray<int>.Copy(temp, 0, result.indices, offset, count);
                    }
                    else
                    {
                        data.GetIndices(result.indices.GetSubArray(offset, count), s);
                    }

                    result.submeshTriangleCount[s] = count / 3;
                    offset += count;
                }

                result.triangleCount = totalIndices / 3;
                result.valid = true;
                return result;
            }

            public void Dispose()
            {
                if (indices.IsCreated) indices.Dispose();
                if (lightmapUV.IsCreated) lightmapUV.Dispose();
                if (positions.IsCreated) positions.Dispose();
                if (normals.IsCreated) normals.Dispose();
                if (tangents.IsCreated) tangents.Dispose();
                if (colors.IsCreated) colors.Dispose();
                if (uvs.IsCreated) uvs.Dispose();
            }
        }

        struct OutputData : IDisposable
        {
            public bool allocated;
            public int vertexCount;
            public NativeArray<Vector3> positions;
            public NativeArray<Vector3> normals;
            public NativeArray<Vector4> tangents;
            public NativeArray<Color> colors;
            public NativeArray<Vector4> uvs;
            public NativeArray<int> indices;

            public static OutputData Allocate(in SourceData source)
            {
                int vc = source.triangleCount * MaxHullVertices;

                // every element is written by the native library, unused hull slots are zeroed there
                return new OutputData
                {
                    allocated = true,
                    vertexCount = vc,
                    positions = new NativeArray<Vector3>(vc, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                    normals = new NativeArray<Vector3>(source.normals.Length > 0 ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                    tangents = new NativeArray<Vector4>(source.tangents.Length > 0 ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                    colors = new NativeArray<Color>(source.colors.Length > 0 ? vc : 0, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                    uvs = new NativeArray<Vector4>(vc * source.uvChannels.Length, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                    indices = new NativeArray<int>(source.triangleCount * MaxHullIndices, Allocator.TempJob, NativeArrayOptions.UninitializedMemory),
                };
            }

            public void Dispose()
            {
                if (positions.IsCreated) positions.Dispose();
                if (normals.IsCreated) normals.Dispose();
                if (tangents.IsCreated) tangents.Dispose();
                if (colors.IsCreated) colors.Dispose();
                if (uvs.IsCreated) uvs.Dispose();
                if (indices.IsCreated) indices.Dispose();
            }
        }
    }
}
