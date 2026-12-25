using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using UnityEngine.Rendering;

namespace Glim
{
    /// <summary>
    /// Copies meshes and alpha textures to the library. Each one is copied once and shared by all renderers using it,
    /// transforms are applied by the library on the render thread.
    /// </summary>
    public class SceneExporter
    {
        struct ExportedMesh
        {
            public uint id;
            public int vertexCount;
            // range in the exported indices
            public SubMeshDescriptor[] subMeshes;
        }

        readonly IntPtr _app;
        readonly Dictionary<Mesh, ExportedMesh> _meshes = new();
        readonly Dictionary<Texture, int> _alphaTextures = new();
        readonly List<Material> _sharedMaterials = new();
        readonly List<Bindings.InstanceMaterial> _materials = new();

        public SceneExporter(IntPtr app)
        {
            _app = app;
        }

        public void AddRenderers(IList<MeshRenderer> renderers, uint groupIndex)
        {
            foreach (var mr in renderers)
            {
                if (mr)
                {
                    AddRenderer(mr, groupIndex);
                }
            }
        }

        void AddRenderer(MeshRenderer mr, uint groupIndex)
        {
            var filter = mr.GetComponent<MeshFilter>();
            if (!filter || !filter.sharedMesh)
            {
                return;
            }

            var mesh = filter.sharedMesh;
            var exported = GetMesh(mesh);
            if (exported.id == Bindings.INVALID_MESH)
            {
                Debug.LogError($"GameObject {mr.name} with Mesh {mesh.name} has an invalid mesh.", mr.gameObject);
                return;
            }

            var rendererSettings = mr.GetComponent<GlimRendererSettings>();
            float transmission = rendererSettings ? Mathf.Clamp01(rendererSettings.transmission) : 0.0f;
            var doubleSidedGI = rendererSettings ? rendererSettings.doubleSidedGI : GlimDoubleSidedGI.Material;

            _materials.Clear();
            mr.GetSharedMaterials(_sharedMaterials);

            for (int i = 0; i < _sharedMaterials.Count && i < exported.subMeshes.Length; i++)
            {
                var material = _sharedMaterials[i];
                if (material == null)
                {
                    continue;
                }

                var subMesh = exported.subMeshes[i];
                if (subMesh.topology != MeshTopology.Triangles)
                {
                    Debug.LogError($"GameObject {mr.name} Mesh {mesh.name} topology != MeshTopology.Triangles", mr.gameObject);
                    continue;
                    // todo Quads
                }
                if (subMesh.indexCount % 3 != 0)
                {
                    Debug.LogError($"GameObject {mr.name} with Mesh {mesh.name} has an invalid mesh.", mr.gameObject);
                    continue;
                }

                var data = new Bindings.InstanceMaterial
                {
                    index_start = (uint)subMesh.indexStart,
                    index_count = (uint)subMesh.indexCount,
                    main_uv_scale = Vector2.one,
                    main_uv_offset = Vector2.zero,
                    alpha_index = -1,
                    cutoff = 0.5f,
                    alpha_intensity = 1.0f,
                    backface_gi = doubleSidedGI switch
                    {
                        GlimDoubleSidedGI.On => true,
                        GlimDoubleSidedGI.Off => false,
                        _ => material.doubleSidedGI,
                    },
                    emissive = MetaTexture.IsMaterialEmissive(material),
                    transparent = MetaTexture.IsMaterialTransparent(material),
                };

                if (data.transparent)
                {
                    data.alpha_blend = MetaTexture.IsMaterialAlphaBlended(material);
                    data.cutoff = MetaTexture.GetMaterialCutoff(material);
                    // the shader multiplies the alpha texture with this, for both blend and cutout
                    data.alpha_intensity = MetaTexture.GetMaterialColorAlpha(material);
                    data.transmission = data.alpha_blend ? transmission : 0.0f;

                    var alphaTexture = MetaTexture.GetMaterialAlpha(material);
                    if (alphaTexture != null)
                    {
                        MetaTexture.GetMaterialAlbedoScaleOffset(material, out data.main_uv_scale, out data.main_uv_offset);
                        data.alpha_index = GetAlphaTexture(alphaTexture);
                        data.alpha_wrap = alphaTexture.wrapMode != TextureWrapMode.Clamp; // other modes can be supported too if needed
                    }
                }

                _materials.Add(data);
            }

            var transform = mr.transform;
            var localToWorld = transform.localToWorldMatrix;
            var normalMatrix = localToWorld.inverse.transpose;
            var scaleOffset = mr.lightmapScaleOffset;

            var instance = new Bindings.Instance
            {
                mesh = exported.id,
                lightmap_group = groupIndex,
                position_x = localToWorld.GetColumn(0),
                position_y = localToWorld.GetColumn(1),
                position_z = localToWorld.GetColumn(2),
                translation = localToWorld.GetColumn(3),
                normal_x = normalMatrix.GetColumn(0),
                normal_y = normalMatrix.GetColumn(1),
                normal_z = normalMatrix.GetColumn(2),
                // not affected by scale
                tangent_x = transform.TransformDirection(Vector3.right),
                tangent_y = transform.TransformDirection(Vector3.up),
                tangent_z = transform.TransformDirection(Vector3.forward),
                lightmap_scale = new Vector2(scaleOffset.x, scaleOffset.y),
                lightmap_offset = new Vector2(scaleOffset.z, scaleOffset.w),
                emission_multiplier = rendererSettings ? Mathf.Max(0.0f, rendererSettings.emissionMultiplier) : 1.0f,
                fix_seams = mr.stitchLightmapSeams,
                no_shadows = mr.shadowCastingMode == ShadowCastingMode.Off,
                shadow_terminator = rendererSettings ? rendererSettings.shadowTerminatorFix : true,
            };

            var uvStream = mr.enlightenVertexStream ? mr.enlightenVertexStream : mr.additionalVertexStreams;
            if (!uvStream || !uvStream.HasVertexAttribute(VertexAttribute.TexCoord1))
            {
                AddInstance(instance);
                return;
            }

            if (uvStream.vertexCount != exported.vertexCount)
            {
                Debug.LogError($"GameObject {mr.name} with Mesh {mesh.name} has a vertex stream with a different vertex count.", mr.gameObject);
                return;
            }

            using var dataArray = Mesh.AcquireReadOnlyMeshData(uvStream);
            using var uvs = new NativeArray<Vector2>(exported.vertexCount, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
            dataArray[0].GetUVs(1, uvs);
            unsafe
            {
                instance.lightmap_uvs = GetPointer(uvs);
            }
            AddInstance(instance);
        }

        /// <summary>
        /// The mesh is already in world space, its UV0 is used for the lightmap
        /// </summary>
        public void AddTerrain(Mesh mesh, Texture holesTexture, uint groupIndex)
        {
            // not added to the cache, the mesh is destroyed after this
            var exported = ExportMesh(mesh);
            if (exported.id == Bindings.INVALID_MESH)
            {
                Debug.LogError("The terrain has an invalid mesh.");
                return;
            }

            _materials.Clear();
            _materials.Add(new Bindings.InstanceMaterial
            {
                index_start = 0,
                index_count = (uint)exported.subMeshes[0].indexCount,
                main_uv_scale = Vector2.one,
                main_uv_offset = Vector2.zero,
                alpha_index = holesTexture ? GetAlphaTexture(holesTexture) : -1,
                cutoff = 0.5f,
                alpha_intensity = 1.0f,
                transparent = holesTexture,
            });

            AddInstance(new Bindings.Instance
            {
                mesh = exported.id,
                lightmap_group = groupIndex,
                position_x = Vector3.right,
                position_y = Vector3.up,
                position_z = Vector3.forward,
                normal_x = Vector3.right,
                normal_y = Vector3.up,
                normal_z = Vector3.forward,
                tangent_x = Vector3.right,
                tangent_y = Vector3.up,
                tangent_z = Vector3.forward,
                lightmap_scale = Vector2.one,
                emission_multiplier = 1.0f,
                shadow_terminator = true,
            });
        }

        void AddInstance(Bindings.Instance instance)
        {
            if (_materials.Count > 0)
            {
                Bindings.app_add_instance(_app, instance, _materials.ToArray(), (uint)_materials.Count);
            }
        }

        ExportedMesh GetMesh(Mesh mesh)
        {
            if (!_meshes.TryGetValue(mesh, out var exported))
            {
                exported = ExportMesh(mesh);
                _meshes[mesh] = exported;
            }
            return exported;
        }

        ExportedMesh ExportMesh(Mesh mesh)
        {
            using var dataArray = Mesh.AcquireReadOnlyMeshData(mesh);
            var data = dataArray[0];

            int vertexCount = data.vertexCount;
            var subMeshes = new SubMeshDescriptor[data.subMeshCount];

            int indexCount = 0;
            for (int i = 0; i < subMeshes.Length; i++)
            {
                var subMesh = data.GetSubMesh(i);
                subMesh.indexStart = indexCount;
                subMeshes[i] = subMesh;

                if (subMesh.topology == MeshTopology.Triangles)
                {
                    indexCount += subMesh.indexCount;
                }
            }

            bool hasNormals = data.HasVertexAttribute(VertexAttribute.Normal);
            bool hasTangents = data.HasVertexAttribute(VertexAttribute.Tangent);
            bool hasUV0 = data.HasVertexAttribute(VertexAttribute.TexCoord0);
            bool hasUV1 = data.HasVertexAttribute(VertexAttribute.TexCoord1);

            using var positions = Allocate<Vector3>(vertexCount);
            using var normals = Allocate<Vector3>(hasNormals ? vertexCount : 0);
            using var tangents = Allocate<Vector4>(hasTangents ? vertexCount : 0);
            using var uv0 = Allocate<Vector2>(hasUV0 ? vertexCount : 0);
            using var uv1 = Allocate<Vector2>(hasUV1 ? vertexCount : 0);
            using var indices = Allocate<int>(indexCount);

            data.GetVertices(positions);
            if (hasNormals) data.GetNormals(normals);
            if (hasTangents) data.GetTangents(tangents);
            if (hasUV0) data.GetUVs(0, uv0);
            if (hasUV1) data.GetUVs(1, uv1);

            for (int i = 0; i < subMeshes.Length; i++)
            {
                var subMesh = subMeshes[i];
                if (subMesh.topology == MeshTopology.Triangles && subMesh.indexCount > 0)
                {
                    data.GetIndices(indices.GetSubArray(subMesh.indexStart, subMesh.indexCount), i);
                }
            }

            uint id;
            unsafe
            {
                id = Bindings.app_add_mesh(_app, new Bindings.Mesh
                {
                    positions = GetPointer(positions),
                    normals = GetPointer(normals),
                    tangents = GetPointer(tangents),
                    uv0 = GetPointer(uv0),
                    uv1 = GetPointer(uv1),
                    indices = (uint*)GetPointer(indices),
                    vertex_count = (uint)vertexCount,
                    index_count = (uint)indexCount,
                });
            }

            return new ExportedMesh
            {
                id = id,
                vertexCount = vertexCount,
                subMeshes = subMeshes,
            };
        }

        int GetAlphaTexture(Texture texture)
        {
            if (_alphaTextures.TryGetValue(texture, out int index))
            {
                return index;
            }

            index = _alphaTextures.Count;
            _alphaTextures[texture] = index;

            byte[] alpha = BakeContext.GetAlphaPixels(texture);
            unsafe
            {
                fixed (byte* pixels = alpha)
                {
                    Bindings.app_add_alpha_texture(_app, pixels, (uint)alpha.Length, (uint)texture.width, (uint)texture.height);
                }
            }
            return index;
        }

        static NativeArray<T> Allocate<T>(int length) where T : struct
        {
            return new NativeArray<T>(length, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
        }

        // null if it's empty
        static unsafe T* GetPointer<T>(NativeArray<T> array) where T : unmanaged
        {
            return array.Length > 0 ? (T*)array.GetUnsafeReadOnlyPtr() : null;
        }
    }
}
