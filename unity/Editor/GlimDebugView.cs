using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEditor.Overlays;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace Glim
{
    // Must match GlimDebugView.shader
    public enum GlimDebugMode
    {
        Diffuse = 0,
        Directional = 1,
        Shadowmask = 2,
        LightmapIndex = 3,
        TexelDensity = 4,
        TexelStretch = 5,
        Surface = 6,
        Normals = 7,
    }

    // Must match GlimDebugView.shader
    public enum GlimDebugFiltering
    {
        Point = 0,
        Bilinear = 1,
        Bicubic = 2,
    }

    /// <summary>
    /// The Glim Debug draw mode of the scene view, visualizes the baked lightmaps and their texels.
    /// Replacement shaders don't work with SRPs, so the renderers are drawn into a separate target with a command buffer,
    /// right before the scene view camera renders. The target is then drawn over the scene with a quad in the overlay queue,
    /// so gizmos, the grid and the selection outline are still drawn on top.
    /// </summary>
    public static class GlimDebugView
    {
        const string ModeName = "Glim Debug";
        const string ModeSection = "Glim";
        const string PrefPrefix = "Glim.DebugView.";
        const string ShaderPath = "Packages/io.github.z3y.glim/Editor/GlimDebugView.shader";
        const string CompositeShaderPath = "Packages/io.github.z3y.glim/Editor/GlimDebugComposite.shader";

        // same as the bake
        const int TerrainStep = 4;

        static readonly int TextureId = Shader.PropertyToID("_GlimDebugTexture");
        static readonly int AlphaId = Shader.PropertyToID("_GlimDebugAlpha");
        static readonly int LightmapSTId = Shader.PropertyToID("_GlimDebugLightmapST");
        static readonly int LightmapSizeId = Shader.PropertyToID("_GlimDebugLightmapSize");
        static readonly int LightmapIndexId = Shader.PropertyToID("_GlimDebugLightmapIndex");
        static readonly int HasTextureId = Shader.PropertyToID("_GlimDebugHasTexture");
        static readonly int UseUV0Id = Shader.PropertyToID("_GlimDebugUseUV0");
        static readonly int AlphaSTId = Shader.PropertyToID("_GlimDebugAlphaST");
        static readonly int AlphaScaleId = Shader.PropertyToID("_GlimDebugAlphaScale");
        static readonly int CutoffId = Shader.PropertyToID("_GlimDebugCutoff");
        static readonly int ModeId = Shader.PropertyToID("_GlimDebugMode");
        static readonly int FilteringId = Shader.PropertyToID("_GlimDebugFiltering");
        static readonly int CentroidId = Shader.PropertyToID("_GlimDebugCentroid");
        static readonly int ExposureId = Shader.PropertyToID("_GlimDebugExposure");
        static readonly int TargetDensityId = Shader.PropertyToID("_GlimDebugTargetDensity");
        static readonly int CheckerId = Shader.PropertyToID("_GlimDebugChecker");
        static readonly int CheckerSizeId = Shader.PropertyToID("_GlimDebugCheckerSize");
        static readonly int DitherId = Shader.PropertyToID("_GlimDebugDither");
        static readonly int TargetId = Shader.PropertyToID("_GlimDebugTarget");
        static readonly int CullId = Shader.PropertyToID("_Cull");

        struct MaterialInfo
        {
            public Texture alpha;
            public Vector4 alphaST;
            public float alphaScale;
            public float cutoff;
            // same order as CullMode
            public int pass;
        }

        struct LodGroupInfo
        {
            public LODGroup group;
            public LOD[] lods;
        }

        public static GlimDebugMode Mode = (GlimDebugMode)EditorPrefs.GetInt(PrefPrefix + "Mode", (int)GlimDebugMode.Diffuse);
        public static GlimDebugFiltering Filtering = (GlimDebugFiltering)EditorPrefs.GetInt(PrefPrefix + "Filtering", (int)GlimDebugFiltering.Bilinear);
        /// <summary>
        /// Interpolates the lightmap UVs at the centroid of the covered samples instead of the pixel center
        /// </summary>
        public static bool Centroid = EditorPrefs.GetBool(PrefPrefix + "Centroid", false);
        /// <summary>
        /// Samples of the debug view target, 1 is off. Independent of the MSAA settings of the project
        /// </summary>
        public static int Msaa = EditorPrefs.GetInt(PrefPrefix + "Msaa", 1);
        /// <summary>
        /// Hides the banding of the 8 bit output
        /// </summary>
        public static bool Dither = EditorPrefs.GetBool(PrefPrefix + "Dither", false);
        public static bool Checker = EditorPrefs.GetBool(PrefPrefix + "Checker", true);
        /// <summary>
        /// Width of a square of the checker in texels
        /// </summary>
        public static int CheckerSize = EditorPrefs.GetInt(PrefPrefix + "CheckerSize", 1);
        /// <summary>
        /// In stops
        /// </summary>
        public static float Exposure = EditorPrefs.GetFloat(PrefPrefix + "Exposure", 0f);
        /// <summary>
        /// Texels per unit shown as green
        /// </summary>
        public static float TargetDensity = EditorPrefs.GetFloat(PrefPrefix + "TargetDensity", 20f);

        static readonly List<Renderer> _renderers = new();
        static readonly List<Terrain> _terrains = new();
        static readonly List<LodGroupInfo> _lodGroups = new();
        static bool _sceneDirty = true;

        // reused every frame
        static readonly HashSet<Renderer> _hiddenLods = new();
        static readonly Dictionary<Material, MaterialInfo> _materialInfos = new();
        static readonly List<Material> _sharedMaterials = new();
        static readonly Plane[] _frustumPlanes = new Plane[6];

        static readonly Dictionary<TerrainData, Mesh> _terrainMeshes = new();

        static CommandBuffer _cmd;
        static RenderTexture _target;
        static Material _material;
        static Material _compositeMaterial;
        static Mesh _quad;

        // scene view with the post processing turned off while it renders
        static SceneView _imageEffectsView;

        [InitializeOnLoadMethod]
        static void Initialize()
        {
            SceneView.AddCameraMode(ModeName, ModeSection);

            Camera.onPreCull += OnPreCull;
            RenderPipelineManager.beginCameraRendering += OnBeginCameraRendering;
            RenderPipelineManager.endCameraRendering += OnEndCameraRendering;
            EditorApplication.hierarchyChanged += SetSceneDirty;
            EditorApplication.update += GlimDebugOverlay.UpdateAll;
            TerrainCallbacks.heightmapChanged += OnHeightmapChanged;
            AssemblyReloadEvents.beforeAssemblyReload += Cleanup;
        }

        public static bool IsActive(SceneView sceneView)
        {
            var mode = sceneView.cameraMode;
            return mode.drawMode == DrawCameraMode.UserDefined && mode.name == ModeName && mode.section == ModeSection;
        }

        internal static void SavePrefs()
        {
            EditorPrefs.SetInt(PrefPrefix + "Mode", (int)Mode);
            EditorPrefs.SetInt(PrefPrefix + "Filtering", (int)Filtering);
            EditorPrefs.SetBool(PrefPrefix + "Centroid", Centroid);
            EditorPrefs.SetInt(PrefPrefix + "Msaa", Msaa);
            EditorPrefs.SetBool(PrefPrefix + "Dither", Dither);
            EditorPrefs.SetBool(PrefPrefix + "Checker", Checker);
            EditorPrefs.SetInt(PrefPrefix + "CheckerSize", CheckerSize);
            EditorPrefs.SetFloat(PrefPrefix + "Exposure", Exposure);
            EditorPrefs.SetFloat(PrefPrefix + "TargetDensity", TargetDensity);
        }

        static void SetSceneDirty() => _sceneDirty = true;

        static void OnHeightmapChanged(Terrain terrain, RectInt region, bool synced)
        {
            // holes and the heights on the CPU are only up to date once synced
            if (synced)
            {
                RemoveTerrainMesh(terrain.terrainData);
            }
        }

        static void RemoveTerrainMesh(TerrainData data)
        {
            if (data && _terrainMeshes.TryGetValue(data, out var mesh))
            {
                UnityEngine.Object.DestroyImmediate(mesh);
                _terrainMeshes.Remove(data);
            }
        }

        static void Cleanup()
        {
            RestoreImageEffects();

            foreach (var mesh in _terrainMeshes.Values)
            {
                UnityEngine.Object.DestroyImmediate(mesh);
            }
            _terrainMeshes.Clear();

            _cmd?.Dispose();
            _cmd = null;

            UnityEngine.Object.DestroyImmediate(_target);
            UnityEngine.Object.DestroyImmediate(_material);
            UnityEngine.Object.DestroyImmediate(_compositeMaterial);
            UnityEngine.Object.DestroyImmediate(_quad);
        }

        static SceneView FindActiveView(Camera camera)
        {
            if (camera.cameraType != CameraType.SceneView)
            {
                return null;
            }

            foreach (SceneView sceneView in SceneView.sceneViews)
            {
                if (sceneView && sceneView.camera == camera)
                {
                    // the preview covers the view too, and prefabs have no lightmaps
                    bool active = IsActive(sceneView) && ScenePreview.Target != sceneView && !PrefabStageUtility.GetCurrentPrefabStage();
                    return active ? sceneView : null;
                }
            }

            return null;
        }

        // Built-in only
        static void OnPreCull(Camera camera)
        {
            var sceneView = FindActiveView(camera);
            if (sceneView)
            {
                Render(camera);
            }
        }

        static void OnBeginCameraRendering(ScriptableRenderContext context, Camera camera)
        {
            RestoreImageEffects();

            var sceneView = FindActiveView(camera);
            if (!sceneView || !Render(camera))
            {
                return;
            }

            // Built-in has no post processing in custom draw modes, but SRPs only check this toggle.
            // It's read after this callback.
            if (sceneView.sceneViewState.showImageEffects)
            {
                sceneView.sceneViewState.showImageEffects = false;
                _imageEffectsView = sceneView;
            }
        }

        static void OnEndCameraRendering(ScriptableRenderContext context, Camera camera) => RestoreImageEffects();

        static void RestoreImageEffects()
        {
            if (_imageEffectsView)
            {
                _imageEffectsView.sceneViewState.showImageEffects = true;
            }
            _imageEffectsView = null;
        }

        static bool Render(Camera camera)
        {
            if (!EnsureResources(camera.pixelWidth, camera.pixelHeight))
            {
                return false;
            }

            if (_sceneDirty)
            {
                CollectScene();
                _sceneDirty = false;
            }

            _materialInfos.Clear();
            HideInactiveLods(camera);
            GeometryUtility.CalculateFrustumPlanes(camera, _frustumPlanes);

            _cmd.Clear();
            _cmd.SetRenderTarget(_target);
            _cmd.ClearRenderTarget(true, true, new Color(0.02f, 0.02f, 0.02f, 1f));
            _cmd.SetViewProjectionMatrices(camera.worldToCameraMatrix, camera.projectionMatrix);

            _cmd.SetGlobalInt(ModeId, (int)Mode);
            _cmd.SetGlobalInt(FilteringId, (int)Filtering);
            _cmd.SetGlobalFloat(CentroidId, Centroid ? 1f : 0f);
            _cmd.SetGlobalFloat(ExposureId, Mathf.Pow(2f, Exposure));
            _cmd.SetGlobalFloat(TargetDensityId, Mathf.Max(TargetDensity, 1e-3f));
            _cmd.SetGlobalFloat(CheckerId, Checker ? 1f : 0f);
            _cmd.SetGlobalFloat(CheckerSizeId, Mathf.Max(CheckerSize, 1));

            var lightmaps = LightmapSettings.lightmaps;
            int layers = Tools.visibleLayers & camera.cullingMask;

            _cmd.SetGlobalFloat(UseUV0Id, 0f);
            foreach (var renderer in _renderers)
            {
                if (renderer && IsVisible(renderer, layers))
                {
                    DrawRenderer(renderer, lightmaps);
                }
            }

            _cmd.SetGlobalFloat(UseUV0Id, 1f);
            foreach (var terrain in _terrains)
            {
                if (terrain && terrain.isActiveAndEnabled && terrain.drawHeightmap && terrain.terrainData &&
                    IsVisible(terrain.gameObject, layers))
                {
                    DrawTerrain(terrain, lightmaps);
                }
            }

            var previous = RenderTexture.active;
            Graphics.ExecuteCommandBuffer(_cmd);
            RenderTexture.active = previous;

            _compositeMaterial.SetTexture(TargetId, _target);
            _compositeMaterial.SetFloat(DitherId, Dither ? 1f : 0f);
            Graphics.DrawMesh(_quad, Matrix4x4.identity, _compositeMaterial, 0, camera, 0, null, false, false, false);
            return true;
        }

        static void CollectScene()
        {
            _renderers.Clear();
            _terrains.Clear();
            _lodGroups.Clear();

            for (int i = 0; i < SceneManager.sceneCount; i++)
            {
                var scene = SceneManager.GetSceneAt(i);
                if (!scene.isLoaded)
                {
                    continue;
                }

                foreach (var root in scene.GetRootGameObjects())
                {
                    foreach (var renderer in root.GetComponentsInChildren<Renderer>(true))
                    {
                        if (renderer is MeshRenderer || renderer is SkinnedMeshRenderer)
                        {
                            _renderers.Add(renderer);
                        }
                    }

                    _terrains.AddRange(root.GetComponentsInChildren<Terrain>(true));

                    foreach (var group in root.GetComponentsInChildren<LODGroup>(true))
                    {
                        _lodGroups.Add(new LodGroupInfo { group = group, lods = group.GetLODs() });
                    }
                }
            }
        }

        static bool IsVisible(GameObject gameObject, int layers)
        {
            return (layers & (1 << gameObject.layer)) != 0 && !SceneVisibilityManager.instance.IsHidden(gameObject);
        }

        static bool IsVisible(Renderer renderer, int layers)
        {
            return renderer.enabled &&
                !renderer.forceRenderingOff &&
                renderer.shadowCastingMode != ShadowCastingMode.ShadowsOnly &&
                renderer.gameObject.activeInHierarchy &&
                GeometryUtility.TestPlanesAABB(_frustumPlanes, renderer.bounds) &&
                !_hiddenLods.Contains(renderer) &&
                IsVisible(renderer.gameObject, layers);
        }

        /// <summary>
        /// Command buffers draw every LOD, so the visible one has to be selected here
        /// </summary>
        static void HideInactiveLods(Camera camera)
        {
            _hiddenLods.Clear();

            foreach (var info in _lodGroups)
            {
                var group = info.group;
                if (!group || !group.enabled || !group.gameObject.activeInHierarchy)
                {
                    continue;
                }

                var scale = group.transform.lossyScale;
                float size = group.size * Mathf.Max(Mathf.Abs(scale.x), Mathf.Abs(scale.y), Mathf.Abs(scale.z));
                float viewHeight = camera.orthographicSize * 2f;
                if (!camera.orthographic)
                {
                    float distance = Vector3.Distance(camera.transform.position, group.transform.TransformPoint(group.localReferencePoint));
                    viewHeight = 2f * distance * Mathf.Tan(camera.fieldOfView * 0.5f * Mathf.Deg2Rad);
                }
                float height = size * QualitySettings.lodBias / Mathf.Max(viewHeight, 1e-6f);

                int active = 0;
                while (active < info.lods.Length && height < info.lods[active].screenRelativeTransitionHeight)
                {
                    active++;
                }

                foreach (var lod in info.lods)
                {
                    foreach (var renderer in lod.renderers)
                    {
                        if (renderer) _hiddenLods.Add(renderer);
                    }
                }

                // the same renderer can be in multiple LODs
                if (active < info.lods.Length)
                {
                    foreach (var renderer in info.lods[active].renderers)
                    {
                        if (renderer) _hiddenLods.Remove(renderer);
                    }
                }
            }
        }

        static void SetLightmap(LightmapData[] lightmaps, int index, Vector4 scaleOffset)
        {
            Texture2D color = null;
            Texture2D texture = null;

            // renderers without a lightmap have an index of 65534 or 65535
            if (index >= 0 && index < lightmaps.Length)
            {
                color = lightmaps[index].lightmapColor;
                texture = Mode switch
                {
                    GlimDebugMode.Directional => lightmaps[index].lightmapDir,
                    GlimDebugMode.Shadowmask => lightmaps[index].shadowMask,
                    _ => color,
                };
            }

            _cmd.SetGlobalTexture(TextureId, texture ? texture : Texture2D.blackTexture);
            _cmd.SetGlobalFloat(HasTextureId, texture ? 1f : 0f);
            _cmd.SetGlobalVector(LightmapSizeId, color ? new Vector4(color.width, color.height) : Vector4.zero);
            _cmd.SetGlobalFloat(LightmapIndexId, index);
            _cmd.SetGlobalVector(LightmapSTId, scaleOffset);
        }

        static void SetMaterial(in MaterialInfo info)
        {
            _cmd.SetGlobalTexture(AlphaId, info.alpha ? info.alpha : Texture2D.whiteTexture);
            _cmd.SetGlobalVector(AlphaSTId, info.alphaST);
            _cmd.SetGlobalFloat(AlphaScaleId, info.alphaScale);
            _cmd.SetGlobalFloat(CutoffId, info.cutoff);
        }

        static MaterialInfo GetMaterialInfo(Material material)
        {
            if (_materialInfos.TryGetValue(material, out var info))
            {
                return info;
            }

            info = new MaterialInfo
            {
                alphaST = new Vector4(1f, 1f, 0f, 0f),
                alphaScale = 1f,
                pass = (int)CullMode.Back,
            };

            if (material.HasProperty(CullId))
            {
                info.pass = Mathf.Clamp((int)material.GetFloat(CullId), 0, 2);
            }
            else if (material.doubleSidedGI)
            {
                info.pass = (int)CullMode.Off;
            }

            // alpha blended surfaces have lightmaps too, they are drawn as opaque
            if (MetaTexture.IsMaterialTransparent(material) && !MetaTexture.IsMaterialAlphaBlended(material))
            {
                MetaTexture.GetMaterialAlbedoScaleOffset(material, out var scale, out var offset);
                info.alpha = MetaTexture.GetMaterialAlpha(material);
                info.alphaST = new Vector4(scale.x, scale.y, offset.x, offset.y);
                info.alphaScale = MetaTexture.GetMaterialColorAlpha(material);
                info.cutoff = MetaTexture.GetMaterialCutoff(material);
            }

            _materialInfos.Add(material, info);
            return info;
        }

        static void DrawRenderer(Renderer renderer, LightmapData[] lightmaps)
        {
            int firstSubMesh = 0;
            var scaleOffset = renderer.lightmapScaleOffset;

            Mesh mesh;
            if (renderer is SkinnedMeshRenderer skinned)
            {
                mesh = skinned.sharedMesh;
            }
            else
            {
                mesh = renderer.TryGetComponent<MeshFilter>(out var filter) ? filter.sharedMesh : null;
                if (renderer.isPartOfStaticBatch)
                {
                    // already applied to the UVs of the combined mesh
                    scaleOffset = new Vector4(1f, 1f, 0f, 0f);
                    firstSubMesh = ((MeshRenderer)renderer).subMeshStartIndex;
                }
            }

            if (!mesh)
            {
                return;
            }

            SetLightmap(lightmaps, renderer.lightmapIndex, scaleOffset);

            renderer.GetSharedMaterials(_sharedMaterials);
            for (int i = 0; i < _sharedMaterials.Count; i++)
            {
                int subMesh = firstSubMesh + i;
                if (!_sharedMaterials[i] || subMesh >= mesh.subMeshCount)
                {
                    continue;
                }

                var info = GetMaterialInfo(_sharedMaterials[i]);
                SetMaterial(info);
                // unlike DrawMesh this uses the vertex streams with the packed UVs
                _cmd.DrawRenderer(renderer, _material, subMesh, info.pass);
            }
        }

        static void DrawTerrain(Terrain terrain, LightmapData[] lightmaps)
        {
            var data = terrain.terrainData;
            if (!_terrainMeshes.TryGetValue(data, out var mesh) || !mesh)
            {
                mesh = TerrainExporter.GenerateMesh(data, Vector3.zero, TerrainStep);
                mesh.name = "Glim Debug Terrain";
                mesh.hideFlags = HideFlags.HideAndDontSave;
                _terrainMeshes[data] = mesh;
            }

            SetLightmap(lightmaps, terrain.lightmapIndex, terrain.lightmapScaleOffset);
            SetMaterial(new MaterialInfo { alphaST = new Vector4(1f, 1f, 0f, 0f), alphaScale = 1f });
            // terrains ignore the rotation and scale
            _cmd.DrawMesh(mesh, Matrix4x4.Translate(terrain.transform.position), _material, 0, (int)CullMode.Back);
        }

        static Material CreateMaterial(string path)
        {
            var shader = AssetDatabase.LoadAssetAtPath<Shader>(path);
            return shader ? new Material(shader) { hideFlags = HideFlags.HideAndDontSave } : null;
        }

        static bool EnsureResources(int width, int height)
        {
            if (width <= 0 || height <= 0)
            {
                return false;
            }

            if (!_material) _material = CreateMaterial(ShaderPath);
            if (!_compositeMaterial) _compositeMaterial = CreateMaterial(CompositeShaderPath);
            if (!_material || !_compositeMaterial)
            {
                return false;
            }

            _cmd ??= new CommandBuffer { name = "Glim Debug View" };

            var descriptor = new RenderTextureDescriptor(width, height, RenderTextureFormat.ARGBHalf, 32)
            {
                sRGB = false,
                msaaSamples = Mathf.Max(Msaa, 1),
            };
            // falls back to a lower count if the GPU doesn't support it
            descriptor.msaaSamples = Mathf.Max(SystemInfo.GetRenderTextureSupportedMSAASampleCount(descriptor), 1);

            if (!_target || _target.width != width || _target.height != height || _target.antiAliasing != descriptor.msaaSamples)
            {
                UnityEngine.Object.DestroyImmediate(_target);
                _target = new RenderTexture(descriptor)
                {
                    name = "Glim Debug View",
                    hideFlags = HideFlags.HideAndDontSave,
                };
            }

            if (!_quad)
            {
                // corners in clip space, the shader ignores the transform
                _quad = new Mesh
                {
                    name = "Glim Debug View Quad",
                    hideFlags = HideFlags.HideAndDontSave,
                    vertices = new[]
                    {
                        new Vector3(-1f, -1f, 0f),
                        new Vector3(1f, -1f, 0f),
                        new Vector3(1f, 1f, 0f),
                        new Vector3(-1f, 1f, 0f),
                    },
                    triangles = new[] { 0, 2, 1, 0, 3, 2 },
                };
                // never culled, it always covers the whole view
                _quad.bounds = new Bounds(Vector3.zero, Vector3.one * 1e7f);
            }

            return true;
        }
    }

    /// <summary>
    /// Settings of the debug view, shown in scene views that use the draw mode
    /// </summary>
#if UNITY_6000_0_OR_NEWER
    [Overlay(typeof(SceneView), Id, "Glim Debug", false, defaultDockZone = DockZone.RightColumn, defaultDockPosition = DockPosition.Bottom)]
#else
    [Overlay(typeof(SceneView), Id, "Glim Debug", false)]
#endif
    class GlimDebugOverlay : IMGUIOverlay
    {
        const string Id = "glim-debug-view";
        const float LabelWidth = 80f;
        const float Width = 230f;

        static readonly GUIContent[] ModeNames =
        {
            new("Diffuse", "The baked lightmap without albedo"),
            new("Directional", "The directional lightmap, the dominant direction or L1 depending on the lightmap mode"),
            new("Shadowmask", "Each channel is a mixed light, the alpha channel is added as white"),
            new("Lightmap Index", "A different color for each lightmap"),
            new("Texel Density", "Texels per unit compared to the target"),
            new("Texel Stretch", "How much longer texels are on one axis in world space"),
            new("Surface", "Only the geometry, to see the checker"),
            new("Normals", "World space vertex normals without normal maps, X, Y and Z are red, green and blue"),
        };

        static readonly GUIContent[] CheckerSizeNames = { new("1 Texel"), new("2 Texels"), new("4 Texels"), new("8 Texels"), new("16 Texels") };
        static readonly int[] CheckerSizes = { 1, 2, 4, 8, 16 };

        static readonly GUIContent[] MsaaNames = { new("Off"), new("2x"), new("4x"), new("8x") };
        static readonly int[] MsaaSamples = { 1, 2, 4, 8 };

        // same colors as Heatmap in the shader
        static readonly Color Low = new Color(0.05f, 0.15f, 1f).gamma;
        static readonly Color Middle = new Color(0.1f, 0.8f, 0.15f).gamma;
        static readonly Color High = new Color(1f, 0.08f, 0.03f).gamma;

        static readonly List<GlimDebugOverlay> Instances = new();

        bool? _shown;

        public override void OnCreated() => Instances.Add(this);

        public override void OnWillBeDestroyed() => Instances.Remove(this);

        internal static void UpdateAll()
        {
            foreach (var overlay in Instances)
            {
                overlay.Update();
            }
        }

        void Update()
        {
            bool show = containerWindow is SceneView sceneView && sceneView && GlimDebugView.IsActive(sceneView);
            // only on change, so it doesn't fight the user hiding it from the overlay menu
            if (_shown != show)
            {
                _shown = show;
                displayed = show;
            }
        }

        static void Legend(Color color, string text)
        {
            using (new GUILayout.HorizontalScope())
            {
                var rect = GUILayoutUtility.GetRect(12f, 12f, GUILayout.Width(12f), GUILayout.Height(12f));
                rect.y += 2f;
                EditorGUI.DrawRect(rect, color);
                GUILayout.Label(text, EditorStyles.miniLabel);
            }
        }

        public override void OnGUI()
        {
            float labelWidth = EditorGUIUtility.labelWidth;
            EditorGUIUtility.labelWidth = LabelWidth;
            EditorGUI.BeginChangeCheck();

            using (new GUILayout.VerticalScope(GUILayout.Width(Width)))
            {
                GlimDebugView.Mode = (GlimDebugMode)EditorGUILayout.Popup(new GUIContent("View"), (int)GlimDebugView.Mode, ModeNames);

                switch (GlimDebugView.Mode)
                {
                    case GlimDebugMode.Diffuse:
                        GlimDebugView.Exposure = EditorGUILayout.Slider(new GUIContent("Exposure", "In stops"), GlimDebugView.Exposure, -10f, 10f);
                        FilteringField();
                        break;
                    case GlimDebugMode.Directional:
                    case GlimDebugMode.Shadowmask:
                        FilteringField();
                        break;
                    case GlimDebugMode.TexelDensity:
                        float target = EditorGUILayout.FloatField(new GUIContent("Target", "Texels per unit shown as green"), GlimDebugView.TargetDensity);
                        GlimDebugView.TargetDensity = Mathf.Max(target, 0.01f);
                        Legend(Low, $"{GlimDebugView.TargetDensity / 4f:0.##} texels per unit or less");
                        Legend(Middle, $"{GlimDebugView.TargetDensity:0.##} texels per unit");
                        Legend(High, $"{GlimDebugView.TargetDensity * 4f:0.##} texels per unit or more");
                        break;
                    case GlimDebugMode.TexelStretch:
                        Legend(Middle, "Square texels");
                        Legend(High, "4 times longer or more");
                        Legend(Color.magenta, "No area, collapsed charts");
                        break;
                }

                GlimDebugView.Checker = EditorGUILayout.Toggle(new GUIContent("Checker", "Squares aligned to the lightmap texels"), GlimDebugView.Checker);
                if (GlimDebugView.Checker)
                {
                    GlimDebugView.CheckerSize = EditorGUILayout.IntPopup(new GUIContent("Checker Size", "Size of a square in lightmap texels"), GlimDebugView.CheckerSize, CheckerSizeNames, CheckerSizes);
                }

                GlimDebugView.Msaa = EditorGUILayout.IntPopup(
                    new GUIContent("MSAA", "Only for the debug view, independent of the project settings. Use the same as the project to see the same leaks at the edges of triangles"),
                    GlimDebugView.Msaa, MsaaNames, MsaaSamples);

                GlimDebugView.Centroid = EditorGUILayout.Toggle(
                    new GUIContent("Centroid", "Centroid interpolation for the lightmap UVs. Without it, partially covered pixels at the edges of triangles can read texels outside of the chart with MSAA"),
                    GlimDebugView.Centroid);

                GlimDebugView.Dither = EditorGUILayout.Toggle(
                    new GUIContent("Dither", "Adds noise smaller than an 8 bit step to hide banding"),
                    GlimDebugView.Dither);

                if (LightmapSettings.lightmaps.Length == 0)
                {
                    GUILayout.Label("No baked lightmaps", EditorStyles.miniLabel);
                }
            }

            if (EditorGUI.EndChangeCheck())
            {
                GlimDebugView.SavePrefs();
                SceneView.RepaintAll();
            }
            EditorGUIUtility.labelWidth = labelWidth;
        }

        static void FilteringField()
        {
            GlimDebugView.Filtering = (GlimDebugFiltering)EditorGUILayout.EnumPopup("Filtering", GlimDebugView.Filtering);
        }
    }
}
