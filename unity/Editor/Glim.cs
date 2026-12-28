using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace Glim
{
    public class BakeContextGroup
    {
        public Color32[] albedo;
        public byte[] emission;
        public Bindings.LightmapSettings settings;
        public GlimLightmapGroup groupAsset;

        public string diffuseGuid = GUID.Generate().ToString();
        public string directionalGuid = GUID.Generate().ToString();
        public string shadowmaskGuid = GUID.Generate().ToString();

        public BakeContextGroup(GlimLightmapGroup group, IList<Renderer> renderers, Dictionary<Renderer, OutputUVs> outputUVs)
        {
            groupAsset = group;

            settings = new Bindings.LightmapSettings(group);

            using var metaAlbedo = new MetaTexture((int)settings.width, MetaTexture.AtlasType.Albedo);
            using var metaEmission = new MetaTexture((int)settings.width, MetaTexture.AtlasType.Emission);

            // Conservative (expanded) meshes are shared by both atlases so each is built once.
            // Disposed after the readbacks below complete, so the GPU is done with them.
            using var conservativeMeshes = new ConservativeMeshCache((int)settings.width);

            // The two atlases are independent, so issue both readbacks before blocking on
            // either and let them overlap rather than stalling on each in turn.
            var albedoRequest = metaAlbedo.CreateAtlas(renderers, MetaTexture.AtlasType.Albedo, conservativeMeshes, outputUVs);
            var emissionRequest = metaEmission.CreateAtlas(renderers, MetaTexture.AtlasType.Emission, conservativeMeshes, outputUVs);

            albedoRequest.WaitForCompletion();
            emissionRequest.WaitForCompletion();

            albedo = albedoRequest.GetData<Color32>().ToArray();
            emission = emissionRequest.GetData<byte>().ToArray();

            // var albedoAtlas = new Texture2D((int)settings.width, (int)settings.height, TextureFormat.ARGB32, 1, true);
            // albedoAtlas.SetPixels32(albedo);
            // AssetDatabase.CreateAsset(albedoAtlas, "Assets/AbledoAtlas.asset");
            // var emissionAtlas = new Texture2D((int)settings.width, (int)settings.height, TextureFormat.RGBAFloat, 1, true);
            // emissionAtlas.SetPixels(emission);
            // AssetDatabase.CreateAsset(emissionAtlas, "Assets/EmissionAtlas.asset");


            // var albedoAtlas = new Texture2D((int)settings.width, (int)settings.height, TextureFormat.ARGB32, 1, true);
            // albedoAtlas.SetPixels32(albedo);
            // var albedoBytes = albedoAtlas.EncodeToTGA();
            // File.WriteAllBytes("Assets/AbledoAtlas.tga", albedoBytes);

            // Debug.Log($"Group width: {settings.width}, height:{settings.height}");
        }

        public BakeContextGroup(GlimLightmapGroup group, Terrain terrain)
        {
            groupAsset = group;

            settings = new Bindings.LightmapSettings(group);

            using var metaAlbedo = new TerrainMetaTexture((int)settings.width);
            albedo = metaAlbedo.CreateAtlas(terrain);
            emission = new byte[group.Width * group.Height * 4];
        }

        public void ClearPixels()
        {
            albedo = new Color32[0];
            emission = new byte[0];
        }
    }

    public class LightProbeVolumeData
    {
        public int id;
        public int indexStart;
        public Vector3Int resolution;
    }

    public struct CookiePixelsData
    {
        public Color32[] pixels;
        public uint width;
        public uint height;
    }

    public class BakeContext
    {
        public List<Bindings.Light> bakeLights = new();
        public List<Light> unityLights = new();
        public List<CookiePixelsData> cookies = new();
        public List<BakeContextGroup> groups = new();

        public List<Vector4> probePositions = new();
        public float lightProbeRadius;

        public List<LightProbeVolumeData> probeVolumes = new();

        public LightingDataAsset storage;
        public Scene scene;

        public bool reflectionProbesSuperSampling;
        public bool reflectionProbesSpecular;
        public bool bakeReflectionProbes;
        public uint lightFalloff;
        public bool playBakeCompletionSound;
        public string skyboxReflectionPath;

        public string outputDir;
        public LightmapMode lightmapMode;
        public MixedLightMode mixedMode;
        public bool isPreview;

        // skybox material capture, used for the skybox reflection
        public Color[] skyboxPixels;
        // environment lighting source (skybox, gradient or color), used for baking
        public Color[] ambientPixels;

        public static string GetOutputDir(Scene scene)
        {
            return Path.Combine(Path.GetDirectoryName(scene.path), scene.name);
        }

        /// <summary>
        /// BIRP doesn't have an inner angle, it's only used there with the additional light settings
        /// </summary>
        public static float GetSpotInnerPercent(Light light)
        {
            bool builtIn = GraphicsSettings.currentRenderPipeline == null;
            var glimLight = light.GetComponent<GlimAdditionalLightSettings>();
            if (builtIn && !(glimLight && glimLight.enabled))
            {
                return 80.0f;
            }
            return light.innerSpotAngle / light.spotAngle * 100.0f;
        }

        private static int GetDepth(Transform t)
        {
            int depth = 0;
            while (t.parent != null) { t = t.parent; depth++; }
            return depth;
        }

        /// <summary>
        /// Meshes and alpha textures are added to the app while collecting the scene, everything else in Bake.Start
        /// </summary>
        public BakeContext(IntPtr app, GlimLightmapper lightmapper, Bindings.GlimConfig config)
        {
            if (!Enum.IsDefined(typeof(LightmapMode), lightmapper.lightmapMode))
            {
                throw new InvalidOperationException("Lightmap Mode is set to an unknown value, select it again in the lightmapper settings.");
            }

            var exporter = new SceneExporter(app);

            this.lightmapMode = lightmapper.lightmapMode;
            this.reflectionProbesSuperSampling = lightmapper.reflectionProbesSuperSampling;
            this.reflectionProbesSpecular = lightmapper.reflectionProbesSpecular;
            this.lightFalloff = config.light_falloff;
            this.isPreview = config.is_preview;
            this.bakeReflectionProbes = lightmapper.bakeReflectionProbes;
            this.playBakeCompletionSound = lightmapper.playBakeCompletionSound;

            this.skyboxPixels = SkyboxCapture.Capture(SceneManager.GetActiveScene());
            this.ambientPixels = SkyboxCapture.CaptureAmbient(this.skyboxPixels);

            SerializedObject lda;
            if (!config.is_preview)
            {
                storage = LightingData.CreateAsset(SceneManager.GetActiveScene());
                lda = new SerializedObject(storage);
                LightingData.InspectorModeObject.SetValue(lda, InspectorMode.DebugInternal);
            }
            else
            {
                lda = null;
            }

            scene = SceneManager.GetActiveScene();
            var rootObjects = scene.GetRootGameObjects().Where(x => x.activeInHierarchy);

            this.outputDir = GetOutputDir(scene);
            if (!AssetDatabase.IsValidFolder(this.outputDir))
            {
                AssetDatabase.CreateFolder(Path.GetDirectoryName(scene.path), scene.name);
            }

            this.skyboxReflectionPath = Path.Combine(this.outputDir, "SkyboxReflection.exr");
            SkyboxCapture.SaveAsCubemapAsset(skyboxPixels, this.skyboxReflectionPath);

            var ftraceLightmaps = rootObjects.FirstOrDefault(x => x.gameObject.name == "!ftraceLightmaps");
            if (ftraceLightmaps != null)
            {
                // bakery is breaking directional lightmaps, need to remove this from scene
                // bakery always creates this object just by having the "Render Lightmap" window open
                // so make sure to close it and reopen the scene
                bool confirmed = EditorUtility.DisplayDialog("Remove bakery script", "Remove the hidden Bakery !ftraceLightmaps GameObject to prevent conflicts.", "Continue");
                if (confirmed)
                {
                    GameObject.DestroyImmediate(ftraceLightmaps.gameObject);
                    EditorSceneManager.MarkSceneDirty(scene);
                    rootObjects = scene.GetRootGameObjects().Where(x => x.activeInHierarchy);
                }
            }

            var lights = rootObjects.SelectMany(x => x.GetComponentsInChildren<Light>(false)).ToArray();

            var uniqueCookies = new List<Texture>();

            var addedLights = new List<Light>(lights.Length);
            foreach (var light in lights)
            {
                if (light.lightmapBakeType == LightmapBakeType.Realtime)
                {
                    continue;
                }

                bool mixed = light.lightmapBakeType == LightmapBakeType.Mixed;

                var gammaColor = light.color;
                if (light.useColorTemperature)
                {
                    Color temperature = Mathf.CorrelatedColorTemperatureToRGB(light.colorTemperature).gamma;
                    gammaColor *= temperature;
                }
                var linear = gammaColor.linear;

                var color = new Vector3(linear.r, linear.g, linear.b) * light.intensity;

                var lightType = Bindings.LightType.Directional;
                if (light.type == LightType.Directional)
                {
                    lightType = Bindings.LightType.Directional;
                }
                else if (light.type == LightType.Point)
                {
                    lightType = Bindings.LightType.Point;
                }
                else if (light.type == LightType.Rectangle)
                {
                    lightType = Bindings.LightType.Area;
                }
                else if (light.type == LightType.Disc)
                {
                    lightType = Bindings.LightType.Disc;
                }

                float radiusOrAngle = light.type == LightType.Directional ?
#if UNITY_6000_6_OR_NEWER
                    Mathf.Deg2Rad * light.shadowAngle : light.shapeRadius;
#else
                    Mathf.Deg2Rad * light.shadowAngle : light.shadowRadius;
#endif

                var l = new Bindings.Light
                {
                    ty = lightType,
                    position = light.transform.position,
                    direction = light.transform.forward,
                    up = light.transform.up,
                    range = light.range,
                    color = color,
                    shadow_radius_or_angle = radiusOrAngle,
                    mixed = light.lightmapBakeType == LightmapBakeType.Mixed ? (byte)1 : (byte)0,
                    cookie = uint.MaxValue,
                    cast_shadows = light.shadows == LightShadows.None ? (byte)0 : (byte)1,
                    occlusion_channel = -1,
                };


#if UNITY_6000_1_OR_NEWER
                l.area_or_cookie_size = light.cookieSize2D;
#else
                l.area_or_cookie_size = new Vector2(light.cookieSize, light.cookieSize);
#endif

                if (light.type == LightType.Spot)
                {
                    l.spot_outer = light.spotAngle;
                    l.ty = Bindings.LightType.Spot;
                    l.direction = -light.transform.forward;
                }
                if (light.type == LightType.Rectangle)
                {
                    l.direction = -light.transform.forward;
                    l.area_or_cookie_size = light.areaSize;
                }
                if (light.type == LightType.Disc)
                {
                    l.direction = -light.transform.forward;
                    l.area_or_cookie_size = new Vector2(light.areaSize.x, light.areaSize.x);
                }

                bool lightSupportsCookie = light.type == LightType.Spot ||
                    light.type == LightType.Directional ||
                    light.type == LightType.Point ||
                    light.type == LightType.Rectangle ||
                    light.type == LightType.Disc;

                if (light.cookie && lightSupportsCookie)
                {
                    if (uniqueCookies.Contains(light.cookie))
                    {
                        l.cookie = (uint)uniqueCookies.IndexOf(light.cookie);
                    }
                    else
                    {
                        uniqueCookies.Add(light.cookie);
                        l.cookie = (uint)uniqueCookies.Count - 1;
                    }
                }

                l.spot_inner_percent = GetSpotInnerPercent(light);

                var glimLight = light.GetComponent<GlimAdditionalLightSettings>();
                if (glimLight && glimLight.enabled)
                {
                    if ((light.type == LightType.Rectangle || light.type == LightType.Disc) && glimLight.areaCookie)
                    {
                        if (uniqueCookies.Contains(glimLight.areaCookie))
                        {
                            l.cookie = (uint)uniqueCookies.IndexOf(glimLight.areaCookie);
                        }
                        else
                        {
                            uniqueCookies.Add(glimLight.areaCookie);
                            l.cookie = (uint)uniqueCookies.Count - 1;
                        }
                    }
                }


                addedLights.Add(light);
                bakeLights.Add(l);
            }

            foreach (var cookie in uniqueCookies)
            {
                if (cookie is Texture2D tex)
                {
                    var pixels = GetPixels32(tex);
                    cookies.Add(new CookiePixelsData()
                    {
                        pixels = pixels,
                        width = (uint)tex.width,
                        height = (uint)tex.height,
                    });
                }
                else if (cookie is Cubemap cube)
                {
                    var pixels = CubemapToOctahedralPixels(cube, out int size);
                    cookies.Add(new CookiePixelsData
                    {
                        pixels = pixels,
                        width = (uint)size,
                        height = (uint)size,
                    });
                }
            }


            this.mixedMode = lightmapper.mixedMode;
            var mixedMode = lightmapper.mixedMode switch
            {
                MixedLightMode.BakedIndirect => MixedLightingMode.IndirectOnly,
                // MixedLightMode.Subtractive => MixedLightingMode.Subtractive,
                MixedLightMode.Shadowmask => MixedLightingMode.Shadowmask,
                _ => MixedLightingMode.IndirectOnly,
            };

            unityLights = addedLights;
            var lightsArray = addedLights.ToArray();
            List<int> occlusionChannels = new();
            if (mixedMode == MixedLightingMode.Shadowmask)
            {
                occlusionChannels = ShadowMaskChannelAssigner.Assign(lightsArray);
            }

            if (!config.is_preview)
            {
                var lightsProp = lda.FindProperty("m_Lights");
                var lightsOutputsProp = lda.FindProperty("m_LightBakingOutputs");
                Debug.Assert(lightsProp != null);
                Debug.Assert(lightsOutputsProp != null);

                lightsProp.arraySize = lightsArray.Length;
                lightsOutputsProp.arraySize = lightsArray.Length;
                for (int lightIndex = 0; lightIndex < lightsArray.Length; lightIndex++)
                {
                    var light = lightsArray[lightIndex];
                    var outputElement = lightsOutputsProp.GetArrayElementAtIndex(lightIndex);
                    var ids = lightsProp.GetArrayElementAtIndex(lightIndex);

                    int occlusionChannel = -1;
                    if (occlusionChannels.Count > 0)
                    {
                        occlusionChannel = occlusionChannels[lightIndex];
                        var l = bakeLights[lightIndex];
                        l.occlusion_channel = (sbyte)occlusionChannel;
                        bakeLights[lightIndex] = l;
                    }

                    // matches m_ProbeOcclusionLightIndex in the probes m_BakedLightOcclusion
                    outputElement.FindPropertyRelative("probeOcclusionLightIndex").intValue = occlusionChannel == -1 ? -1 : lightIndex;
                    outputElement.FindPropertyRelative("occlusionMaskChannel").intValue = occlusionChannel;

                    var mixedLightingMode = mixedMode;

                    if (occlusionChannel == -1)
                    {
                        mixedLightingMode = MixedLightingMode.IndirectOnly;
                    }

                    var mode = outputElement.FindPropertyRelative("lightmapBakeMode");
                    mode.FindPropertyRelative("lightmapBakeType").intValue = (int)light.lightmapBakeType;
                    mode.FindPropertyRelative("mixedLightingMode").intValue = (int)mixedLightingMode;

                    outputElement.FindPropertyRelative("isBaked").boolValue = true;

                    var soi = LightingData.ObjectToSOI(light);

                    ids.Next(true);
                    ids.longValue = soi.MainLFID;
                    ids.Next(false);
                    ids.longValue = soi.PrefabLFID;
                }
            }


            var allSelectors = rootObjects
                .SelectMany(x => x.GetComponentsInChildren<GlimLightmapGroupSelector>(false))
                .Where(x => x.enabled)
                .ToArray();

            Array.Sort(allSelectors, (a, b) => GetDepth(b.transform).CompareTo(GetDepth(a.transform)));

            // Only LOD0 gets baked. Lower LODs share the LOD0 uv space: they get the same lightmap
            // and scale offset as the LOD0 renderer they belong to, so LOD0 can't use split charts.
            var lodGroups = rootObjects.SelectMany(x => x.GetComponentsInChildren<LODGroup>(false));
            var lowerLods = new Dictionary<MeshRenderer, List<MeshRenderer>>(); // LOD0 -> lower LODs
            var lowerLodSet = new HashSet<MeshRenderer>();
            foreach (var lodGroup in lodGroups)
            {
                var lods = lodGroup.GetLODs();
                if (lods.Length < 2) continue;

                var lod0 = lods[0].renderers.OfType<MeshRenderer>().ToArray();

                for (int i = 1; i < lods.Length; i++)
                {
                    var lodRenderers = lods[i].renderers.OfType<MeshRenderer>().ToArray();
                    for (int j = 0; j < lodRenderers.Length; j++)
                    {
                        var mr = lodRenderers[j];
                        if (!mr || lod0.Contains(mr)) continue;

                        // always excluded from the bake, even without a LOD0 to share with
                        lowerLodSet.Add(mr);

                        if (lod0.Length == 0) continue;

                        // match renderers by index when LOD0 has several of them
                        var parent = lod0[Mathf.Min(j, lod0.Length - 1)];
                        if (!parent) continue;

                        if (!lowerLods.TryGetValue(parent, out var list))
                        {
                            list = new List<MeshRenderer>();
                            lowerLods[parent] = list;
                        }
                        list.Add(mr);
                    }
                }
            }

            var groupMap = new Dictionary<GlimLightmapGroup, List<MeshRenderer>>();
            var claimed = new HashSet<MeshRenderer>();

            foreach (var selector in allSelectors)
            {
                if (selector.group == null) continue;

                var renderers = selector.GetComponentsInChildren<MeshRenderer>(false)
                    .Where(x => !lowerLodSet.Contains(x) && Glim.IsLightmapStatic(x));

                foreach (var r in renderers)
                {
                    if (claimed.Add(r))
                    {
                        if (!groupMap.TryGetValue(selector.group, out var list))
                        {
                            list = new List<MeshRenderer>();
                            groupMap[selector.group] = list;
                        }
                        list.Add(r);
                    }
                }
            }

            var allRenderers = rootObjects.SelectMany(x => x.GetComponentsInChildren<MeshRenderer>(false));

            var unclaimedRenderers = new List<MeshRenderer>();
            foreach (var r in allRenderers)
            {
                if (claimed.Contains(r) || lowerLodSet.Contains(r))
                {
                    continue;
                }

                if (Glim.IsLightmapStatic(r))
                {
                    unclaimedRenderers.Add(r);
                }
            }
            var globalGroup = lightmapper.group == null ? ScriptableObject.CreateInstance<GlimLightmapGroup>() : lightmapper.group;
            if (unclaimedRenderers.Count > 0)
            {
                groupMap[globalGroup] = unclaimedRenderers;
            }

            uint groupIndex = 0;
            int mrDataOffset = 0;
            foreach (var (lightmapGroup, renderers) in groupMap)
            {
                var rendererArray = renderers.ToArray();
                // renderers with collapsed charts, they get these after the export
                var outputUVs = new Dictionary<Renderer, OutputUVs>();

                // var hashData = new uint[4];
                // hashData[0] = (uint)lightmapGroup.resolution;
                // hashData[2] = lightmapGroup.packingIterations;
                // hashData[3] = (uint)BitConverter.SingleToInt32Bits(lightmapGroup.scaleExponent);

                // var newHash = MeshHash.FromLightmapUV(rendererArray, hashData);

                // bool changed = lightmapGroup.lightmapUVHash != newHash;

                // if (!lightmapper.enableUVCache)
                // {
                //     changed = true;
                // }

                if (true)
                {
                    if (lightmapGroup.packingType == UVPackingType.ScaleOffset || lightmapGroup.packingType == UVPackingType.SplitCharts)
                    {
                        var sw = new Stopwatch();
                        sw.Start();

                        float worldScaleExponent = lightmapGroup.scaleExponent;
                        bool split = lightmapGroup.packingType == UVPackingType.SplitCharts;
                        var packer = UVPacking.uvpacker_create(lightmapGroup.Width, lightmapGroup.Height, lightmapGroup.packingIterations, split, lightmapGroup.collapseCharts, lightmapper.lightmapFiltering == LightmapFiltering.Bicubic, worldScaleExponent);
                        string progressTitle = $"Packing UVs (group {groupIndex + 1}/{groupMap.Count})";
                        try
                        {
                            // per renderer: true = split charts (uv mesh), false = scale offset
                            var rendererSplit = new bool[renderers.Count];
                            for (int rendererIndex = 0; rendererIndex < renderers.Count; rendererIndex++)
                            {
                                Renderer r = renderers[rendererIndex];
                                if (EditorUtility.DisplayCancelableProgressBar(progressTitle, $"Adding {r.name}", (float)rendererIndex / renderers.Count))
                                {
                                    throw new OperationCanceledException("UV packing cancelled");
                                }
                                // lower LODs reuse the LOD0 scale offset, so LOD0 can't be split
                                rendererSplit[rendererIndex] = !(r is MeshRenderer lodMr && lowerLods.ContainsKey(lodMr)) && Glim.UseSplitCharts(r, split);
                                var mf = r.GetComponent<MeshFilter>();
                                var t = r.GetComponent<Transform>();

                                var mesh = mf.sharedMesh;

                                bool hasUv0 = mesh.HasVertexAttribute(VertexAttribute.TexCoord0);
                                bool hasUv1 = mesh.HasVertexAttribute(VertexAttribute.TexCoord1);

                                var positions = mesh.vertices;
                                t.TransformPoints(positions); // todo slow, verts are transformed again later
                                var uvs = hasUv1 ? mesh.uv2 : mesh.uv;
                                var indices = mesh.triangles;
                                float scale = 1.0f;
                                if (r is MeshRenderer mr)
                                {
                                    scale = mr.scaleInLightmap;
                                }

                                unsafe
                                {
                                    fixed (Vector3* p = positions)
                                    fixed (Vector2* uv = uvs)
                                    fixed (int* i = indices)
                                    {
                                        var splitMode = rendererSplit[rendererIndex] ? UVPacking.SplitMode.Split : UVPacking.SplitMode.ScaleOffset;
                                        UVPacking.uvpacker_add_mesh_ex(packer, p, (uint)positions.Length, uv, (uint)uvs.Length, i, (uint)indices.Length, scale, (uint)rendererIndex, splitMode);
                                    }
                                }
                            }

                            bool cancelled = false;
                            UVPacking.ProgressCallback progressCallback = (iteration, iterationCount) =>
                            {
                                cancelled = EditorUtility.DisplayCancelableProgressBar(progressTitle, $"Iteration {iteration + 1}/{iterationCount}", (float)iteration / iterationCount);
                                return cancelled;
                            };

                            bool success = UVPacking.uvpacker_pack_progress(packer, progressCallback);
                            GC.KeepAlive(progressCallback);

                            if (cancelled)
                            {
                                throw new OperationCanceledException("UV packing cancelled");
                            }

                            if (!success)
                            {
                                throw new Exception("UV Packing failed, try increasing the lightmap resolution or packing iterations");
                            }

                            sw.Stop();
                            var elapsed = sw.ElapsedMilliseconds;

                            for (int rendererIndex = 0; rendererIndex < renderers.Count; rendererIndex++)
                            {
                                Renderer r = renderers[rendererIndex];

                                if (r is MeshRenderer mr)
                                {
                                    bool collapsed = UVPacking.uvpacker_has_collapsed_charts(packer, (uint)rendererIndex);

                                    if (rendererSplit[rendererIndex])
                                    {
                                        var uvs = UVPacking.GetMeshUvs(packer, (uint)rendererIndex, true);
                                        if (uvs != null)
                                        {
                                            var mf = r.GetComponent<MeshFilter>();
                                            var clone = Object.Instantiate(mf.sharedMesh);
                                            if (uvs.Length != clone.vertexCount)
                                            {
                                                Debug.LogError($"Uv packing failed for renderer {r.name}", r);
                                            }
                                            clone.name = "GlimUV_" + clone.name;
                                            clone.uv2 = uvs;
                                            mr.enlightenVertexStream = clone;
                                            mr.additionalVertexStreams = null;
                                            r.lightmapScaleOffset = new Vector4(1, 1, 0, 0);

                                            if (collapsed)
                                            {
                                                outputUVs[r] = new OutputUVs
                                                {
                                                    uvs = UVPacking.GetMeshUvs(packer, (uint)rendererIndex, false),
                                                    scaleOffset = r.lightmapScaleOffset,
                                                };
                                            }
                                        }
                                        else
                                        {
                                            Debug.LogError($"Uv packing failed for renderer {r.name}", r);
                                        }
                                    }
                                    else
                                    {
                                        mr.enlightenVertexStream = null;
                                        mr.additionalVertexStreams = null;

                                        var so = UVPacking.uvpacker_get_scale_offset(packer, (uint)rendererIndex, true);
                                        mr.lightmapScaleOffset = so;

                                        if (collapsed)
                                        {
                                            outputUVs[r] = new OutputUVs
                                            {
                                                scaleOffset = UVPacking.uvpacker_get_scale_offset(packer, (uint)rendererIndex, false),
                                            };
                                        }
                                    }
                                    EditorUtility.SetDirty(mr);
                                }

                            }

                            float coverage = UVPacking.uvpacker_get_coverage(packer);
                            float packingScale = UVPacking.uvpacker_get_packing_scale(packer);
                            Bake.bakeMessages.AppendLine($"Group {groupIndex} UVs packed in {elapsed}ms with {coverage * 100.0f}% coverage, scale {packingScale}");

                            // lightmapGroup.lightmapUVHash = newHash;
                            EditorUtility.SetDirty(lightmapper);
                        }
                        finally
                        {
                            EditorUtility.ClearProgressBar();
                            UVPacking.uvpacker_destroy(packer);
                        }
                    }
                    else
                    {
                        foreach (var r in renderers)
                        {
                            if (r is MeshRenderer mr)
                            {
                                mr.enlightenVertexStream = null;
                                mr.additionalVertexStreams = null;
                                EditorUtility.SetDirty(mr);
                            }
                            r.lightmapScaleOffset = new Vector4(1, 1, 0, 0);
                            EditorUtility.SetDirty(r);
                        }
                    }
                }
                // else
                // {
                //     Bake.bakeMessages.AppendLine($"Group {groupIndex} using cached lightmap UVs");
                // }

                groups.Add(new BakeContextGroup(lightmapGroup, rendererArray, outputUVs));
                exporter.AddRenderers(rendererArray, groupIndex, outputUVs);

                // everything that needs the area of collapsed charts is exported
                foreach (var (renderer, output) in outputUVs)
                {
                    if (output.uvs != null)
                    {
                        ((MeshRenderer)renderer).enlightenVertexStream.uv2 = output.uvs;
                    }
                    renderer.lightmapScaleOffset = output.scaleOffset;
                }

                // lower LODs aren't baked, they use the LOD0 lightmap and scale offset
                var savedRenderers = new List<MeshRenderer>(rendererArray);
                foreach (var lod0 in rendererArray)
                {
                    if (!lowerLods.TryGetValue(lod0, out var lodList)) continue;

                    foreach (var lod in lodList)
                    {
                        if (!Glim.IsLightmapStatic(lod)) continue;

                        lod.enlightenVertexStream = null;
                        lod.additionalVertexStreams = null;
                        lod.lightmapScaleOffset = lod0.lightmapScaleOffset;
                        EditorUtility.SetDirty(lod);
                        savedRenderers.Add(lod);
                    }
                }

                bool saveGroup = !(config.is_preview || lightmapGroup.discard);

                if (saveGroup)
                {
                    var rendererDataIds = lda.FindProperty("m_LightmappedRendererDataIDs");
                    var rendererData = lda.FindProperty("m_LightmappedRendererData");
                    rendererDataIds.arraySize += savedRenderers.Count;
                    rendererData.arraySize += savedRenderers.Count;

                    for (int i = 0; i < savedRenderers.Count; i++)
                    {
                        MeshRenderer mr = savedRenderers[i];
                        var scaleOffset = mr.lightmapScaleOffset;

                        var ids = rendererDataIds.GetArrayElementAtIndex(mrDataOffset + i);
                        var lmData = rendererData.GetArrayElementAtIndex(mrDataOffset + i);

                        var soi = LightingData.ObjectToSOI(mr);

                        ids.Next(true);
                        ids.longValue = soi.MainLFID;
                        ids.Next(false);
                        ids.longValue = soi.PrefabLFID;

                        lmData.FindPropertyRelative("lightmapIndex").intValue = (int)groupIndex;
                        lmData.FindPropertyRelative("lightmapST").vector4Value = scaleOffset;
                        lmData.FindPropertyRelative("lightmapSTDynamic").vector4Value = new Vector4(1, 1, 0, 0);

                        lmData.FindPropertyRelative("terrainDynamicUVST").vector4Value = scaleOffset;
                        lmData.FindPropertyRelative("terrainChunkDynamicUVST").vector4Value = scaleOffset;

                        lmData.FindPropertyRelative("lightmapIndexDynamic").intValue = 65535;

                        var uvMeshProp = lmData.FindPropertyRelative("uvMesh");
                        if (lightmapGroup.packingType != UVPackingType.None && mr.enlightenVertexStream)
                        {
                            Mesh uvMesh = mr.enlightenVertexStream;
                            AssetDatabase.AddObjectToAsset(uvMesh, lda.targetObject);
                            uvMeshProp.objectReferenceValue = uvMesh;
                        }
                        else
                        {
                            uvMeshProp.objectReferenceValue = null;
                        }
                    }

                    mrDataOffset = rendererData.arraySize;
                }

                groupIndex++;
            }

            var terrains = rootObjects
                .SelectMany(x => x.GetComponentsInChildren<Terrain>(false))
                .Where(t => t.enabled && t.gameObject.activeInHierarchy
                    && GameObjectUtility.GetStaticEditorFlags(t.gameObject).HasFlag(StaticEditorFlags.ContributeGI));

            foreach (var terrain in terrains)
            {
                var data = terrain.terrainData;
                if (data == null) continue;

                Vector4 scaleOffset = new(1, 1, 0, 0);

                terrain.lightmapScaleOffset = scaleOffset;
                EditorUtility.SetDirty(terrain);

                Vector3 position = terrain.transform.position;

                var mesh = TerrainExporter.GenerateMesh(data, position, step: 4);

                GlimLightmapGroup terrainGroup = null;
                var selector = terrain.GetComponent<GlimLightmapGroupSelector>();
                if (selector && selector.group)
                {
                    terrainGroup = selector.group;
                }
                else
                {
                    terrainGroup = ScriptableObject.CreateInstance<GlimLightmapGroup>();
                }
                terrainGroup.packingType = UVPackingType.None;
                EditorUtility.SetDirty(terrainGroup);

                groups.Add(new BakeContextGroup(terrainGroup, terrain));

                exporter.AddTerrain(mesh, data.holesTexture, groupIndex);
                GameObject.DestroyImmediate(mesh);

                if (!config.is_preview)
                {
                    var rendererDataIds = lda.FindProperty("m_LightmappedRendererDataIDs");
                    var rendererData = lda.FindProperty("m_LightmappedRendererData");
                    rendererDataIds.arraySize += 1;
                    rendererData.arraySize += 1;
                    int lastIndex = rendererData.arraySize - 1;

                    var ids = rendererDataIds.GetArrayElementAtIndex(lastIndex);
                    var lmData = rendererData.GetArrayElementAtIndex(lastIndex);

                    var soi = LightingData.ObjectToSOI(terrain);

                    ids.Next(true);
                    ids.longValue = soi.MainLFID;
                    ids.Next(false);
                    ids.longValue = soi.PrefabLFID;

                    lmData.FindPropertyRelative("lightmapIndex").intValue = (int)groupIndex;
                    lmData.FindPropertyRelative("lightmapST").vector4Value = scaleOffset;
                    lmData.FindPropertyRelative("lightmapSTDynamic").vector4Value = scaleOffset;
                    lmData.FindPropertyRelative("terrainDynamicUVST").vector4Value = scaleOffset;
                    lmData.FindPropertyRelative("terrainChunkDynamicUVST").vector4Value = scaleOffset;
                    lmData.FindPropertyRelative("lightmapIndexDynamic").intValue = 65535;
                    lmData.FindPropertyRelative("uvMesh").objectReferenceValue = null;
                }

                groupIndex++;
            }

            if (groupIndex <= 0)
            {
                throw new InvalidOperationException("No static objects or lightmap groups found.");
            }

            if (!lightmapper.group)
            {
                ScriptableObject.DestroyImmediate(globalGroup);
            }

            float defaultProbeRadius = lightmapper.lightProbeRadius;
            this.lightProbeRadius = defaultProbeRadius;

            if (!config.is_preview)
            {
                var lightProbesRef = lda.FindProperty("m_LightProbes").objectReferenceValue;
                using var probesSo = new SerializedObject(lightProbesRef);
                LightingData.InspectorModeObject.SetValue(probesSo, InspectorMode.DebugInternal);
                var probePositions = probesSo.FindProperty("m_Data").FindPropertyRelative("m_Positions");
                int probesCount = probePositions.arraySize;

                for (int i = 0; i < probesCount; i++)
                {
                    var element = probePositions.GetArrayElementAtIndex(i);
                    var probe = (Vector4)element.vector3Value;
                    probe.w = defaultProbeRadius;
                    this.probePositions.Add(probe);
                }

                lda.ApplyModifiedPropertiesWithoutUndo();
                lda.Dispose();
            }

            // Debug.Log($"Lights: {sceneLights.Count}");
            // Debug.Log($"LightProbes: {this.probePositions.Count}");
        }

        public static Color32[] GetPixels32(Texture2D texture)
        {
            if (texture.isReadable)
            {
                return texture.GetPixels32();
            }

            RenderTexture render_texture = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGB32);

            Graphics.Blit(texture, render_texture);

            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = render_texture;

            Texture2D readable = new Texture2D(texture.width, texture.height, TextureFormat.RGBA32, false);

            readable.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0);

            readable.Apply();

            Color32[] pixels = readable.GetPixels32();

            Object.DestroyImmediate(readable);

            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(render_texture);

            return pixels;
        }

        // Keeps only the last channel: 1 comp -> R, 2 -> G, 4 -> A.
        // 3 comps (RGB) has no alpha, so it returns 1.0 (opaque).
        // Accepts RenderTexture too (e.g. terrain holes, R8 unorm where 1 = solid, 0 = hole).
        public static byte[] GetAlphaPixels(Texture texture)
        {
            int components = (int)GraphicsFormatUtility.GetComponentCount(texture.graphicsFormat);
            bool alpha8 = texture is Texture2D t2 && t2.format == TextureFormat.Alpha8; // samples as (1,1,1,a)

            Color[] pixels;
            if (texture is Texture2D { isReadable: true } readableTex)
            {
                pixels = readableTex.GetPixels();
            }
            else
            {
                // RenderTexture or non-readable Texture2D: blit to a float RT and read back
                var rt = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
                Graphics.Blit(texture, rt);

                var previous = RenderTexture.active;
                RenderTexture.active = rt;

                var readable = new Texture2D(texture.width, texture.height, TextureFormat.RGBAFloat, false, true);
                readable.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0);
                pixels = readable.GetPixels();

                Object.DestroyImmediate(readable);
                RenderTexture.active = previous;
                RenderTexture.ReleaseTemporary(rt);
            }

            var result = new byte[pixels.Length];
            for (int i = 0; i < pixels.Length; i++)
            {
                float a;
                if (alpha8) a = pixels[i].a;
                else switch (components)
                    {
                        case 1: a = pixels[i].r; break;
                        case 2: a = pixels[i].g; break;
                        case 4: a = pixels[i].a; break;
                        default: a = 1.0f; break;
                    }
                result[i] = (byte)Mathf.RoundToInt(Mathf.Clamp01(a) * 255f);
            }
            return result;
        }

        static Material cubeToOctahedralMat;
        public static Color32[] CubemapToOctahedralPixels(Cubemap cube, out int size)
        {
            if (!cubeToOctahedralMat)
            {
                cubeToOctahedralMat = AssetDatabase.LoadAssetAtPath<Material>("Packages/io.github.z3y.glim/Editor/CubemapToOctahedral.mat");
            }

            size = Mathf.Clamp(cube.width * 2, 64, 2048);

            cubeToOctahedralMat.SetTexture("_Cube", cube);

            RenderTexture rt = RenderTexture.GetTemporary(size, size, 0, RenderTextureFormat.ARGB32);
            Graphics.Blit(null, rt, cubeToOctahedralMat);

            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = rt;

            Texture2D readable = new Texture2D(size, size, TextureFormat.RGBA32, false);
            readable.ReadPixels(new Rect(0, 0, size, size), 0, 0);
            readable.Apply();

            Color32[] pixels = readable.GetPixels32();

            Object.DestroyImmediate(readable);
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(rt);

            cubeToOctahedralMat.SetTexture("_Cube", null);

            return pixels;
        }
    }



    public class Glim
    {
        // Whether a renderer gets split charts (uv mesh) or a single scale offset, given the group default.
        public static bool UseSplitCharts(Renderer renderer, bool groupSplit)
        {
            var settings = renderer.GetComponent<GlimRendererSettings>();
            var mode = settings ? settings.uvPacking : GlimUVPackingOverride.Group;

            if (mode == GlimUVPackingOverride.ScaleOffset) return false;
            if (mode == GlimUVPackingOverride.SplitCharts) return true;
            if (!groupSplit) return false;

            // the uv mesh only gets applied through static batching
            if (!GameObjectUtility.GetStaticEditorFlags(renderer.gameObject).HasFlag(StaticEditorFlags.BatchingStatic)) return false;

            // static batching takes precedence over gpu instancing, but shaders with the DisableBatching tag
            // skip static batching and would never get the uv mesh
            foreach (var mat in renderer.sharedMaterials)
            {
                if (!mat) continue;
                var disableBatching = mat.GetTag("DisableBatching", false, "False");
                if (!disableBatching.Equals("False", System.StringComparison.OrdinalIgnoreCase)) return false;
            }

            return true;
        }

        public static bool IsLightmapStatic(MeshRenderer renderer)
        {
            if (!renderer.enabled)
            {
                return false;
            }

            var gameObject = renderer.gameObject;

            if (gameObject.activeInHierarchy == false)
            {
                return false;
            }

            if (!GameObjectUtility.GetStaticEditorFlags(gameObject).HasFlag(StaticEditorFlags.ContributeGI))
            {
                return false;
            }

            if (renderer.receiveGI != ReceiveGI.Lightmaps)
            {
                return false;
            }

            if (gameObject.transform is RectTransform)
            {
                return false;
            }

            if (renderer.scaleInLightmap == 0)
            {
                Debug.LogWarning($"Scale In Lightmap 0 not supported <a href=\"https://github.com/z3y/glim/issues/19\">(Read Issue #19)</a> GameObject {renderer.name} will not be baked.", renderer.gameObject);
                return false;
            }

            var filter = renderer.GetComponent<MeshFilter>();

            if (!filter)
            {
                return false;
            }

            var mesh = filter.sharedMesh;

            if (mesh == null)
            {
                return false;
            }

            var vertices = mesh.vertexCount;

            if (vertices <= 0)
            {
                return false;
            }

            if (mesh.subMeshCount <= 0)
            {
                return false;
            }

            bool hasUv0 = mesh.HasVertexAttribute(VertexAttribute.TexCoord0);
            bool hasUv1 = mesh.HasVertexAttribute(VertexAttribute.TexCoord1);

            if (!(hasUv0 || hasUv1))
            {
                Debug.LogError("Lightmap static mesh has no UV0 and no UV1.", mesh);
                return false;
            }

            if (!mesh.HasVertexAttribute(VertexAttribute.Normal))
            {
                Debug.LogError("Lightmap static mesh has no normals.", mesh);
                return false;
            }


            return true;
        }
    }
}
