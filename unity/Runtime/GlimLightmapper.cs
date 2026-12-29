#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Glim
{
    public enum LightFalloffType : uint
    {
        Auto = 0,
        InverseSquare = 1,
        LegacyBIRP = 2,
    }

    // same values as the bool it replaced, scenes saved with it enabled load as BlockCompression
    public enum LeakDetection : uint
    {
        [InspectorName("Off")] Off = 0,
        [InspectorName("4x4 Block")] BlockCompression = 1,
        [InspectorName("Texel")] Bilinear = 2,
    }

    public enum LightmapFiltering : uint
    {
        Bilinear = 0,
        Bicubic = 1,
    }

    public enum LightmapMode : uint
    {
        NonDirectional = 0,
        DominantDirection = 1,
        MonoSH = 3,
    }

    public enum MonoSHDecode : uint
    {
        Linear = 0,
        Nonlinear = 1,
    }

    public enum MixedLightMode : uint
    {
        BakedIndirect = 0,
        // Subtractive = 1, // todo
        Shadowmask = 2,
    }

    public class GlimLightmapper : MonoBehaviour
    {
        [Tooltip(
@"- Non-Directional
Bakes a single diffuse lightmap texture.

- Dominant Direction
Bakes an additional directional lightmap that stores the dominant incoming light direction. Supports normal maps and improves directional lighting.

- Mono SH
Bakes two textures (L0 and Monochromatic luminance of L1). Produces higher-quality directional lighting than Dominant Direction, but requires a shader that supports it."
)]
        public LightmapMode lightmapMode = LightmapMode.NonDirectional;

        [Tooltip(
@"Only used by the Mono SH lightmap mode. Has to match the formula your shaders use, otherwise surfaces are too bright or too dark.

- Linear
L0 + dot(L1, normal).

- Nonlinear
For shaders with non-linear SH (Geomerics)."
)]
        public MonoSHDecode monoSHDecode = MonoSHDecode.Linear;

        [Tooltip(
@"How Mixed lights are baked.

- Baked Indirect
Only indirect light from Mixed lights is baked, direct light and shadows stay real time.

- Shadowmask
Also bakes the shadows of Mixed lights into a shadowmask texture and light probe occlusion.")]
        public MixedLightMode mixedMode = MixedLightMode.BakedIndirect;

        [Tooltip(
@"Distance falloff mode for point and spot lights. Directional lights have no falloff and are unaffected.

When using mixed lights this falloff should match the real time light for the current render pipeline (Auto), otherwise feel free to modify it.

- Auto
Picks the mode from the active render pipeline: InverseSquare when a render pipeline asset (URP) is assigned, LegacyBIRP when using the Built-In pipeline.

- Inverse Square
Physically based 1 / d² falloff, as used by URP. Intensity drops with the square of distance, and Range only acts as a smooth cutoff near the edge, so it doesn't change how bright the light looks.

- Legacy BIRP
The Built-In pipeline's older falloff: a hyperbolic curve of (distance / Range)², faded linearly to zero over the last stretch before Range. Range scales the whole curve, so a larger Range makes the light noticeably brighter than with inverse-square."
)]
        public LightFalloffType lightFalloff = LightFalloffType.Auto;

        [Space]
        [Tooltip("Number of direct samples, affects direct light from point, spot and directional lights")]
        public uint directLightSamples = 64;

        [Tooltip("Number of direct samples, affects emissive materials, area lights, the light tree and skybox")]
        public uint directEmissionSamples = 512;

        [Tooltip("Only affects bounced light")]
        public uint indirectSamples = 512;

        [Tooltip("Number of indirect light bounces. Each bounce after the first uses half the samples of the previous one")]
        public uint bounces = 5;

        [Tooltip(
@"Builds a light tree over emissive mesh triangles and samples them directly (next event estimation),
combined with BSDF sampling through multiple importance sampling.
Greatly reduces noise from emissive meshes, especially small or bright ones, in scenes with many emissive triangles.
Affects lightmaps, light probes and light volumes.")]
        public bool lightTree = true;

        [Space]
        [Tooltip("Scales bounced light")]
        [Range(0.0f, 5.0f)] public float indirectMultiplier = 1.0f;

        [Tooltip("Scales the baked light of all emissive materials. Can also be set per renderer with the Glim Renderer Settings component")]
        public float emissiveMultiplier = 1.0f;

        [Tooltip("Applies Ambient Occlusion to indirect lighting. Direct light and emissive materials are unaffected.")]
        [Range(0.0f, 1.0f)] public float ambientOcclusion = 0.0f;

        [Tooltip("Maximum distance at which geometry contributes to Ambient Occlusion")]
        public float ambientOcclusionRange = 1.0f;

        [Space]
        [Tooltip("Minimum texel coverage of a triangle. Texels covered by only one triangle are always kept. Lower threshold uses slightly more memory.")]
        [Range(0.0f, 1.0f)] public float coverageMinThreshold = 0.05f;

        [Tooltip("Maximum number of triangles sampled in a lightmap texel. They are sorted by coverage, ones above this number get discarded. The samples of the texel are split between them by coverage, so a higher number uses slightly more memory, but doesn't trace more rays.")]
        [Range(1, 32)] public uint coverageMaxSamples = 4;

        [Tooltip("Jitter barycentrics inside a triangle per sample.")]
        public bool antiAliasing = true;

        [Tooltip(
@"Moves texels that are inside geometry to the closest visible surface, so they don't darken the texels next to them.
4x4 Block: for BC6H and BC7, which compress 4x4 texels together, so one dark texel affects the whole block.
Texel: only where the texel itself is visible, for uncompressed formats and shared exponent.
Off: no test, texels inside geometry stay dark.")]
        public LeakDetection leakDetection = LeakDetection.BlockCompression;

        [Tooltip(
@"The filtering your shaders sample lightmaps with. Doesn't change how they are sampled, shaders have to support bicubic filtering.

Bilinear: reads 2x2 texels, the default in Unity.
Bicubic: reads 4x4 texels, so charts need 2 texels more on each axis, otherwise light from the ones next to them leaks in. The space is taken from all charts, the texel density is a bit lower.

Applies to all lightmap groups. Seams are also fixed for the selected filtering.")]
        public LightmapFiltering lightmapFiltering = LightmapFiltering.Bilinear;

        [Space]
        [Tooltip("Number of samples per light probe")]
        public uint lightProbeSamples = 4096;

        [Tooltip(
@"Jitter light probe samples by defined radius in meters.
Probe positions are also moved outside of geometry defined by this radius.
Automatically applied to light volumes based on texel size."
)]
        public float lightProbeRadius = 0.05f;

        [Tooltip("Applies Lanczos windowing function to the direct light in light probes to reduce ringing")]
        public bool lightProbeDeringing = false;

        [Tooltip("Strength of the deringing, only used when Light Probe Deringing is enabled")]
        [Range(0.0f, 1.0f)] public float deringingIntensity = 0.5f;

        [Space]
        [Tooltip("Automatically bake reflection probes too after the bake is complete")]
        public bool bakeReflectionProbes = true;

        [Tooltip("Temporarly increases reflection probe resolution by 2x and downsamples on the imported cubemap")]
        public bool reflectionProbesSuperSampling = false;

        [Tooltip("Creates a mesh for each light visible in reflection probes, based on the shadow radius, area size or directional angle")]
        public bool reflectionProbesSpecular = false; // todo URP Shader

        [Space]
        [Tooltip(
@"Use fast hardware accelerated ray tracing if the GPU supports it (Vulkan RayQueries).
Automatically fallbacks to software CWBVH ray tracing when not avaliable.")]
        public bool hardwareRayTracing = true;

        [Tooltip(
@"Texels next to each other trace rays in similar directions at the same time, which is faster, especially with the software BVH (Hardware Ray Tracing off or not supported). Affects bounced light, emissive materials and the skybox in lightmaps.
Every texel still uses evenly distributed directions, only their order changes. Not used with less than 32 samples, and it has no effect on light probes and the preview.")]
        public bool coherentRays = false;

        [Tooltip("Play a sound when bake finishes or fails.")]
        public bool playBakeCompletionSound = false;

        // todo this has bugs
        [Tooltip("(Experimental)\nHashes mesh data in order to skip uv packing if no changes are detected.")]
        [NonSerialized] public bool enableUVCache = false;

        [Space]
        public GlimLightmapGroup group;

        [MenuItem("Tools/Glim/Bake")]
        public static void CreateLightmapBaker()
        {
            var scene = SceneManager.GetActiveScene();
            var roots = scene.GetRootGameObjects();

            var baker = roots.SelectMany(x => x.GetComponentsInChildren<GlimLightmapper>()).FirstOrDefault();
            if (!baker)
            {
                var go = new GameObject("Glim Lightmapper")
                {
                    tag = "EditorOnly"
                };

                go.transform.SetSiblingIndex(0);

                baker = go.AddComponent<GlimLightmapper>();

                var group = ScriptableObject.CreateInstance<GlimLightmapGroup>();
                baker.group = group;
                EditorUtility.SetDirty(baker);

                var scenePath = scene.path;
                string sceneName = scene.name;
                string outputFolder = Path.Combine(Path.GetDirectoryName(scenePath), sceneName);

                string assetPath = Path.Combine(outputFolder, $"{scene.name} Lightmap Group.asset");

                if (!AssetDatabase.IsValidFolder(outputFolder))
                {
                    AssetDatabase.CreateFolder(Path.GetDirectoryName(scenePath), sceneName);
                }


                AssetDatabase.CreateAsset(group, assetPath);
            }

            Selection.activeGameObject = baker.gameObject;
        }
    }


}
#endif
