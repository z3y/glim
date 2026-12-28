#if UNITY_EDITOR
using System;
using UnityEngine;
using UnityEngine.Serialization;

namespace Glim
{
    public enum LightmapSaveFormat : int
    {
        EXR = 0,
        Asset = 1,
    }

    public enum UVPackingType : int
    {
        None = 0,
        ScaleOffset = 1,
        SplitCharts = 2,
    }

    // Must match bindings.rs. Off and OpenImageDenoise have the values of the bool this was before.
    public enum Denoiser : byte
    {
        Off = 0,
        OpenImageDenoise = 1,
        Glim = 2,
    }

    public enum Resolution : uint
    {
        _64 = 64,
        _128 = 128,
        _256 = 256,
        _512 = 512,
        _1024 = 1024,
        _2048 = 2048,
        _4096 = 4096,
        _8192 = 8192
    }

    [CreateAssetMenu(menuName = "Glim/Lightmap Group")]
    public class GlimLightmapGroup : ScriptableObject
    {
        public Resolution resolution = Resolution._2048;
        public uint Width => (uint)resolution;
        public uint Height => (uint)resolution;

        [Tooltip(
@"None:
Use UVs directly from the mesh without any packing. Useful for manually creating the lightmap atlas in external software.

ScaleOffset:
Packs UVs by offsetting and scaling the entire mesh similar to the built-in lightmapper. This mode requires the mesh to have enough padding between the charts the model importer generated.

SplitCharts:
Highest Quality UV packing. Each mesh is split into multiple charts and allows individual UV islands to get packed separately and more efficiently. Only works with static batching.
Generated UV Meshes are stored in the Lighting Data Asset file itself, which Unity applies at runtime. At build time these UVs get merged into the statically batched mesh, without taking up additional memory.
Renderers that aren't Batching Static or use a shader with DisableBatching fall back to ScaleOffset. GPU instanced materials are fine, static batching takes precedence.

Individual renderers can override ScaleOffset/SplitCharts with Glim Renderer Settings, both modes can be mixed in one group.
")]
        public UVPackingType packingType = UVPackingType.ScaleOffset;

        [Tooltip("How much the world space size of a mesh affects the scale of the UVs in the lightmap")]
        [Range(0.0f, 1.0f)] public float scaleExponent = 0.8f;
        [Tooltip("Number of attempts to find the largest UV scale that still fits, stops early once it is found")]
        [Range(10, 30)] public uint packingIterations = 10;
        [Tooltip(
@"Collapses charts that are up to 1 texel wide or high to a single row, column or texel. They are sampled exactly in the center where bilinear filtering can't read the texels around them, so they don't need any margin and leave more space for the other charts. With bicubic Lightmap Filtering enabled on the Glim Lightmapper they need a margin of 1 texel.

Lightmap compression works in blocks of 4x4 texels, colors of collapsed charts next to each other can bleed when it's enabled.
")]
        public bool collapseCharts = false;
        [HideInInspector] public uint lightmapUVHash = 0;


        [Tooltip(@"Off:
Keeps the noise.

Open Image Denoise:
Denoises the finished lightmap. Has to be installed separately, otherwise it's skipped.

Glim:
Denoises each light bounce and type of light separately on the GPU while baking, by measuring how much noise there is. Keeps more detail in indirect light and contact shadows, and doesn't mix charts that are next to each other in the lightmap. No installation needed.
")]
        [FormerlySerializedAs("denoise")]
        public Denoiser denoiser = Denoiser.OpenImageDenoise;
        public bool fixSeams = true;
        public bool dilate = true;

        [Tooltip("When enabled the lightmap group will only be used temporarly during the bake, and discarded after without taking up any space. This allows renderers to contribute to lighting during bake, but use light probes or light volumes instead.")]
        public bool discard = false;
    }
}
#endif
