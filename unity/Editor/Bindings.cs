using System;
using System.Runtime.InteropServices;
using System.Text;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using UnityEngine.Rendering;

namespace Glim
{
    public static class Bindings
    {
        public enum CoordinateSystem : uint
        {
            Default = 0,
            Unity = 1,
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct GlimConfig
        {
            public readonly CoordinateSystem coordinate_system;

            [MarshalAs(UnmanagedType.I1)] public readonly bool is_preview;
            [MarshalAs(UnmanagedType.I1)] public readonly bool vulkan_validation_layers;
            [MarshalAs(UnmanagedType.I1)] public readonly bool seams_debug;
            [MarshalAs(UnmanagedType.I1)] public readonly bool hardware_rt;
            public readonly uint throttle_preview_ms;
            public readonly int vulkan_device_index;
            public readonly LightmapSettings preview_settings;

            public readonly Vector3 camera_position;
            public readonly Vector3 camera_forward;

            public readonly uint probe_samples;
            public readonly uint light_falloff;

            [MarshalAs(UnmanagedType.I1)] public readonly bool light_tree;

            public readonly uint direct_light_samples;
            public readonly uint direct_emission_samples;
            public readonly uint indirect_samples;
            public readonly uint bounce_count;
            public readonly LightmapMode lightmap_mode;
            public readonly MonoSHDecode mono_sh_decode;

            public readonly float skybox_intensity;
            public readonly float indirect_intensity;
            public readonly float lightprobe_deringing;
            public readonly float emissive_multiplier;

            public readonly float ao_intensity;
            public readonly float ao_range;

            public readonly uint coverage_max_samples;
            public readonly float coverage_min_threshold;
            [MarshalAs(UnmanagedType.I1)] public readonly bool antialiasing;
            public readonly LeakDetection leak_detection;
            [MarshalAs(UnmanagedType.I1)] public readonly bool bicubic;
            [MarshalAs(UnmanagedType.I1)] public readonly bool coherent_rays;

            public GlimConfig(CoordinateSystem coordinate_system,
                               uint direct_light_samples,
                               uint direct_emission_samples,
                               uint indirect_samples,
                               uint bounce_count,
                               bool is_preview,
                               bool hardware_rt,
                               uint throttle_preview_ms,
                               LightmapSettings preview_settings,
                               Vector3 camera_position,
                               Vector3 camera_forward,
                               uint probe_samples,
                               LightFalloffType falloff,
                               bool light_tree,
                               LightmapMode lightmap_mode,
                               MonoSHDecode mono_sh_decode,
                               float skybox_intensity,
                               float indirect_intensity,
                               float lightprobe_deringing,
                               float emissive_multiplier,
                               float ao_intensity,
                               float ao_range,
                               uint coverage_max_samples,
                               float coverage_min_threshold,
                               bool antialiasing,
                               LeakDetection leak_detection,
                               bool bicubic,
                               bool coherent_rays
                               )
            {
                this.coordinate_system = coordinate_system;
                this.is_preview = is_preview;
                this.throttle_preview_ms = throttle_preview_ms;
                this.vulkan_device_index = VulkanDevice.SelectedIndex;
                this.preview_settings = preview_settings;
                this.camera_position = camera_position;
                this.camera_forward = camera_forward;
                this.probe_samples = probe_samples;
                this.direct_light_samples = direct_light_samples;
                this.direct_emission_samples = direct_emission_samples;
                this.indirect_samples = indirect_samples;
                this.bounce_count = bounce_count;
                this.hardware_rt = hardware_rt;
#if GLIM_DEV
                this.vulkan_validation_layers = true;
#else
                this.vulkan_validation_layers = false;
#endif
                this.seams_debug = false;
                this.light_tree = light_tree;
                this.lightmap_mode = lightmap_mode;
                this.mono_sh_decode = mono_sh_decode;
                this.lightprobe_deringing = lightprobe_deringing;

                this.skybox_intensity = skybox_intensity;
                this.indirect_intensity = indirect_intensity;
                this.emissive_multiplier = emissive_multiplier;

                this.ao_intensity = ao_intensity;
                this.ao_range = ao_range;

                this.coverage_max_samples = coverage_max_samples;
                this.coverage_min_threshold = coverage_min_threshold;
                this.antialiasing = antialiasing;
                this.leak_detection = leak_detection;
                this.bicubic = bicubic;
                this.coherent_rays = coherent_rays;

                this.light_falloff = GetLightFalloff(falloff);
            }

            public static uint GetLightFalloff(LightFalloffType falloff)
            {
                bool builtIn = GraphicsSettings.currentRenderPipeline == null;
                return falloff switch
                {
                    LightFalloffType.Auto => builtIn ? 1u : 0u,
                    LightFalloffType.InverseSquare => 0,
                    LightFalloffType.LegacyBIRP => 1,
                    _ => 0,
                };
            }
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct LightmapSettings
        {
            public readonly uint width;
            public readonly uint height;

            [MarshalAs(UnmanagedType.I1)] public readonly bool dilate;
            [MarshalAs(UnmanagedType.I1)] public readonly bool denoise;
            [MarshalAs(UnmanagedType.I1)] public readonly bool fix_seams;
            [MarshalAs(UnmanagedType.I1)] public readonly bool discard;

            public LightmapSettings(uint width, uint height, bool dilate, bool denoise, bool fix_seams, bool discard)
            {
                this.width = width;
                this.height = height;
                this.dilate = dilate;
                this.denoise = denoise;
                this.fix_seams = fix_seams;
                this.discard = discard;
            }

            public LightmapSettings(GlimLightmapGroup group) :
                this(group.Width, group.Height, group.dilate, group.denoise, group.fixSeams, group.discard)
            {
                return;
            }

        }

        const string DLL_NAME = "glim";

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr app_new(GlimConfig config, FfiString output_dir);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern unsafe uint app_list_vulkan_devices(byte* buffer, uint buffer_length);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_destroy(IntPtr app);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern uint app_add_mesh(IntPtr app, Mesh mesh);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_add_instance(IntPtr app, Instance instance, [In] InstanceMaterial[] materials, uint materials_count);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_add_probe(IntPtr app, Vector3 position, float radius);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_add_light(IntPtr app, Light light);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static unsafe extern void app_add_light_cookie(IntPtr app, Color32* pixels, uint pixels_length, uint width, uint height);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static unsafe extern void app_add_alpha_texture(IntPtr app, byte* pixels, uint pixels_length, uint width, uint height);

        [DllImport("glim", CallingConvention = CallingConvention.Cdecl)]
        internal static extern void app_set_skybox(IntPtr app, Color[] pixels, uint pixels_length, uint width, uint height);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static unsafe extern void app_add_lightmap_group(IntPtr app, LightmapSettings settings, byte* albedoPixels, uint albedoPixelsLength, byte* emissionPixels, uint emissionPixelsLength,
            FfiString diffuse_guid, FfiString directional_guid, FfiString shadowmask_guid);

        // running bake or preview, matches src/job.rs

        public enum JobState : uint
        {
            Running = 0,
            Done = 1,
            Cancelled = 2,
            Failed = 3,
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct JobStatus
        {
            public JobState state;
            public float progress;
        }

        // takes ownership of the app, it can't be used or destroyed after this
        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr app_start(IntPtr app, [MarshalAs(UnmanagedType.I1)] bool new_thread);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern JobStatus bake_poll(IntPtr job);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void bake_cancel(IntPtr job);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void bake_set_lights(IntPtr job, Light[] lights, uint count);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        static extern unsafe uint bake_copy_probes(IntPtr job, SHProbe* probes, uint capacity);

        // cancels the job if it's still running and waits for it
        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void bake_free(IntPtr job);

        public static unsafe SHProbe[] CopyProbes(IntPtr job)
        {
            var probes = new SHProbe[bake_copy_probes(job, null, 0)];
            fixed (SHProbe* ptr = probes)
            {
                bake_copy_probes(job, ptr, (uint)probes.Length);
            }
            return probes;
        }

        public enum LogType : uint
        {
            Info = 0,
            Error = 1,
        }

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        static extern unsafe int app_next_log(out LogType type, byte* buffer, uint capacity);

        static readonly byte[] LogBuffer = new byte[16 * 1024];

        // removes the oldest message, false if there are none
        public static unsafe bool NextLog(out LogType type, out string message)
        {
            fixed (byte* buffer = LogBuffer)
            {
                int length = app_next_log(out type, buffer, (uint)LogBuffer.Length);
                message = length < 0 ? null : Encoding.UTF8.GetString(buffer, length);
                return length >= 0;
            }
        }

        // preview, matches src/preview.rs and src/preview_external.rs

        [Flags]
        public enum PreviewKeys : uint
        {
            None = 0,
            Forward = 1 << 0,
            Back = 1 << 1,
            Left = 1 << 2,
            Right = 1 << 3,
            Down = 1 << 4,
            Up = 1 << 5,
            Fast = 1 << 6,
            Slow = 1 << 7,
            Restart = 1 << 8,
            PrintCamera = 1 << 9,
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct PreviewInput
        {
            public PreviewKeys keys;
            public float look_delta_x;
            public float look_delta_y;
            [MarshalAs(UnmanagedType.I1)] public bool looking;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct PreviewSettings
        {
            public uint sample_count;
            public uint bounce_count;
            public uint throttle_ms;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct PreviewCamera
        {
            public Vector3 position;
            public Vector3 forward;
            public Vector3 up;
            public float fov; // vertical, degrees
            public float ortho_size; // half the vertical size, orthographic when > 0
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct PreviewFrame
        {
            public IntPtr pixels; // tightly packed RGBA16F linear, first row is the top
            public uint width;
            public uint height;
            public ulong id;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct PreviewStats
        {
            public uint sample_index;
            public uint sample_count;
            public uint width;
            public uint height;
            public uint light_count;
            [MarshalAs(UnmanagedType.I1)] public bool hardware_rt;
        }

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_set_input(PreviewInput input);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_set_settings(PreviewSettings settings);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_set_camera(PreviewCamera camera);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_resize(uint width, uint height);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool app_preview_acquire_frame(out PreviewFrame frame);

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_release_frame();

        [DllImport(DLL_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void app_preview_get_stats(out PreviewStats stats);

        // meshes and instances, matches src/scene.rs

        public const uint INVALID_MESH = uint.MaxValue;

        /// <summary>
        /// Pointers of missing attributes are null, at least one uv channel is required
        /// </summary>
        [StructLayout(LayoutKind.Sequential)]
        public unsafe struct Mesh
        {
            public Vector3* positions;
            public Vector3* normals;
            public Vector2* uv0;
            public Vector2* uv1;
            public uint* indices;

            public uint vertex_count;
            public uint index_count;
        }

        [StructLayout(LayoutKind.Sequential)]
        public unsafe struct Instance
        {
            public uint mesh;
            public uint lightmap_group;

            public Vector3 position_x;
            public Vector3 position_y;
            public Vector3 position_z;
            public Vector3 translation;

            public Vector3 normal_x;
            public Vector3 normal_y;
            public Vector3 normal_z;

            /// <summary>
            /// Replaces the lightmap uvs of the mesh if it's not null
            /// </summary>
            public Vector2* lightmap_uvs;
            public Vector2 lightmap_scale;
            public Vector2 lightmap_offset;

            /// <summary>
            /// Lightmap uvs that are used after the bake, only different for collapsed charts.
            /// The other ones are used if it's null, with this scale and offset
            /// </summary>
            public Vector2* output_uvs;
            public Vector2 output_scale;
            public Vector2 output_offset;

            public float emission_multiplier;

            [MarshalAs(UnmanagedType.I1)] public bool fix_seams;
            [MarshalAs(UnmanagedType.I1)] public bool no_shadows;
            [MarshalAs(UnmanagedType.I1)] public bool shadow_terminator;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct InstanceMaterial
        {
            public uint index_start;
            public uint index_count;

            public Vector2 main_uv_scale;
            public Vector2 main_uv_offset;

            public int alpha_index;
            public float cutoff;
            public float alpha_intensity;
            public float transmission;

            [MarshalAs(UnmanagedType.I1)] public bool backface_gi;
            [MarshalAs(UnmanagedType.I1)] public bool emissive;
            [MarshalAs(UnmanagedType.I1)] public bool transparent;
            [MarshalAs(UnmanagedType.I1)] public bool alpha_wrap;
            [MarshalAs(UnmanagedType.I1)] public bool alpha_blend;
        }

        public enum LightType : byte
        {
            Directional = 0,
            Point = 1,
            Spot = 2,
            Area = 3,
            Disc = 4,
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct Light
        {
            public Vector3 position;
            public LightType ty;
            public byte cast_shadows;
            public byte mixed;
            public sbyte occlusion_channel;

            public Vector3 direction;
            public float range;

            public Vector3 color;
            public float shadow_radius_or_angle;

            public float spot_inner_percent;
            public float spot_outer;
            public Vector2 area_or_cookie_size;

            public Vector3 up;
            public uint cookie;
        }

        [StructLayout(LayoutKind.Sequential, Pack = 16)]
        public struct SHProbe
        {
            public Vector3 Position;
            public uint Pad0;

            // L0
            public Vector3 L0;
            public float Occlusion0; // light probe occlusion, shadowmask channel 0

            // L1
            public Vector3 L1_1;
            public float Occlusion1;
            public Vector3 L10;
            public float Occlusion2;
            public Vector3 L11;
            public float Occlusion3;

            // L2
            public Vector3 L2_2;
            public int OcclusionLight0; // light index for shadowmask channel 0, -1 = none
            public Vector3 L2_1;
            public int OcclusionLight1;
            public Vector3 L20;
            public int OcclusionLight2;
            public Vector3 L21;
            public int OcclusionLight3;
            public Vector3 L22;
            public uint Pad9;

            public float GetOcclusion(int channel) => channel switch
            {
                0 => Occlusion0,
                1 => Occlusion1,
                2 => Occlusion2,
                3 => Occlusion3,
                _ => 0.0f,
            };

            public int GetOcclusionLight(int channel) => channel switch
            {
                0 => OcclusionLight0,
                1 => OcclusionLight1,
                2 => OcclusionLight2,
                3 => OcclusionLight3,
                _ => -1,
            };
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct FfiString
        {
            public IntPtr raw;
            public uint length;

            public static FfiString FromString(string value)
            {
                if (string.IsNullOrEmpty(value))
                {
                    return new FfiString
                    {
                        raw = IntPtr.Zero,
                        length = 0
                    };
                }

                IntPtr ptr = Marshal.StringToCoTaskMemUTF8(value);

                return new FfiString
                {
                    raw = ptr,
                    length = (uint)Encoding.UTF8.GetByteCount(value)
                };
            }
        }
    }
}
