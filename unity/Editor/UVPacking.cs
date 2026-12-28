using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace Glim
{
    /// <summary>
    /// Lightmap UVs of a renderer with collapsed charts, applied after it was exported with the ones for baking
    /// </summary>
    public class OutputUVs
    {
        public Vector2[] uvs; // null if only the scale offset is used
        public Vector4 scaleOffset;
    }

    public static class UVPacking
    {
        const string DLL = "glim";

        [DllImport(DLL)]
        public static extern IntPtr uvpacker_create(uint width, uint height, uint iterations, [MarshalAs(UnmanagedType.I1)] bool splitCharts, [MarshalAs(UnmanagedType.I1)] bool collapseCharts, [MarshalAs(UnmanagedType.I1)] bool bicubic, float world_scale_exponent);

        [DllImport(DLL)]
        public static extern void uvpacker_destroy(IntPtr handle);

        [DllImport(DLL)]
        public static extern unsafe void uvpacker_add_mesh(IntPtr handle, Vector3* positions, uint positionCount, Vector2* uvs, uint uvCount, int* indices, uint indexCount, float scaleMultiplier, uint meshId);

        public enum SplitMode : uint
        {
            Default = 0,     // use splitCharts from uvpacker_create
            ScaleOffset = 1, // whole mesh is one chart (e.g. renderers that aren't statically batched)
            Split = 2,       // split into UV islands
        }

        // Same as uvpacker_add_mesh, with a per-mesh override of splitCharts.
        [DllImport(DLL)]
        public static extern unsafe void uvpacker_add_mesh_ex(IntPtr handle, Vector3* positions, uint positionCount, Vector2* uvs, uint uvCount, int* indices, uint indexCount, float scaleMultiplier, uint meshId, SplitMode splitMode);

        [DllImport(DLL)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool uvpacker_pack(IntPtr handle);

        // Called on the thread that called uvpacker_pack_progress at the start of every iteration. Return true to cancel.
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public delegate bool ProgressCallback(uint iteration, uint iterationCount);

        // Same as uvpacker_pack with progress reporting. Returns false if packing failed or was cancelled.
        [DllImport(DLL)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool uvpacker_pack_progress(IntPtr handle, ProgressCallback callback);

        // Only valid for meshes packed as a single chart (added without splitting).
        // x,y = scale, z,w = offset
        // Collapsed charts have an area with bake, the lightmap has to be baked with those.
        [DllImport(DLL)]
        public static extern Vector4 uvpacker_get_scale_offset(IntPtr handle, uint chart, [MarshalAs(UnmanagedType.I1)] bool bake);

        // The UVs for baking are only different if this returns true
        [DllImport(DLL)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool uvpacker_has_collapsed_charts(IntPtr handle, uint meshId);

        [DllImport(DLL)]
        public static extern uint uvpacker_get_mesh_vertex_count(IntPtr handle, uint meshId);

        [DllImport(DLL)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern unsafe bool uvpacker_get_mesh_uvs(IntPtr handle, uint meshId, [MarshalAs(UnmanagedType.I1)] bool bake, Vector2* outUvs, uint outCount);

        [DllImport(DLL)]
        public static extern float uvpacker_get_coverage(IntPtr handle);

        // Scale of all charts from UVs to texels, before the multipliers of each one.
        // With a world scale exponent of 1 it's the number of texels per world space unit.
        [DllImport(DLL)]
        public static extern float uvpacker_get_packing_scale(IntPtr handle);

        /// <summary>
        /// Returns the packed UVs for a mesh, index-compatible with the mesh that was added
        /// (assign directly to mesh.uv). Works with and without chart splitting.
        /// Returns null if pack hasn't succeeded or the mesh id is unknown.
        /// Collapsed charts have an area with bake, the lightmap has to be baked with those.
        /// </summary>
        public static unsafe Vector2[] GetMeshUvs(IntPtr handle, uint meshId, bool bake)
        {
            uint count = uvpacker_get_mesh_vertex_count(handle, meshId);
            if (count == 0)
                return null;

            var result = new Vector2[count];
            fixed (Vector2* p = result)
            {
                if (!uvpacker_get_mesh_uvs(handle, meshId, bake, p, count))
                    return null;
            }

            return result;
        }
    }
}
