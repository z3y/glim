using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEditor;
using UnityEngine;

namespace Glim
{
    /// <summary>
    /// Creates the serialized light probe data of LightProbes, see src/light_probes.rs
    /// </summary>
    public static class LightProbeTetrahedralization
    {
        const string DLL = "glim";

        [DllImport(DLL)]
        private static extern unsafe IntPtr lightprobes_create(Vector3* positions, uint positionCount, int* tetrahedra, uint indexCount);

        [DllImport(DLL)]
        private static extern uint lightprobes_get_size(IntPtr handle);

        [DllImport(DLL)]
        private static extern IntPtr lightprobes_get_data(IntPtr handle);

        [DllImport(DLL)]
        private static extern void lightprobes_destroy(IntPtr handle);

        public static byte[] Build(Vector3[] probePositions)
        {
            var positions = RemoveDuplicates(probePositions);
            var tetrahedra = Array.Empty<int>();

            if (positions.Length >= 4)
            {
                // merges probes that are closer than ~5cm, the indices are for the returned positions
                Lightmapping.Tetrahedralize(positions, out tetrahedra, out positions);
            }

            return Serialize(positions, tetrahedra);
        }

        /// <summary>
        /// Placeholder data, used to check that the layout is the same in the current unity version.
        /// Needs several elements, the padding between them isn't visible with one.
        /// </summary>
        public static byte[] CreateTemplate()
        {
            var positions = new Vector3[] { new(1, 2, 3), new(8, 4, 5), new(2, 9, 6), new(3, 5, 12), new(11, 13, 14) };
            return Serialize(positions, new[] { 0, 1, 2, 3, 4, 1, 2, 3 });
        }

        private static unsafe byte[] Serialize(Vector3[] positions, int[] tetrahedra)
        {
            IntPtr handle;
            fixed (Vector3* positionsPtr = positions)
            fixed (int* tetrahedraPtr = tetrahedra)
            {
                handle = lightprobes_create(positionsPtr, (uint)positions.Length, tetrahedraPtr, (uint)tetrahedra.Length);
            }

            if (handle == IntPtr.Zero)
            {
                throw new Exception("Bake failed, could not create the light probe data");
            }

            try
            {
                var data = new byte[lightprobes_get_size(handle)];
                Marshal.Copy(lightprobes_get_data(handle), data, 0, data.Length);
                return data;
            }
            finally
            {
                lightprobes_destroy(handle);
            }
        }

        private static Vector3[] RemoveDuplicates(Vector3[] positions)
        {
            var unique = new HashSet<Vector3>();
            var result = new List<Vector3>(positions.Length);
            foreach (var position in positions)
            {
                if (unique.Add(position))
                {
                    result.Add(position);
                }
            }
            return result.ToArray();
        }
    }
}
