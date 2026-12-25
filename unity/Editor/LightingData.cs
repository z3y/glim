// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, Pema Malling
// Adapted parts of the code for editing the LightingData asset
// https://github.com/pema99/GITweaks/blob/master/Editor/GITweaksLightingDataAssetEditor.cs

using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEditor.SceneManagement;

namespace Glim
{
    public class LightingData
    {
        public const string TempLightingDataPath = "Packages/io.github.z3y.glim/Editor/Scene/Temp/LightingData.asset";

        // LightingDataAsset is only valid with the version unity expects
        private const int EnlightenDataVersion = 112;

        public static System.Reflection.PropertyInfo InspectorModeObject =
                    typeof(SerializedObject).GetProperty("inspectorMode", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);

        public struct SerializedObjectID : System.IEquatable<SerializedObjectID>
        {
            public long MainLFID; // If prefab, LFID in MeshRenderer in prefab stage, else LFID of object
            public long PrefabLFID; // If prefab, LFID of "Prefab instance" object, points to prefab

            public SerializedObjectID(long main, long prefab)
            {
                MainLFID = main;
                PrefabLFID = prefab;
            }

            public bool Equals(SerializedObjectID other) => other.MainLFID == MainLFID && other.PrefabLFID == PrefabLFID;
            public override bool Equals(object obj) => obj is SerializedObjectID id && Equals(id);
            public static bool operator ==(SerializedObjectID a, SerializedObjectID b) => a.Equals(b);
            public static bool operator !=(SerializedObjectID a, SerializedObjectID b) => !(a == b);
            public override int GetHashCode() => System.HashCode.Combine(MainLFID, PrefabLFID);
        }

        public static SerializedObjectID ObjectToSOI(Object obj)
        {
            using var mainSO = new SerializedObject(obj);
            InspectorModeObject.SetValue(mainSO, InspectorMode.DebugInternal);
            long lfid = mainSO.FindProperty("m_LocalIdentfierInFile").longValue;

            var prefabInstance = mainSO.FindProperty("m_PrefabInstance");
            if (prefabInstance.objectReferenceValue != null)
            {
                using var prefabInstanceSO = new SerializedObject(prefabInstance.objectReferenceValue);
                InspectorModeObject.SetValue(prefabInstanceSO, InspectorMode.DebugInternal);

                using var correspondingSO = new SerializedObject(mainSO.FindProperty("m_CorrespondingSourceObject").objectReferenceValue);
                InspectorModeObject.SetValue(correspondingSO, InspectorMode.DebugInternal);

                long sourceLFID = correspondingSO.FindProperty("m_LocalIdentfierInFile").longValue;
                long prefabLFID = prefabInstanceSO.FindProperty("m_LocalIdentfierInFile").longValue;

                return new SerializedObjectID(sourceLFID, prefabLFID);
            }
            else
            {
                return new SerializedObjectID(lfid, 0);
            }
        }

        // [MenuItem("Test/ZeroL2Coefficients")]
        public static void ZeroL2Coefficients()
        {
            var lightingDataAsset = Lightmapping.lightingDataAsset;
            using var lda = new SerializedObject(lightingDataAsset);
            InspectorModeObject.SetValue(lda, InspectorMode.DebugInternal);

            var lightProbesRef = lda.FindProperty("m_LightProbes").objectReferenceValue;
            using var probesSo = new SerializedObject(lightProbesRef);
            InspectorModeObject.SetValue(probesSo, InspectorMode.DebugInternal);

            var bakedCoeff = probesSo.FindProperty("m_BakedCoefficients");

            for (int i = 0; i < bakedCoeff.arraySize; i++)
            {
                SerializedProperty prop = bakedCoeff.GetArrayElementAtIndex(i);
                Debug.Log($"Probe {i}:");

                prop.Next(true);

                for (int j = 0; j < 27; j++)
                {
                    // L2 starts at coefficient 4 for each color channel
                    // RGB blocks:
                    // 0-8   = R
                    // 9-17  = G
                    // 18-26 = B

                    int channelCoeff = j % 9;

                    if (channelCoeff >= 4)
                    {
                        prop.floatValue = 0f;
                    }
                    else
                    {
                        Debug.Log($" [{j}] = {prop.floatValue}");
                    }

                    prop.Next(false);
                }
            }

            probesSo.ApplyModifiedPropertiesWithoutUndo();
            Lightmapping.lightingDataAsset = lightingDataAsset;
        }

        /// <summary>
        /// Creates a lighting data asset with the light probes of the scene.
        /// The API can't create these objects on every supported unity version, so the asset file is written directly.
        /// </summary>
        public static LightingDataAsset CreateAsset(Scene scene)
        {
            // the asset references objects by their id in the scene file
            bool saved = EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo();

            if (!saved)
            {
                throw new System.Exception("Bake failed");
            }

            if (scene.isDirty)
            {
                throw new System.Exception("Bake failed, the scene has to be saved first");
            }

            var probes = LightProbeTetrahedralization.Build(GetLightProbePositions(scene));

            AssetDatabase.DeleteAsset(TempLightingDataPath);
            string filePath = FileUtil.GetPhysicalPath(TempLightingDataPath);
            Directory.CreateDirectory(Path.GetDirectoryName(filePath));
            string sceneGuid = AssetDatabase.AssetPathToGUID(scene.path);

            // Importing all of the probes as text is slow. Import a small placeholder and let unity save it as binary,
            // this creates a file for the current unity version where only the light probe data has to be replaced.
            var template = LightProbeTetrahedralization.CreateTemplate();
            var lightingDataAsset = ImportTextAsset(filePath, template, sceneGuid);
            EditorUtility.SetDirty(lightingDataAsset);
            AssetDatabase.SaveAssetIfDirty(lightingDataAsset);

            byte[] binaryAsset = LightProbesBinary.Replace(File.ReadAllBytes(filePath), template, probes);
            AssetDatabase.DeleteAsset(TempLightingDataPath); // unity keeps the file open while it's loaded

            if (binaryAsset != null)
            {
                File.WriteAllBytes(filePath, binaryAsset);
                AssetDatabase.ImportAsset(TempLightingDataPath, ImportAssetOptions.ForceSynchronousImport);
                lightingDataAsset = AssetDatabase.LoadAssetAtPath<LightingDataAsset>(TempLightingDataPath);
            }
            else
            {
                Debug.LogWarning("Glim: unknown LightProbes layout in this Unity version, using the slower text import");
                lightingDataAsset = ImportTextAsset(filePath, probes, sceneGuid);
            }

            if (!lightingDataAsset)
            {
                throw new System.Exception("Bake failed, could not create the lighting data asset");
            }

            return lightingDataAsset;
        }

        private static LightingDataAsset ImportTextAsset(string filePath, byte[] probes, string sceneGuid)
        {
            using (var writer = new StreamWriter(filePath, false, new UTF8Encoding(false)))
            {
                writer.NewLine = "\n";
                WriteTextAsset(writer, probes, sceneGuid);
            }
            AssetDatabase.ImportAsset(TempLightingDataPath, ImportAssetOptions.ForceSynchronousImport);
            return AssetDatabase.LoadAssetAtPath<LightingDataAsset>(TempLightingDataPath);
        }

        private static Vector3[] GetLightProbePositions(Scene scene)
        {
            var positions = new List<Vector3>();
            foreach (GameObject obj in scene.GetRootGameObjects())
            {
                foreach (var group in obj.GetComponentsInChildren<LightProbeGroup>(false))
                {
                    if (!group.enabled)
                    {
                        continue;
                    }

                    var localToWorld = group.transform.localToWorldMatrix;
                    foreach (var position in group.probePositions)
                    {
                        positions.Add(localToWorld.MultiplyPoint3x4(position));
                    }
                }
            }
            return positions.ToArray();
        }

        // 9 digits are exact, and a lot faster than "R" on mono
        private static string F(float v) => v == 0.0f ? "0" : v.ToString("G9", CultureInfo.InvariantCulture);

        private static readonly string[] CellNames = Enumerable.Range(0, 8)
            .Select(i => $"{(i == 0 ? "      - " : "        ")}{(i < 4 ? "indices" : "neighbors")}[{i % 4}]: ").ToArray();
        private static readonly string[] MatrixNames = Enumerable.Range(0, 12).Select(i => $"          e{i / 4}{i % 4}: ").ToArray();

        private static void WriteTextAsset(TextWriter w, byte[] probes, string sceneGuid)
        {
            using var r = new BinaryReader(new MemoryStream(probes));

            // reads the element count
            int Array(string name, string indent)
            {
                int count = r.ReadInt32();
                w.WriteLine(count > 0 ? $"{indent}{name}:" : $"{indent}{name}: []");
                return count;
            }

            void Vectors(string name, string indent)
            {
                int count = Array(name, indent);
                for (int i = 0; i < count; i++)
                {
                    w.WriteLine($"{indent}- {{x: {F(r.ReadSingle())}, y: {F(r.ReadSingle())}, z: {F(r.ReadSingle())}}}");
                }
            }

            w.WriteLine("%YAML 1.1");
            w.WriteLine("%TAG !u! tag:unity3d.com,2011:");

            w.WriteLine($"--- !u!1120 &{LightProbesBinary.LightingDataID}");
            w.WriteLine("LightingDataAsset:");
            w.WriteLine("  m_ObjectHideFlags: 0");
            w.WriteLine("  m_Name: LightingData");
            w.WriteLine($"  m_Scene: {{fileID: 102900000, guid: {sceneGuid}, type: 3}}");
            w.WriteLine($"  m_LightProbes: {{fileID: {LightProbesBinary.LightProbesID}}}");
            w.WriteLine($"  m_EnlightenDataVersion: {EnlightenDataVersion}");

            w.WriteLine($"--- !u!258 &{LightProbesBinary.LightProbesID}");
            w.WriteLine("LightProbes:");
            w.WriteLine("  m_ObjectHideFlags: 9"); // HideInHierarchy, NotEditable
            w.WriteLine("  m_Name: LightProbes");
            w.WriteLine("  m_Data:");
            w.WriteLine("    m_Tetrahedralization:");

            int cellCount = Array("m_Tetrahedra", "      ");
            for (int i = 0; i < cellCount; i++)
            {
                for (int j = 0; j < 8; j++)
                {
                    w.Write(CellNames[j]);
                    w.WriteLine(r.ReadInt32());
                }
                w.WriteLine("        matrix:");
                for (int j = 0; j < 12; j++)
                {
                    w.Write(MatrixNames[j]);
                    w.WriteLine(F(r.ReadSingle()));
                }
                w.WriteLine($"        isValid: {r.ReadByte()}");
            }
            while (r.BaseStream.Position % 4 != 0)
            {
                r.ReadByte();
            }

            Vectors("m_HullRays", "      ");

            int setCount = Array("m_ProbeSets", "    ");
            for (int i = 0; i < setCount; i++)
            {
                w.WriteLine("    - m_Hash:");
                w.WriteLine("        serializedVersion: 2");
                w.WriteLine($"        Hash: {string.Concat(r.ReadBytes(16).Select(x => x.ToString("x2")))}");
                w.WriteLine($"      m_Offset: {r.ReadInt32()}");
                w.WriteLine($"      m_Size: {r.ReadInt32()}");
            }

            Vectors("m_Positions", "    ");
            w.WriteLine("    m_NonTetrahedralizedProbeSetIndexMap: {}");
            r.ReadInt32();

            // the rest is empty until the bake is done
            int count = Array("m_BakedCoefficients", "  ");
            string emptyCoefficients = string.Join("\n", Enumerable.Range(0, 27).Select(i => $"  {(i == 0 ? "-" : " ")} sh[{i,2}]: 0"));
            for (int i = 0; i < count; i++)
            {
                w.WriteLine(emptyCoefficients);
            }
            r.ReadBytes(count * 27 * sizeof(float));

            Array("m_BakedLightOcclusion", "  ");
            for (int i = 0; i < count; i++)
            {
                w.WriteLine("  - m_ProbeOcclusionLightIndex: ffffffffffffffffffffffffffffffff");
                w.WriteLine("    m_Occlusion:");
                for (int j = 0; j < 4; j++)
                {
                    w.WriteLine("    - 0");
                }
                w.WriteLine("    m_OcclusionMaskChannel: ffffffff");
            }
        }
    }
}
