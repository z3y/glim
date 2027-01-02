using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Glim
{
    /// <summary>
    /// Lets tools outside of Unity, such as scripts and AI agents, bake in an open or batch mode editor. They write commands to
    /// Library/Glim/request.txt, one per line, and get the answer in response.txt. See notes/commands.md.
    /// </summary>
    static class GlimCommands
    {
        const string Folder = "Library/Glim";
        const string Request = Folder + "/request.txt";
        const string Response = Folder + "/response.txt";
        const double Interval = 0.25; // seconds

        static double _nextCheck;
        static readonly Queue<string> Commands = new();
        static readonly StringBuilder Answer = new();
        static int _reportVersion = -1; // of the bake that is running, -1 without one
        static bool _failed;

        [InitializeOnLoadMethod]
        static void Register()
        {
            if (!AssetDatabase.IsAssetImportWorkerProcess())
            {
                EditorApplication.update += Update;
            }
        }

        static void Update()
        {
            if (EditorApplication.timeSinceStartup < _nextCheck)
            {
                return;
            }
            _nextCheck = EditorApplication.timeSinceStartup + Interval;

            if (_reportVersion != -1)
            {
                if (Bake.IsBaking)
                {
                    return;
                }
                FinishBake();
            }
            else if (!ReadRequest())
            {
                return;
            }

            while (Commands.Count > 0 && !_failed && _reportVersion == -1)
            {
                string command = Commands.Dequeue();
                try
                {
                    Run(command);
                }
                catch (Exception exception)
                {
                    Fail($"{command}: {exception.GetBaseException().Message}");
                }
            }

            if (_reportVersion == -1)
            {
                Respond();
            }
        }

        static bool ReadRequest()
        {
            if (!File.Exists(Request))
            {
                return false;
            }

            string[] lines = File.ReadAllLines(Request);
            File.Delete(Request);
            File.Delete(Response);
            _failed = false;
            Answer.Clear();
            foreach (string line in lines.Select(x => x.Trim()).Where(x => x.Length > 0))
            {
                Commands.Enqueue(line);
            }
            Application.logMessageReceived += AddError;
            return true;
        }

        static void Respond()
        {
            Application.logMessageReceived -= AddError;
            Commands.Clear();
            if (!_failed)
            {
                Answer.AppendLine("ok");
            }

            // moved, so nobody reads half of it
            File.WriteAllText(Response + ".tmp", Answer.ToString());
            File.Move(Response + ".tmp", Response);
        }

        static void AddError(string message, string stackTrace, LogType type)
        {
            if (type != LogType.Log && type != LogType.Warning)
            {
                Answer.AppendLine($"error: {message}");
            }
        }

        static void Fail(string message)
        {
            _failed = true;
            Answer.AppendLine($"failed: {message}");
        }

        static void Run(string command)
        {
            string[] parts = command.Split(new[] { ' ' }, 2);
            string argument = parts.Length > 1 ? parts[1].Trim() : "";

            switch (parts[0])
            {
                case "open":
                    if (SceneManager.GetActiveScene().isDirty)
                    {
                        throw new Exception("the open scene has unsaved changes");
                    }
                    EditorSceneManager.OpenScene(argument);
                    break;
                case "settings":
                    AddSettings("", new SerializedObject(GetLightmapper()));
                    AddSettings("group.", new SerializedObject(GetLightmapper().group));
                    break;
                case "set":
                    string[] pair = argument.Split(new[] { ' ' }, 2);
                    Set(pair[0], pair.Length > 1 ? pair[1].Trim() : "");
                    break;
                case "bake":
                    if (Bake.IsBaking || Bake.IsPreviewing)
                    {
                        throw new Exception("a bake or preview is already running");
                    }
                    int version = Bake.ReportVersion;
                    GlimLightmapper lightmapper = GetLightmapper();
                    SaveScene(); // otherwise a dialog asks for it
                    Bake.Start(lightmapper);
                    _reportVersion = version;
                    break;
                case "save":
                    SaveScene();
                    break;
                default:
                    throw new Exception("unknown command, there is open, settings, set, bake and save");
            }
        }

        static void SaveScene()
        {
            if (!EditorSceneManager.SaveScene(SceneManager.GetActiveScene()))
            {
                throw new Exception("the scene could not be saved");
            }
        }

        static void FinishBake()
        {
            bool succeeded = Bake.ReportVersion != _reportVersion;
            _reportVersion = -1;
            if (!succeeded)
            {
                Fail("bake");
                return;
            }

            string path = SceneManager.GetActiveScene().path;
            BakeReport report = Bake.LoadReport(path);
            Answer.AppendLine(FormattableString.Invariant(
                $"baked {path}: {report.lightmapCount} lightmaps, {report.probeCount} probes, {report.bakeTime:F1} s"));
        }

        static GlimLightmapper GetLightmapper()
        {
            if (string.IsNullOrEmpty(SceneManager.GetActiveScene().path))
            {
                throw new Exception("the scene has to be saved first");
            }
            GlimLightmapper.CreateLightmapBaker(); // selects it, and only creates one if there is none
            return Selection.activeGameObject.GetComponent<GlimLightmapper>();
        }

        static void AddSettings(string prefix, SerializedObject target)
        {
            using (target)
            {
                SerializedProperty property = target.GetIterator();
                for (bool enter = true; property.NextVisible(enter); enter = false)
                {
                    if (TryGetValue(property, out string value))
                    {
                        Answer.AppendLine($"{prefix}{property.name} = {value}");
                    }
                }
            }
        }

        static bool TryGetValue(SerializedProperty property, out string value)
        {
            value = property.propertyType switch
            {
                SerializedPropertyType.Boolean => property.boolValue ? "true" : "false",
                SerializedPropertyType.Integer => property.longValue.ToString(),
                SerializedPropertyType.Float => FormattableString.Invariant($"{property.floatValue}"),
                SerializedPropertyType.Enum => $"{property.enumNames[property.enumValueIndex]} ({string.Join(", ", property.enumNames)})",
                _ => null,
            };
            return value != null;
        }

        static void Set(string name, string value)
        {
            const string GroupPrefix = "group.";
            GlimLightmapper lightmapper = GetLightmapper();
            bool isGroup = name.StartsWith(GroupPrefix);

            using var target = new SerializedObject(isGroup ? lightmapper.group : (UnityEngine.Object)lightmapper);
            SerializedProperty property = target.FindProperty(isGroup ? name.Substring(GroupPrefix.Length) : name);
            var culture = System.Globalization.CultureInfo.InvariantCulture;
            switch (property?.propertyType)
            {
                case SerializedPropertyType.Boolean:
                    property.boolValue = bool.Parse(value);
                    break;
                case SerializedPropertyType.Integer:
                    property.longValue = uint.Parse(value, culture);
                    break;
                case SerializedPropertyType.Float:
                    property.floatValue = float.Parse(value, culture);
                    break;
                case SerializedPropertyType.Enum:
                    int index = Array.IndexOf(property.enumNames, value);
                    if (index == -1)
                    {
                        throw new Exception($"{name} can be {string.Join(", ", property.enumNames)}");
                    }
                    property.enumValueIndex = index;
                    break;
                default:
                    throw new Exception($"there is no setting called {name}, settings lists them");
            }
            target.ApplyModifiedProperties();
        }
    }
}
