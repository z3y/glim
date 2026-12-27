using UnityEditor;
using UnityEngine;
using UnityEngine.UIElements;

namespace Glim
{
    /// <summary>
    /// The version of Glim and its links, at the bottom of the lightmapper inspector
    /// </summary>
    internal sealed class Footer : VisualElement
    {
        const string EditorPath = "Packages/io.github.z3y.glim/Editor/";

        public Footer()
        {
            styleSheets.Add(AssetDatabase.LoadAssetAtPath<StyleSheet>(EditorPath + "Footer.uss"));
            AddToClassList("glim-footer");
            EnableInClassList("glim-footer--light", !EditorGUIUtility.isProSkin);

            var version = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(Footer).Assembly)?.version;
            var name = new Label("Glim " + version);
            name.AddToClassList("glim-footer__name");
            Add(name);

            AddLink("GitHub", "https://github.com/z3y/glim");
            AddLink("Patreon", "https://www.patreon.com/z3y");
        }

        void AddLink(string site, string url)
        {
            var link = new Button(() => Application.OpenURL(url)) { tooltip = url, focusable = false };
            link.AddToClassList("glim-footer__link");

            var icon = new VisualElement { pickingMode = PickingMode.Ignore };
            icon.AddToClassList("glim-footer__icon");
            icon.style.backgroundImage = AssetDatabase.LoadAssetAtPath<Texture2D>(EditorPath + "Icons/" + site + ".png");
            link.Add(icon);

            link.Add(new Label(site) { pickingMode = PickingMode.Ignore });
            Add(link);
        }
    }
}
