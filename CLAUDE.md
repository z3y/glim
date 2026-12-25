# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Glim is a GPU lightmapper for Unity: a Rust/Vulkan native library (`src/`, `shaders/`) plus a Unity package (`unity/`, `io.github.z3y.glim`) that extracts the scene, drives the library over FFI and writes Unity's lighting data. User documentation is hand-written HTML in `docs/`.

## Commands

`slangc` must be on PATH, `build.rs` compiles the shaders with it. Slang warnings are errors. The version CI uses is pinned in `.github/workflows/release.yml`.

```
build.bat                               # cargo build --release, then copies glim.dll to unity/Editor (build.sh on Linux)
cargo test --release test_bake          # run a single test
cargo test --release cwbvh              # BVH unit tests, no GPU needed
cargo test --release light_probes       # light probe data unit tests, no GPU needed
```

- `test_bake` renders `tests/<TEST_NAME>.glb` on the GPU and writes the results to `temp/`. `TEST_NAME` and the sample counts are constants at the top of `src/test.rs`. `test_preview` opens an interactive GLFW window, so avoid a bare `cargo test`.
- Unity keeps `glim.dll` loaded, so `build.bat` can't overwrite it while an editor using the package is open.
- The C# side has no tests. Check it by adding `unity/package.json` to a project as a local package. It has to compile on every version from 2022.3 to the latest Unity 6, on both BIRP and URP.

## Architecture

### Bake flow

1. `BakeContext` (`Glim.cs`) runs on the main thread. It creates the `LightingDataAsset`, collects lights, renderers, terrains, probes and skybox, packs the lightmap UVs and writes the renderer and light entries into the asset.
2. `Bake.Start` (`Bake.cs`) hands everything to the library through `app_*` calls on a background thread, which stays blocked in `app_run` for the whole bake.
3. `render_lightmaps` (`src/lib.rs`) rasterizes the texels on the CPU, runs the compute passes, denoises, fixes seams and writes the lightmap files, including their `.meta` files with GUIDs supplied by C#, directly to the output folder. Probe results return through a callback.
4. `PollBakeComplete` (`Bake.cs`) picks up the finished bake on the main thread, imports the textures, fills in the rest of the `LightingDataAsset`, moves it next to the scene and assigns it.

The realtime preview uses the same path with `is_preview` set, but creates no lighting data. `PreviewHost` has two implementations: `preview_external.rs`, where Unity polls for frames and `ScenePreview.cs` draws them in the Scene view, and a standalone window behind the `glfw` feature.

### FFI

`src/bindings.rs` and `unity/Editor/Bindings.cs` are mirrored by hand. Structs, enums and signatures have to be changed on both sides together, a mismatch fails silently. Some of the FFI is outside `bindings.rs`, in `pack.rs` (UV packer), `preview_external.rs`, `light_probes.rs`, `conservative_mesh.rs`, `mesh.rs`, `lights.rs` and `sh.rs`.

The library works in a right-handed space. With `CoordinateSystem::Unity`, Z is negated when data is added.

### Shaders

Each entry point is compiled twice, with `ENABLE_RAY_QUERY` 1 and 0, for hardware ray tracing and the software CWBVH. Changes have to work in both. A new shader needs an entry in `build.rs` and in `ShaderName` in `src/shader.rs`.

### Lighting data asset

`LightingData.CreateAsset` builds the asset without running Unity's lightmapper. No public API can create `LightProbes` on 2022.3, so it imports a small placeholder as YAML, lets Unity save it as binary and then `LightProbesBinary` replaces the probe data in that file. Loading a malformed file crashes the editor, so the replacement is only used if the serialized placeholder is identical to the bytes Unity wrote, otherwise everything is imported as YAML, which is slow with thousands of probes.

`src/light_probes.rs` builds and serializes the probe data, `LightProbeTetrahedralization.cs` is the binding. `Lightmapping.Tetrahedralize` does the actual tetrahedralization in C# and merges probes closer than about 5cm, so only its returned positions match the indices, and baked probe results have to stay in that order. Neighbors, matrices, winding and the `isValid` threshold were matched against Unity's own bakes.

The rest of the asset is edited through `SerializedObject` in `InspectorMode.DebugInternal`. This is too slow for the tetrahedra.

### Unity integration

Optional packages are behind defines from `com.z3y.glim.editor.asmdef`, such as `XATLAS_LIGHTMAP_INCLUDED` and `GLIM_APV`.
