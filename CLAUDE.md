# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Glim is a GPU lightmapper for Unity: a Rust/Vulkan native library (`src/`, `shaders/`) plus a Unity package (`unity/`, `io.github.z3y.glim`) that extracts the scene, drives the library over FFI and writes Unity's lighting data. User documentation is hand-written HTML in `docs/`.

## Commands

`slangc` must be on PATH, `build.rs` compiles the shaders with it. Slang warnings are errors. The version CI uses is pinned in `.github/workflows/release.yml`.

```
build.bat                               # cargo build --release, then copies glim.dll to unity/Editor (build.sh on Linux)
cargo test --release test_bake          # run a single test
cargo test --release lighting_          # small scenes compared with their exact lighting, hardware and software
cargo test --release bench_bake -- --ignored --nocapture   # GPU timings of a larger scene
cargo test --release test_job           # starting, cancelling and failing bakes on the render thread
cargo test --release test_instances     # building the world space meshes
cargo test --release cwbvh              # BVH unit tests, no GPU needed
cargo test --release bench_cwbvh -- --ignored --nocapture  # BVH build time and traversal steps for each ray, no GPU needed
cargo test --release light_probes       # light probe data unit tests, no GPU needed
cargo test --release pack::             # UV packer unit tests, no GPU needed
cargo test --release seams::            # seam fixing unit tests, no GPU needed
```

- `test_bake` renders `tests/<TEST_NAME>.glb` on the GPU and writes the results to `temp/`. `TEST_NAME` and the sample counts are constants at the top of `src/test.rs`. `test_preview` opens an interactive GLFW window, so avoid a bare `cargo test`.
- `src/test_lighting.rs` builds its scenes in code. Run the `lighting_` tests after changing a shader. `bench_reference` writes a converged result that `bench_bake` then reports its error against, `bench_denoise_reference` does the same for `bench_denoise`.
- Unity keeps `glim.dll` loaded, so `build.bat` can't overwrite it while an editor using the package is open.
- The C# side has no tests. Check it by adding `unity/package.json` to a project as a local package. It has to compile on every version from 2022.3 to the latest Unity 6, on both BIRP and URP.

## Code style

- Prefer readable Rust: plain loops over long iterator chains. Avoid allocations, especially big ones, allocate once up front and reuse the buffer where possible.

## Describing changes

- Be technical in the changelog, commit messages and when explaining changes. Name the cause of a bug, the algorithm or paper, and what changed in the implementation, not only the visible effect. Read the diff first so the details are correct.
- Describe geometry and cases in general terms, don't make up specific objects as examples. Write "surfaces closer together than a texel", not "like a shelf and the bottom of a box on it". This applies to replies, comments, docs, the changelog and commit messages.
- Changelog entries go under `# Unreleased` in `CHANGELOG.md`. Check `git tag` before adding to a version, tagged ones are already released.

## Architecture

### Bake flow

1. `BakeContext` (`Glim.cs`) runs on the main thread. It creates the `LightingDataAsset`, collects lights, renderers, terrains, probes and skybox, packs the lightmap UVs and writes the renderer and light entries into the asset.
2. `Bake.Start` (`Bake.cs`) creates the Vulkan device with `app_new`, creates the `BakeContext` and copies everything to the library with `app_add_*`, all on the main thread. Meshes and alpha textures are added while the `BakeContext` collects the renderers (`SceneExporter.cs`), the rest after it. `app_start` takes ownership of the app and returns a `BakeJob` (`src/job.rs`). Unity bakes on a new thread, tests and the GLFW window on the calling one.
3. `initialize_render` (`src/lib.rs`) builds the world space meshes (`build_meshes` in `src/scene.rs`), the acceleration structure and the GPU resources. Then `render_lightmaps` rasterizes the texels on the CPU and runs the compute passes. The denoiser runs on the GPU between them, separately for each lighting term and bounce. At the end it dilates, fixes seams and writes the lightmap files, including their `.meta` files with GUIDs supplied by C#, directly to the output folder. Probe results are kept in the job.
4. `PollBakeComplete` (`Bake.cs`) polls the job and the log messages. Once it's done it copies the probe results, imports the textures, fills in the rest of the `LightingDataAsset`, moves it next to the scene and assigns it.

Baking only a region, some renderers or some lightmap groups is not possible without wrong lighting, every bounce reads the lightmaps of the whole scene. Don't suggest or implement it, read `notes/partial-baking.md` for the reasons.

The realtime preview uses the same path with `is_preview` set, but creates no lighting data. `PreviewHost` has two implementations: `preview_external.rs`, where Unity polls for frames and `ScenePreview.cs` draws them in the Scene view, and a standalone window behind the `glfw` feature.

### Threading

The render thread is the only owner of `Glim`, other threads can only access `JobShared`. It never calls into C#, a native thread outlives a domain reload and the delegates don't. Logs, progress, results and errors are polled instead. `bake_free` cancels and joins the thread, `Bake.cs` does that before every assembly reload, so long loops have to check `app.job.is_cancelled()`.

### Meshes

Each unique mesh is copied to the library once in local space with `app_add_mesh`, renderers are added with `app_add_instance` with their matrices, lightmap scale offset and a material for each submesh. `build_meshes` transforms them on the render thread into one mesh for each combination of transparent and no shadows, and frees the source meshes.

### FFI

`src/bindings.rs` and `unity/Editor/Bindings.cs` are mirrored by hand. Structs, enums and signatures have to be changed on both sides together, a mismatch fails silently. Some of the FFI is outside `bindings.rs`, in `scene.rs`, `job.rs`, `pack.rs` (UV packer), `preview.rs`, `preview_external.rs`, `light_probes.rs`, `conservative_mesh.rs`, `lights.rs` and `sh.rs`.

The library works in a right-handed space. With `CoordinateSystem::Unity`, Z is negated when data is added. Lightmap UVs are not changed: the first row of every lightmap buffer, including albedo and emission, is v = 0. Only `file_row` flips the rows when the image files are written.

### Shaders

Each entry point is compiled twice, with `ENABLE_RAY_QUERY` 1 and 0, for hardware ray tracing and the software CWBVH. Changes have to work in both. Don't forget aligned loads: plain pointer loads are only marked as 4 byte aligned and are slower. Use `LoadFloat4`, `LoadUInt2` and `LoadLight`, or `loadAligned` for other types wider than 4 bytes, if the data is always aligned in the buffer. The software traversal stack is sized by the `BVH_STACK_SIZE` specialization constant, set from `Cwbvh::stack_size`, so pipelines have to be created after the BVH. A new shader needs an entry in `build.rs` and in `ShaderName` in `src/shader.rs`.

### Lighting data asset

`LightingData.CreateAsset` builds the asset without running Unity's lightmapper. No public API can create `LightProbes` on 2022.3, so it imports a small placeholder as YAML, lets Unity save it as binary and then `LightProbesBinary` replaces the probe data in that file. Loading a malformed file crashes the editor, so the replacement is only used if the serialized placeholder is identical to the bytes Unity wrote, otherwise everything is imported as YAML, which is slow with thousands of probes.

`src/light_probes.rs` builds and serializes the probe data, `LightProbeTetrahedralization.cs` is the binding. `Lightmapping.Tetrahedralize` does the actual tetrahedralization in C# and merges probes closer than about 5cm, so only its returned positions match the indices, and baked probe results have to stay in that order. Neighbors, matrices, winding and the `isValid` threshold were matched against Unity's own bakes.

The rest of the asset is edited through `SerializedObject` in `InspectorMode.DebugInternal`. This is too slow for the tetrahedra.

### Unity integration

Optional packages are behind defines from `com.z3y.glim.editor.asmdef`, such as `LIGHT_VOLUMES_3` and `GLIM_APV`.
