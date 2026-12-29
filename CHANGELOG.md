# [Glim](https://github.com/z3y/glim)

# Unreleased

- Added a denoiser that runs on the GPU while baking and doesn't need Open Image Denoise. The Denoise toggle of lightmap groups is now a Denoiser option with Off, Glim (default) and Open Image Denoise. Existing groups with Denoise enabled switch to Glim, the old bool is read as the enum with `FormerlySerializedAs` and `Glim` is 1. Set it to Open Image Denoise to get the previous result
  - Emission and sky, lights, area lights and all bounces together are denoised separately, each bounce starts from the samples of the previous one. The sum of the first half of the samples is kept too, the difference between both halves is the variance of a texel
  - Non-local means with cross filtered halves (Rousselle et al. 2012) and a weighted linear fit instead of an average (similar to NFOR, Bitterli et al. 2016). A second pass filters the original samples again with weights from the first one, with the local gradient removed before comparing patches, followed by two a-trous passes at step 3 and 1 on the result
  - The patches of a workgroup overlap, so the first pass calculates the distances between texels once for each offset in groupshared memory. Regions without texels and groups without noise are skipped
  - Texels are rejected if they aren't where the position derivatives of the current texel predict them, so charts next to each other in the lightmap are never mixed. Surfaces closer together than a texel are told apart by the distance to the plane of the texel, which can only be as large as the normals allow. The distance is the smaller one of the planes of the interpolated and the geometric normal. With only the interpolated one, texels of flat faces with tilted smooth normals were rejected in the direction of the tilt and filtered along a single axis, which left streaks
  - Texels shared by several triangles use the average position, normal and derivatives of all of them, weighted by coverage like their samples. With only the triangle that covers the most, texels on hard edges were filtered with one side of the edge, which removed the anti aliasing
  - Runs on the compacted texels in regions of 512x512 with a border of 52 texels, without decompacting. Everything it keeps for each texel is stored as half floats and replaces the two bounce buffers, 24 bytes for each texel like without a denoiser, 32 with directional and 36 with combined SH, and up to 23 MiB for the region
  - In a test interior with the default samples (64 direct, 512 emission, 512 indirect) the relative error is 1.0% compared to 2.9% with Open Image Denoise and 4.3% without a denoiser. It's slower, around 0.4s instead of 0.03s for a 1024x1024 lightmap with 4 bounces
- Open Image Denoise is only loaded if a lightmap group uses it

- Added a Glim Debug draw mode to the Scene view, for Built-in and URP. It shows the diffuse lightmap with an exposure, the directional lightmap, shadowmask, lightmap index, texel density, texel stretch and world space vertex normals, with settings in an overlay
  - Checker can be drawn over any of them. The squares are calculated from the lightmap UVs multiplied by the lightmap resolution, so they are aligned to the texels and one square is exactly 1, 2, 4, 8 or 16 of them. It's box filtered with the screen space derivatives
  - Centroid switches the lightmap UVs to a `centroid` interpolator, which is evaluated inside of the triangle for partially covered MSAA pixels instead of extrapolated to the pixel center. The derivatives always use the regular one, centroid positions are not evenly spaced
  - The target of the debug view has its own MSAA setting, off by default, it doesn't follow the one of the project
  - Dither adds interleaved gradient noise of up to half an 8 bit step in sRGB when the target is copied to the Scene view, off by default. Post processing usually does this, but it isn't applied to the debug view
  - Density and stretch use the Jacobian between lightmap texels and the world position from screen space derivatives, stretch is the ratio of its singular values
  - Replacement shaders don't work in SRPs, so renderers are drawn with a command buffer into a separate target before the Scene view camera renders, and copied over it in the overlay queue. Split Charts UVs are read from the vertex streams
- Added Lightmap Filtering to the Glim Lightmapper, Bilinear by default. Bicubic is for shaders that sample lightmaps with a cubic B-spline, which reads 4x4 texels
  - The UV packer draws every texel closer than the filter radius to a triangle, 2 instead of 1. The smallest footprint of a chart is `ceil(size) + 3` texels on each axis instead of `ceil(size) + 1`. Collapsed charts keep a margin of 1 texel, the weights next to the center aren't 0 like with bilinear filtering
  - Dilate fills 2 texels around the charts, and the search area of Leak Detection is 1 texel larger in every direction
  - Fix Seams solves with the 16 B-spline weights on each side instead of the 4 bilinear ones
- Added Collapse Charts to the lightmap group, off by default. Charts that are up to 1 texel wide or high at the current packing scale are packed as a single row, column or texel without any margin
  - The collapsed axis is constant in the center of its texel, where the bilinear weights of the texels around it are 0. The other axis is scaled so both ends are in the center of a texel, which means that only baked texels are read. Strips with gaps are not collapsed
  - The lightmap is baked with different UVs, where collapsed charts are stretched over the texel, triangles without an area have no texels to bake. Fix Seams uses the final ones, its bilinear taps would change the charts next to it otherwise
  - Dilate doesn't fill the margin of other charts from collapsed ones, and the jittered albedo and emission passes are skipped for renderers that have them
- UV packing scale is up to 5% larger with many small charts. Charts are offset by a fraction of a texel, so bilinear filtering reads the fewest texels possible, `ceil(size) + 1` on each axis
  - Before, they started at the edge of a texel, which always read the one next to it with a weight of 0.5 and needed one more texel for about half of all sizes
  - Placed charts are stretched by less than a texel on each axis, so both ends are in the center of a texel. The first and last texels are half covered and baked, instead of only filled by Dilate. Charts that would need pixels of other ones for this keep their size and are centered in the footprint
- The UV packer fixes stretched charts, so texels have the same world space size on both axes. Before, each chart only had a single scale from its area, and kept the proportions of its UVs. Objects with a non uniform scale are stretched too, the scale isn't part of their UVs
  - The scale of each axis is the average length of the position derivative along it, weighted by the area in the lightmap. The area of the chart doesn't change, and Scale Exponent has no effect on it
  - With Split Charts every chart has its own. With Scale Offset it's only used for meshes with a single chart, the margin between the charts of a mesh would get smaller on one axis
- Charts longer than the lightmap don't lower the scale of all the others in the UV packer anymore. The largest scale was limited by the longest chart, now that axis is squashed to the size of the lightmap for each scale that is tried. If there are some on both axes they would always cross, so the ones on one axis leave space for the others
  - Used for the same charts as the separate scale of each axis above
- Renamed the Leak Detection options in the inspector: Block Compression is now 4x4 Block, and Bilinear is Texel, since it follows Lightmap Filtering. The values and the names in code are the same
- The packing scale is printed next to the coverage. Coverage includes the margins, so it can't be used to compare Collapse Charts
- Fixed Dilate filling texels from the wrong chart. An empty texel next to two charts was filled from the one with the higher coverage, but at corners the other one can be the one that reads it, so light from a different chart leaked in. Now the triangles of the texel are tested against the filter footprint of the empty one, and a chart that doesn't read it is only used if no other does. Also applies to shadowmasks
- Fixed Leak Detection moving visible texels next to objects that mix materials with and without double sided GI. Rays are followed through objects by counting the surfaces they enter and leave. Double sided ones were skipped completely, so a ray that entered through one and left through a single sided back face looked like it started inside. Entering through a double sided surface counts now, leaving through one still never means that the texel is inside
- Fixed large charts reading texels of other charts in lightmaps up to 8k. The tolerance of the triangle and texel overlap test in the UV packer was `1e-5` of the triangle size, enough to miss texels with a filtering weight of over 1% on charts that are thousands of texels wide. It's `1e-6` now

# v0.18.0

- Baking lightmaps takes around 30% less time than v0.17.0 with the same settings, and 35-40% less with dense geometry
  - **Shaders**: 12-15% less with hardware ray tracing, 5-7% with the software BVH, more in scenes with many lights
    - Most of it is from marking `float4` buffer loads as 16 byte aligned (vertices, UVs, BVH nodes and triangles, light tree, lights). Plain pointer loads in Slang only have the 4 byte alignment of their components and can be split into one load for each of them
    - Lights are culled before sampling if they are out of range, below the horizon of the texel, or if the texel is behind an area or disc light
    - The second Sobol dimension is computed with 5 xorshift steps instead of looping over a table of direction numbers
    - Spherical triangle sampling and its inverse for MIS use the Van Oosterom-Strackee solid angle instead of `asin` for each angle, which is also more precise for small triangles
    - The any hit alpha loop is compiled out with a specialization constant if the scene has no transparent geometry
  - **Software CWBVH**: 7-8% less. Build time is about the same because the builder is now multithreaded but higher quality.
    - The SBVH is split down to single triangles with 32 bins instead of 8, followed by 3 subtree reinsertion passes (Meister and Bittner 2018)
    - SAH-optimal collapse to 8-wide nodes (Ylitie et al. 2017), it was greedy before
    - The traversal stack size is a specialization constant set from the BVH depth, it was fixed to 32 entries and could overflow
      - This needs testing on different GPU's in case some drivers reject this constant. 
  - **Shared texels**: 17-20% less, around 30% with dense geometry. Lightmap texels shared by several triangles are traced once instead of once for each triangle
    - The samples of a texel are split between its triangles by coverage and accumulate into the same texel, so they no longer have to be weighted afterwards. The split has a random offset for each texel, otherwise rounding to whole samples would always favor the same triangles
    - Shared texels had up to 4 times the samples of the others, now they have the same amount of noise as the rest of the lightmap
    - Bounces read the average of all triangles in a texel, before they only read the one with the most coverage
    - The lightmap and bounce buffers have one entry for each texel instead of each triangle, and the compaction lookup is one memory load less
    - L0 of Mono SH uses the average normal of the triangles in a texel, it was computed for each one separately
    - Coverage Max Samples and Coverage Min Threshold no longer affect the number of rays
- Reworked leak detection and anti aliasing. It uses a 5x5 mask of usable cells for each visibility entry, stored in the 32 bits of `visibility.w`. No extra rays are traced for each sample
  - Anti aliasing jitters inside the part of the texel covered by the triangle. Before, it jittered by half a texel around the centroid, so partly covered texels also sampled the ones next to them
  - Texels cut by other geometry are now jittered inside the visible part. Before, they used a single position, or moved even if part of the texel was visible
  - Moved samples keep their triangle, with barycentrics outside of it that extend its plane, instead of a position and a packed normal. They now have the geometric normal, anti aliasing and the shadow terminator offset
  - A back face hit no longer moves the texel by itself. 32 hemisphere rays have to confirm that it's inside geometry, and the new position is tested the same way. Rays are followed through overlapping objects
  - Thin meshes that go through themselves, such as cloth with tight folds, no longer have texels moved to the other side. They have small inverted pockets, where a ray hits a back face first and a front face right after it. Pockets up to a quarter of a texel are now skipped when testing if a texel is inside geometry
  - If a thin object only covers the center of a texel, the samples start from the closest cell outside of it instead of right next to the wall
  - Leak Detection is now a setting with Off, Bilinear and Block Compression. Block Compression searches 4 texels along both lightmap axes, the diagonals only reached 2.8 before. 4 more rays go to the corners of the search area, which always finds a way out of a convex object if any part of the area is visible
  - The pass is split into dispatches of 65536 entries to avoid driver timeouts
- Less noise from area and disc lights at the same sample count
  - Solid angle samples of rectangle lights are warped by a bilinear approximation of the receiver cosine
  - Disc lights are sampled directly by area unless the texel is closer than 1.5x the radius. Before, the solid angle of the bounding square was sampled at any distance, and far away about 21% of the samples missed the disc
- Fixed light leaking through a mesh from dim emissive triangles. Light samples with a contribution below 0.001 skipped the shadow ray, but were still added as fully visible
- Fixed light samples of transparent emissive triangles ignoring the alpha. BSDF samples only hit the covered part, so the two MIS strategies didn't agree and the surface was too bright
- Added a footer with the version and links to GitHub and Patreon to the Glim Lightmapper inspector

# v0.17.0

- The Lighting Data Asset is now created without running Unity's lightmapper
  - The scene is no longer closed and reopened when starting a bake
- Removed the Burst dependency, the conservative meshes for the albedo and emission are now built in the native library
- The bake now runs on a thread created by the native library instead of C#
  - Script changes during a bake are reloaded after it finishes
  - The preview is stopped before scripts reload
- Meshes are copied to the native library once and shared by all renderers using them, bakes start faster and use less memory while starting
- UV packing uses the lightmap a lot better, objects get more texels at the same resolution
  - Around 20% more with Split Charts and 13% more with Scale Offset in larger scenes, the margin between charts didn't change
  - Lightmap UVs will be different after baking again
  - Gaps are always filled, removed the Hole Filling setting
  - Packing Iterations is now at least 10
- Large bakes are a lot faster before and after the GPU part
  - Reading back the lightmaps, fixing seams and preparing the texels are faster
- Lower peak memory while denoising, light probes and shadowmasks are now baked before it
  - An 8192 lightmap with Mono SH uses about 4.5 GB less memory and 1 GB less VRAM at the peak
- Fixed failed bakes continuing as if they were successful
- Fixed seams not being found on some surfaces facing exactly along the Z axis
- Light meshes in reflection probes now have the same brightness as the lights in the bake
  - They were too dark before, and now also use the range, falloff and inner spot angle of the light
  - Added support for disc lights
  - Fixed the color temperature being ignored
- Fixed one mesh with infinite UVs shrinking all the other objects in the lightmap group to nothing
- Fixed a possible crash when closing the preview
- Fixed bakes not cancelling while baking shadowmasks
- Fixed bakes failing with an out of memory error in scenes saved with an unknown lightmap mode, the error now says to select it again
- Fixed shadowmask edges being filled incorrectly when baking more than one lightmap group
- Fixed a crash when baking terrains, and terrain lightmaps not being imported

# v0.16.0

- Mono SH lightmaps now have the same brightness as Non-Directional ones on surfaces without a normal map
  - Existing shaders don't need any changes, but scenes will look different after baking again
  - Added a `Mono SH Decode` setting, which has to match the formula your shaders use, Linear or Nonlinear
- Fixed Mono SH directions being too strong and clipped where L0 is brighter than 0.5

# v0.15.1

- Fixed the lightmapper failing on some GPUs without ray query support https://github.com/z3y/glim/pull/43
  - Shaders are now compiled in two variants, hardware ray query and software BVH, and the matching one is loaded for the selected device
- Fixed the Linux library failing to load on older distros with `GLIBC_2.38 not found`
  - Now built on Ubuntu 22.04, requiring glibc 2.35 or newer
- Removed clicks from the bake complete sound https://github.com/z3y/glim/pull/41

# v0.15.0

- Added Vulkan Device selection to the lightmapper inspector, saved per machine
  - Automatic keeps the previous behavior, preferring a discrete GPU with ray query support
- Batching Static renderers with GPU instanced materials can now use SplitCharts UV packing
  - Static batching takes precedence over GPU instancing, so they still get the generated UV mesh
  - Renderers using a shader with the DisableBatching tag fall back to ScaleOffset instead

# v0.14.0

- The preview is now shown directly in the Scene view instead of the preview window
  - Drawn as a full screen quad before post processing, so the Scene view post processing (bloom, tonemapping, color grading) applies to it
  - Ambient occlusion is applied to it too, Post Processing v2 on Built-in and Screen Space Ambient Occlusion on URP
  - Frames are now linear HDR (RGBA16F) instead of 8 bit sRGB
  - Follows the Scene view camera exactly: position, rotation, field of view and orthographic mode, moving the Scene view camera restarts the preview
  - Make sure the debug views are turned off in order to see the preview
- Added a progress bar for the UV packer
- Environment lighting now follows the Source set in the lighting window instead of always using the skybox material
  - Skybox, Gradient and Color are supported, Gradient is generated from the sky, equator and ground colors
- Light Probe Deringing now only applies to direct light
  - Ringing comes from sharp punctual lights, indirect light is already smooth and was only getting blurred
- Directions below the actual triangle are no longer shaded
  - With smooth normals part of the cosine lobe can point under the geometry, light can't arrive from there so it now counts as zero
- Leak detection now also checks diagonal directions
- Cosine hemisphere and Disc light sampling now use concentric disk mapping, which keeps the sample stratification intact and slightly reduces noise
- Increased default Light Probe Radius to 0.05

# v0.13.0

- Implemented a light tree for emissive meshes
  - Replaces the Multiple Importance Sampling option, it's now called Light Tree and is on by default
  - Emissive triangles are picked based on their importance (distance, orientation and brightness) instead of uniformly at random, similar to pbrt and Cycles
  - Greatly reduces noise from emissive meshes, especially in scenes with a lot of emissive triangles or small and bright ones
  - Brightness of each emissive triangle is now estimated from multiple points on the triangle, instead of only checking if it's emissive or not
  - Affects lightmaps, light probes and light volumes
- Implemented solid angle sampling for emissive triangles
  - Reduces noise from large emissive triangles close to the surface
  - Falls back to area sampling for very small or very large triangles where it's numerically unreliable
- Fixed incorrect MIS weights for emissive meshes
  - BSDF pdf was a constant instead of using the cosine
- Improved Rectangle and Disc lights
  - Now sampled uniformly by solid angle instead of by area, which reduces noise when they are close to surfaces
  - Light cookies still work the same
- Implemented Double Sided Global Illumination
  - Uses the Double Sided Global Illumination option on materials, same as Unity
  - Back faces now get their own texels, so bounce rays hitting the back side of these meshes pick up lighting instead of being black
  - Works in the preview window too
- Implemented a shadow terminator fix
  - Based on "Hacking the Shadow Terminator" (Hanika 2021), adapted from Cycles
  - Shadow rays near the terminator start from a point lifted towards the smooth surface the vertex normals describe
  - Fixes blocky shadow artifacts on low poly meshes with smooth normals, this replaces the workaround removed in v0.12.0
  - Applies to direct lights, emissive meshes, shadowmasks and the preview window
  - On by default, can be disabled per renderer with `GlimRendererSettings` for meshes with bad normals (e.g. smooth normals across hard corners)
- Implemented light probe occlusion for shadowmask mode
  - Light probes now store occlusion for mixed lights, so dynamic objects get shadowmask shadows too
  - Written directly into the Lighting Data Asset
- Implemented Adaptive Probe Volumes support
  - Glim plugs into Unity's APV bake as the lighting backend, Unity still handles probe placement and serialization
  - APV probes get baked together with the rest of the light probes, including probe occlusion
  - Requires Unity 6 (render pipelines core 17)
- Shadowmasks now support soft shadows
  - Uses the light shadow radius or angle, same as direct lights
  - Sample count is raised to the direct light sample count when there are soft shadows, since shadowmasks are not denoised
- Seam fixer now skips seams with high contrast
  - High contrast is usually real lighting, for example a shadow edge lying on the seam, so it fades out the constraint instead of forcing both sides to match
  - Results are also clamped to the original range which removes the dark blotches it could create before
  - Uses the longer side of the seam to decide the sample count, so a side with higher texel density isn't undersampled
- Each indirect bounce after the first now uses half the samples of the previous one, with a minimum of 64
  - Later bounces carry less energy and are lower frequency, so this speeds up baking with more bounces without much visible difference
- Increased default indirect samples to 512
- Texels are now sorted in Morton order for better ray coherence
- Fixed some correlation between random samples of different baking stages
- Fixed Indirect Multiplier not affecting Combined SH lightmaps and the direction of Dominant Direction lightmaps
- UV packing is now ~2x faster
- Added an option to play a sound when the bake finishes or fails (thanks [Pesky12](https://github.com/pesky12))
- Benchmark timings are now logged in one line
- Implemented semi-transparent shadows for alpha blended (Transparent) materials
  - Shadows are no longer only fully blocked or not, light is reduced by the alpha of every transparent surface it passes through
  - Works with both Hardware and Software Ray-Tracing
  - Alpha tested (Cutout) materials still use the cutoff, grass and tree leaf materials are treated as cutout
  - Material color alpha is now multiplied with the alpha texture for both blended and cutout materials
  - Bounce rays pass through blended materials based on their alpha
  - Light probe occlusion and shadowmasks get partial occlusion too
- Implemented transmission for alpha blended materials
  - The covered part of the material can let light through tinted by its albedo, for colored shadows like tinted glass
  - Off by default, set per renderer with the new `GlimRendererSettings` component
- Added a `GlimRendererSettings` component for per renderer bake settings
  - Editor only, only affects the bake and doesn't change the materials
  - Double Sided GI override (Material, On, Off)
  - Emission multiplier, scales the baked emission of a renderer without using any extra memory, 0 removes it as a light source
  - Transmission
  - UV packing override (Group, ScaleOffset, SplitCharts)
  - Shadow terminator fix toggle
- ScaleOffset and SplitCharts UV packing can now be mixed in one lightmap group
  - Renderers that aren't Batching Static or have a GPU instanced material automatically use ScaleOffset in SplitCharts groups
- LODs now share the LOD0 lightmap
  - Only LOD0 is baked, lower LODs use the same lightmap and scale offset as LOD0, so their lightmap UVs need to match LOD0
  - LOD0 renderers with lower LODs always use ScaleOffset packing
  - Fixed lower LODs getting baked when assigned to a lightmap group with a Lightmap Group Selector
- The preview now opens in a Unity editor window instead of a separate GLFW window
  - Frames are read back to the CPU and uploaded to a texture, so it works with any editor graphics API (DirectX 11, DirectX 12, OpenGL Core and Vulkan)
  - Render resolution follows the window size, with a resolution scale option (100%, 75%, 50%, 25%) that is remembered
  - Samples and bounces moved from the Glim Lightmapper component to the preview window top bar, changing them restarts the preview
  - Frame throttling follows the editor Interaction Mode preference instead of its own setting
  - Same controls as before: hold right mouse to look, WASD to move, Q/E down/up, Shift faster, Ctrl slower, R restart, Esc to close
  - Removed the preview width, height, throttle, samples and bounces settings from the Glim Lightmapper component
- GLFW is no longer included in the plugin, it's only used for the standalone preview in tests or with the `glfw` cargo feature
- Fixed preview throttling alternating between long and short frames
- Preview should now work on macOS
- Albedo and emission atlases are now rendered conservatively
  - Fixes holes from thin or tiny triangles that didn't cover any texel center, without modifying material shaders
  - Each triangle is expanded on the CPU to cover every texel it touches (at most half a texel), with vertex attributes extrapolated so textures keep lining up
  - Drawn once before the regular jittered meta passes, so it only fills texels they miss
  - Built in parallel with Burst and shared between the albedo and emission atlases
  - Requires the Burst package, without it the conservative pass is skipped and an error is logged

# v0.12.5

- Fixed errors caused by meshes without UV0
  - This is required for sampling alpha, it will use UV1 instead
- Added log errors for meshes without both UV0 and UV1 or normals
- Clear button now deletes lightmap textures as well
- Refactored how .meta files are created for lightmap textures
  - This should fix issues caused by unity importing textures too early, for example when asset auto refresh is enabled
  - If the lightmaps didn't have proper import settings before, (for example looked incorrect on different platforms like android) press Clear and bake again
- Fixed incorrect directional lightmap encoding

# v0.12.4

- Handle some potential memory bugs with the new preview light updates

# v0.12.2

- Implemented sync for light properties
  - Changes to light settings affect the preview window now without having to relaunch it
  - Limited only to certain properties (example light cookie textures do not change)
- Preview window is now always on top
- Fixed artifacts on certain AMD GPUs
- Setting sample count to 0 now allows skipping certain baking stages
  - For example to completely disable emission set direct emission samples to 0


# v0.12.0

- Implemented anti-aliasing
  - Barycentris jittered up to half a texel size on every sample
  - Multiple jitter attempts until the jittered bary falls inside the triangle, similar to Cycles
  - Allows lightmaps to capture more detail, for example shadows from thin triangles and reduces jagged lines
- Implemented multi-sampling
  - Barycentrics and primitive IDs are now generated on the CPU with higher precision and more control, instead of rasterizing triangles on a GPU
  - Gets written directly into a compacted buffer instead of compacting later
  - Triangles that would previously overlap with conservative rasterization now get baked on their own, and the result weighted by their coverage
  - This means that if a lightmap texel covers multiple triangles it can now be shaded more accurately because it accounts for lighting from multiple sides
  - Coverage Min Threshold setting (default 0.05)
    - Specifies how much a texel should cover a triangle to be considered for baking
    - Texels covered only by one triangle (for example on outer edges of a mesh) are always used, no matter the threshold
  - Coverage Max Samples setting (default 4)
    - Samples generated at the same lightmap texel are sorted by their coverage
    - This option discards all samples above this value
- Refactored how leaks from back faces are detected
  - Anti-aliasing means that a leak ray test would have to run on every sample which would be too slow
  - Implemented a workaround for that by disabling anti-aliasing for texels that can leak to keep high performance
  - Picks the closest back face now instead of the one it first hits
    - This fixes leaks properly in cases where texels can hit multiple backfaces
  - Added a toggle since even leaks can look decent now with anti-aliasing
    - It is still on by default however, because block compression creates a lot of artifacts in such high contrast areas
    - This would require something like an RGB9e5 32 bit Shared Exponent Float format to look decent
- Slightly improved precision of barycentrics
  - Previously uvs were premultiplied by resolution which could potentially make precision worse
  - Resolution is now efficeintly stored per vertex and used when needed (only 4 bits since its a power of 2)
- Refactored shadow mask baking
  - Shadowmasks are now anti-aliased as well
- Removed a min clamp for light radius, so it can now actually be 0 
  - This was just a workaround because there was no anti-liasing before
- Removed the previously used workaround for shadow terminator artifacts on low poly meshes
  - This caused issues with some other geometry, it will be replaced eventually with something better
- Refactored how texels are dilated
  - Instead of just checking which valid pixel is the closest it now also respects coverage
  - This should reduce a few more leaks
- Refactored how empty texels are filled to reduce block compression artifacts
- Fixed a missing bounce from direct mixed lights for light probes
- Improved the performance of the preview shader
- Improved lightmapper inspector

# v0.11.0

- New higher quality UV packing mode: Split Charts
  - Each mesh is split into multiple charts and allows individual UV islands to get packed separately and more efficiently
  - Generated UV Meshes are stored in the Lighting Data Asset file itself, which Unity applies at runtime
  - At build time these UVs get merged into the statically batched mesh, without taking up additional memory
  - Only works with static batching
- GlimLightmapGroupSelector now works on Unity Terrains
  - Allows overriding the terrain lightmap resolution

# v0.10.0

- Implemented full resolution alpha texture sampling
  - Previously the alpha resolution was limited by the lightmap group resolution
  - The meta pass does not contain alpha information so it comes from material properties
  - Gets alpha from textures by property names _MainTex and _BaseMap, along with their scale and offset
  - Applies _Cutoff and _Color.a values
  - Handles Repeat and Clamp texture modes
  - This can be further expanded to cover more shaders with common property names
- Fixed a compile error in unity 6000
- Added additional validation checks for meshes
  - Objects with RectTransform are now skipped
  - Non triangle MeshTopology (such as Quads) now log an error instead of crashing

# v0.9.2

- Software BVH creation is now 60% faster, ray tracing performance is the same
- Fixed artifacts with some renderers with shadow casting set to off
- Added more information to the preview window title
- Warning log for objects with scale in lightmap 0
- Fixed validation layers not logging inside Unity console when enabled

# v0.9.1

- Seam fixer now searches for seams between different meshes too globally
  - If the meshes are on the same lightmap group and both have Stitch Seams enabled on the renderer seams will be stitched
  - Scenes made with modular assets can benefit from this
- Refactored logs and added more useful information

# v0.9.0

- Implemented shadow mask baking
- Reverted the change for URP light falloff since it was incorrect
- GlimAdditionalLightSettings now draws a shadow radius gizmo too

# v0.8.0

- Implemented Mesh Renderer component Cast Shadows option
  - Set to Off to prevent a mesh from casting shadows
  - Any other value then Off casts shadows from both sides
  - Useful for having lights inside meshes
- Implemented Light component No Shadows option
   - Previously all lights would cast shadows, even if the Shadow Type was set to No Shadows
- Much less visible seams, especially with directional lightmaps
- Allow renderers to contribute to baked lighting without taking up lightmap space at runtime
  - Toggle `Discard` on a lightmap group to skip saving it
  - Useful for using light probes or light volumes at runtime instead of lightmaps
  - This feature still requires proper lightmap UVs for best results, as it relies on the Meta pass for albedo and emission
  - Check https://github.com/z3y/glim/issues/19 for more details
- New Editor GUI for the GlimLightmapGroupSelector component
  - `New` button creates a new GlimLightmapGroup scriptable object in the current scene folder
  - Inlines the editor for the GlimLightmapGroup directly on the selector component for easier edits

# v0.7.0

- Added Ambient Occlusion baking
 - AO intensity and range parameters
 - Affects indirect light only
- Implemented faster GPU denoising
  - Open Image Denoise can now use other devices like CUDA, SYCL, HIP, METAL instead of only CPU
  - Logs currently selected device when baking
  - Results should be visually identical
- Added disc light type
- Implemented light cookies for Directional, Spot, Point, Rectangle and Disc lights
  - Directional cookie size
  - Colored cookie textures (uses only RGB channels)
  - This behavior does not match BIRP lights yet since they only sample alpha
  - Another difference is the spot cone attenuation is always applied, unlike in built-in
  - This behavior matches URP (and is likely more desirable anyways)
- Added a new component `GlimAdditionalLightSettings`
  - For additional settings for baking you can attach it to a Unity Light
  - Exposes the inner angle for spot lights and draws a gizmo for the Built-In render pipeline
  - Adds a Rectangle and Disc Light option for a cookie texture
- Implemented skybox reflection probe
  - Previously it was missing and was just sampling a default black cubemap
- Calculate ambient probe (the single global light probe that exists by default) with Unity apis instead of baking it in the lightmapper
  - This makes it sligtly more consistent, less hacky, and scales with the skybox intensity slider properly
- The skybox cubemap now uses the resolution set in the lighting window environment tab
- Added global multiplier for emissive materials
- Respect the stitch seams option on unity renderer components
- Matched the legacy light falloff of BIRP lights exactly
- Adjusted the light attenuation for Inverse Square mode to match URP lights
  - This results in lights being slightly brighter up close
- Added more tooltips
