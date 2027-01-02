# Why there is no partial baking

Baking only a region, a selection of renderers or some of the lightmap groups of a scene is not supported, and it's not worth trying to add. Every way of doing it either saves almost no time or gives wrong lighting. This explains why, so it doesn't have to be worked out again.

## Every bounce needs the whole scene

`bake_indirect` doesn't trace full paths. Each bounce traces one ray per sample, looks up the texel at the hit point and reads its light from the buffer of the previous bounce (`shaders/bake_indirect.slang`). The first buffer has the direct lighting.

For bounce N, a texel needs bounce N-1 of every surface its rays can hit. Those surfaces need bounce N-2 of everything they can hit, and so on. After a bounce or two that is most of the scene, no matter how small the region is.

Light probes have the same dependency, `bake_sh.slang` reads the lightmaps at its hit points.

## What has been considered

### Trace only the texels in the region

Rays that leave the region hit texels with no light in the cache. All indirect light from outside is missing and the region is too dark.

### Bake everything, write only the region

The result is correct, but there is nothing to gain. Direct lighting and all bounces except the last are still needed for the whole scene. Only the last bounce outside of the region can be skipped, and the sample count is halved for each bounce (`bounce_sample_count`), so it's one of the cheapest.

### Use the lightmaps of the last bake as the cache

This is the only one that would be much faster, and the result is wrong:

- The old lightmaps don't include the change that the region is baked again for. Light that leaves the region and bounces back is out of date.
- The change also affects surfaces outside of the region, but they keep their old lighting. This leaves a visible step at the border.
- Errors stay in the lightmaps and are read by the next partial bake. The result depends on which regions were baked before and in what order, and only a full bake fixes it.
- The files don't contain what the cache needs. They have the sum of all bounces with the indirect intensity applied, after dilation and seam fixing. The cache needs the unscaled diffuse light of each covered texel, so it would have to be saved separately.

### Trace full paths instead of using the cache

Texels no longer depend on each other, so a region can be traced alone. This was already tried on the `path-tracer` branch (`608976b`), which removes the cache completely, for the light probes too. The results were worse and noisier than with the cache, so it wasn't merged.

It wasn't a naive path tracer. It had next event estimation at every vertex with all local lights in the light tree, MIS with the power heuristic between light samples and hits on emissive triangles, and Russian roulette. Path guiding was also tried there and removed: it helped in a closed interior, but was a net loss in the benchmark scene.

The cache is less noisy because each ray reads the light of a texel that already has the average of all its samples. A path only has a single sample of it at every vertex. Partial baking would make every full bake slower to get the same quality, and surfaces outside of the region would still keep their old lighting, so the step at the border remains.

## The output is also for the whole scene

These could be solved, but they add a lot of complexity on top of the problems above:

- UVs are packed again for each lightmap group on every bake. Changing one renderer can move all others in its group, and their old texels are then in the wrong place. The smallest possible region is a whole group, not an area of the scene.
- Shadowmask channels are assigned by coloring a graph of all overlapping mixed lights (`ShadowMaskChannelAssigner.cs`). Changing one light can change the channels of others outside of the region, and their old shadowmasks no longer match.
- Every bake creates a new `LightingDataAsset` with all lightmaps, renderers, lights and probes, and replaces the old one. A partial bake would have to merge the two.

## What to do instead

- Use the realtime preview while changing the lighting.
- Use fewer samples or a lower resolution for test bakes.
- Split areas that don't affect each other into separate scenes. No light bounces between them.
- Make full bakes faster, it helps everyone and has none of these problems.
