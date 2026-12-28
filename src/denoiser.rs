//! Denoises the compacted texels on the GPU while baking, see denoise_filter.slang.
//!
//! Every lighting term is accumulated in the lightmap and moved to the denoised result once it's finished. A copy after
//! the first half of the samples is enough to get two independent results out of it, the difference between them is the
//! noise. All bounces are denoised together, the noise of one is averaged by the rays of the next one anyway.

use ash::vk;

use crate::{
    Glim, as_bytes,
    bindings::Denoiser,
    buffer::Buffer,
    compute_shader::ComputeShader,
    raster::{Compaction, morton_encode},
    shader::{RayTracingData, ShaderBindings, ShaderName, load_compute_shader},
    vulkan_context::VulkanContext,
    zero_buffer,
};

/// Texels of a lightmap that are filtered at once, larger ones are split into several regions
const REGION_SIZE: u32 = 512;
/// Every pass reads texels outside of the ones it writes, so the earlier ones have to include a border around the region.
/// This is the one of the samples, has to match denoise.slang.
const BORDER: u32 = 52;
/// Borders of the results
const FIRST_BORDER: u32 = 36;
const SECOND_BORDER: u32 = 24;
const WIDE_BORDER: u32 = 8;
const GROUP_SIZE: u32 = 8;

/// Values of each texel in denoise_state.slang without the directional ones, three half floats each
const STATE_VALUES: u64 = 4;

// PreparePass
const LOAD: u32 = 0;
const DEVIATION: u32 = 1;
const FIRST_DEVIATION: u32 = 2;
const SECOND_DEVIATION: u32 = 3;
const COPY: u32 = 4;
const PATCH: u32 = 5;
// StatePass
const SPLIT: u32 = 0;
const NEXT_BOUNCE: u32 = 1;
const LOAD_RESULT: u32 = 2;
const STORE_INPUT: u32 = 3;
// SmoothPass
const SMOOTH_WIDE: u32 = 0;
const SMOOTH_LAST: u32 = 1;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PushConstants {
    rt: RayTracingData,

    compaction: vk::DeviceAddress,
    lightmaps_info: vk::DeviceAddress,
    texel_triangles: vk::DeviceAddress,
    lightmap: vk::DeviceAddress,

    state: vk::DeviceAddress,
    scratch: vk::DeviceAddress,

    texel_count: u32,

    origin: u32,
    /// pass | border << 8 | size << 16
    dispatch: u32,
    lightmap_group: u32,

    half_fraction: f32,
    output_scale: f32,
}

#[repr(C, align(8))]
struct StatePushConstants {
    lightmap: vk::DeviceAddress,
    state: vk::DeviceAddress,
    texel_count: u32,
    pass: u32,
    first_bounce: u32,
    pad: u32,
}

/// Front or back faces of a lightmap group
struct Layer {
    group: u32,
    front_face: bool,
    resolution: u32,
    enabled: bool,
    /// origins of the regions that have any texels
    regions: Vec<[u32; 2]>,
}

pub struct GlimDenoiser {
    copy: ComputeShader,
    prepare: ComputeShader,
    first: ComputeShader,
    filter: ComputeShader,
    smooth: ComputeShader,
    state: Buffer,
    lightmap: vk::Buffer,
    scratch: Buffer,
    layers: Vec<Layer>,
    push: PushConstants,
}

/// Samples that are finished when `GlimDenoiser::split` has to be called
pub fn half_samples(samples: u32) -> u32 {
    samples / 2
}

impl GlimDenoiser {
    /// None if no lightmap uses it
    pub fn new(
        app: &Glim,
        texel_count: usize,
        compaction: &Compaction,
        compaction_buffer: &Buffer,
        lightmaps_info: &Buffer,
        texel_triangles: &Buffer,
        lightmap: &Buffer,
    ) -> Option<GlimDenoiser> {
        let mut layers = Vec::with_capacity(app.groups.len() * 2);
        let mut region_size = 0;
        for i in 0..app.groups.len() * 2 {
            if compaction.offsets[i] == u32::MAX {
                continue;
            }
            let group = (i % app.groups.len()) as u32;
            let settings = &app.groups[group as usize].settings;
            let layer = Layer {
                group,
                front_face: i < app.groups.len(),
                resolution: settings.width,
                enabled: settings.denoiser == Denoiser::Glim,
                regions: find_regions(compaction, i, settings.width),
            };
            if layer.enabled {
                region_size = region_size.max(layer.resolution.min(REGION_SIZE));
            }
            layers.push(layer);
        }
        if region_size == 0 {
            return None;
        }

        let load = |name, push_constants_size| {
            load_compute_shader(
                &app.vk,
                name,
                &app.constants,
                &ShaderBindings::default(),
                push_constants_size,
            )
        };
        let load_filter = |name| load(name, size_of::<PushConstants>());

        let directional_count = app.config.lightmap_mode.directional_count() as u64;
        // the values of a texel start at a multiple of 4 bytes
        let state_bytes = ((STATE_VALUES + directional_count) * 3).div_ceil(2) * 4;
        let state = Buffer::empty(
            &app.vk,
            "Denoiser State".to_owned(),
            texel_count as u64 * state_bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        zero_buffer(&app.vk, &state);
        // see DENOISE_LAYER
        let stride = (region_size + BORDER * 2) as u64;
        let scratch = Buffer::empty(
            &app.vk,
            "Denoiser Scratch".to_owned(),
            stride * stride * 4 * 16,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );

        let push = PushConstants {
            rt: app.rt_data(),
            compaction: compaction_buffer.gpu_address,
            lightmaps_info: lightmaps_info.gpu_address,
            texel_triangles: texel_triangles.gpu_address,
            lightmap: lightmap.gpu_address,
            state: state.gpu_address,
            scratch: scratch.gpu_address,
            texel_count: texel_count as u32,
            origin: 0,
            dispatch: 0,
            lightmap_group: 0,
            half_fraction: 0.0,
            output_scale: 0.0,
        };
        const { assert!(size_of::<PushConstants>() <= 128) };

        Some(GlimDenoiser {
            copy: load(ShaderName::DenoiseState, size_of::<StatePushConstants>()),
            prepare: load_filter(ShaderName::DenoisePrepare),
            first: load_filter(ShaderName::DenoiseFirst),
            filter: load_filter(ShaderName::DenoiseFilter),
            smooth: load_filter(ShaderName::DenoiseSmooth),
            state,
            lightmap: lightmap.buffer,
            scratch,
            layers,
            push,
        })
    }

    pub fn destroy(&mut self, vk: &VulkanContext) {
        self.copy.destroy(vk);
        self.prepare.destroy(vk);
        self.first.destroy(vk);
        self.filter.destroy(vk);
        self.smooth.destroy(vk);
        self.state.destroy(vk);
        self.scratch.destroy(vk);
    }

    /// See denoise_state.slang, only the input of the bounces is read by other shaders
    pub fn state_address(&self) -> vk::DeviceAddress {
        self.state.gpu_address
    }

    /// Clears the lightmap, call before the first sample of every term
    pub fn begin(&self, vk: &VulkanContext) {
        let cmd = vk.begin_single_use_cmd();
        unsafe {
            vk.device
                .cmd_fill_buffer(cmd, self.lightmap, 0, vk::WHOLE_SIZE, 0);
        }
        vk.end_single_use_cmd(cmd);
    }

    /// Call after the first half of the samples of a term, see `half_samples`. For bounces after each one.
    pub fn split(&self, vk: &VulkanContext, first_bounce: bool) {
        self.dispatch_state(vk, SPLIT, first_bounce);
    }

    /// The samples of the finished bounce become the input of the next one
    pub fn next_bounce(&self, vk: &VulkanContext, first_bounce: bool) {
        self.dispatch_state(vk, NEXT_BOUNCE, first_bounce);
    }

    /// Replaces the lightmap with all denoised light
    pub fn load_result(&self, vk: &VulkanContext) {
        self.dispatch_state(vk, LOAD_RESULT, true);
    }

    /// The first bounce starts from what is in the lightmap
    pub fn store_bounce_input(&self, vk: &VulkanContext) {
        self.dispatch_state(vk, STORE_INPUT, true);
    }

    fn dispatch_state(&self, vk: &VulkanContext, pass: u32, first_bounce: bool) {
        let push = StatePushConstants {
            lightmap: self.push.lightmap,
            state: self.state.gpu_address,
            texel_count: self.push.texel_count,
            pass,
            first_bounce: first_bounce as u32,
            pad: 0,
        };
        let cmd = vk.begin_single_use_cmd();
        unsafe {
            vk.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.copy.pipeline);
            vk.device.cmd_push_constants(
                cmd,
                self.copy.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            vk.device
                .cmd_dispatch(cmd, push.texel_count.div_ceil(64), 1, 1);
        }
        vk.end_single_use_cmd(cmd);
    }

    /// Denoises the samples in the lightmap and adds them to the result
    pub fn denoise(&self, app: &Glim, samples: u32, output_scale: f32) {
        let half = half_samples(samples);
        let mut push = self.push;
        push.half_fraction = half as f32 / samples as f32;
        push.output_scale = output_scale;

        for layer in &self.layers {
            push.lightmap_group = layer.group | (layer.front_face as u32) << 31;
            let size = layer.resolution.min(REGION_SIZE);

            for [x, y] in &layer.regions {
                if app.job.is_cancelled() {
                    return;
                }
                push.origin = x | y << 16;
                let dispatch = |cmd, shader, pass, border| {
                    dispatch(app, cmd, shader, push, size, pass, border);
                };

                // nothing to compare with a single sample
                if !layer.enabled || half == 0 {
                    let cmd = app.vk.begin_single_use_cmd();
                    dispatch(cmd, &self.prepare, COPY, 0);
                    app.vk.end_single_use_cmd(cmd);
                    continue;
                }

                // One submit for each filter pass, everything at once could take long enough for the driver to time out
                // on slow GPUs
                let cmd = app.vk.begin_single_use_cmd();
                dispatch(cmd, &self.prepare, LOAD, BORDER);
                dispatch(cmd, &self.prepare, PATCH, BORDER);
                dispatch(cmd, &self.prepare, DEVIATION, BORDER);
                dispatch(cmd, &self.first, 0, FIRST_BORDER);
                app.vk.end_single_use_cmd(cmd);

                let cmd = app.vk.begin_single_use_cmd();
                dispatch(cmd, &self.prepare, FIRST_DEVIATION, FIRST_BORDER);
                dispatch(cmd, &self.filter, 0, SECOND_BORDER);
                app.vk.end_single_use_cmd(cmd);

                let cmd = app.vk.begin_single_use_cmd();
                dispatch(cmd, &self.prepare, SECOND_DEVIATION, SECOND_BORDER);
                dispatch(cmd, &self.smooth, SMOOTH_WIDE, WIDE_BORDER);
                dispatch(cmd, &self.prepare, FIRST_DEVIATION, WIDE_BORDER);
                dispatch(cmd, &self.smooth, SMOOTH_LAST, 0);
                app.vk.end_single_use_cmd(cmd);
            }
        }
    }
}

/// Large parts of a lightmap can be empty, especially of the back faces
fn find_regions(compaction: &Compaction, layer: usize, resolution: u32) -> Vec<[u32; 2]> {
    let size = resolution.next_power_of_two().min(REGION_SIZE);
    // cells are in Morton order, so each region has its own range of words
    let words = (size as usize * size as usize).div_ceil(32);
    let offset = compaction.offsets[layer] as usize;

    let mut regions = Vec::new();
    for y in (0..resolution).step_by(REGION_SIZE as usize) {
        for x in (0..resolution).step_by(REGION_SIZE as usize) {
            let first = offset + (morton_encode(x, y) >> 5) as usize;
            let last = (first + words).min(compaction.words.len());
            if compaction.words[first.min(last)..last]
                .iter()
                .any(|word| word[0] != 0)
            {
                regions.push([x, y]);
            }
        }
    }
    regions
}

/// Waits for everything before it, each pass reads what the last one wrote
fn dispatch(
    app: &Glim,
    cmd: vk::CommandBuffer,
    shader: &ComputeShader,
    mut push: PushConstants,
    size: u32,
    pass: u32,
    border: u32,
) {
    push.dispatch = pass | border << 8 | size << 16;

    let vk = &app.vk.device;
    let groups = (size + border * 2).div_ceil(GROUP_SIZE);
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    unsafe {
        vk.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        vk.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, shader.pipeline);
        vk.cmd_push_constants(
            cmd,
            shader.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            as_bytes(&push),
        );
        vk.cmd_dispatch(cmd, groups, groups, 1);
    }
}
