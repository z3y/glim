//! Denoises the compacted texels on the GPU while baking, see denoise_filter.slang.
//!
//! Every lighting term is accumulated separately from the lightmap. A copy after the first half of the samples is
//! enough to get two independent results out of it, the difference between them is the noise. Bounces start from
//! the denoised result of the previous one.

use ash::vk;

use crate::{
    Glim, as_bytes,
    bindings::Denoiser,
    buffer::Buffer,
    compute_shader::ComputeShader,
    raster::Compaction,
    shader::{RayTracingData, ShaderBindings, ShaderName, load_compute_shader},
    vulkan_context::VulkanContext,
};

/// Texels of a lightmap that are filtered at once, larger ones are split into several regions
const REGION_SIZE: u32 = 512;
/// Every pass reads texels outside of the ones it writes, so the earlier ones have to include a border around the region.
/// This is the one of the samples, has to match denoise.slang.
const BORDER: u32 = 64;
/// Borders of the results
const FIRST_BORDER: u32 = 48;
const SECOND_BORDER: u32 = 32;
const WIDE_BORDER: u32 = 8;
/// Rows for each dispatch, a whole region could take long enough for the driver to time out on slow GPUs
const DISPATCH_ROWS: u32 = 256;
const GROUP_SIZE: u32 = 8;

const TEXEL_BYTES: u64 = 3 * size_of::<f32>() as u64;

// PreparePass
const LOAD: u32 = 0;
const DEVIATION: u32 = 1;
const FIRST_DEVIATION: u32 = 2;
const SECOND_DEVIATION: u32 = 3;
const COPY: u32 = 4;
const PATCH: u32 = 5;
// FilterPass
const FIRST: u32 = 0;
const SECOND: u32 = 1;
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

    accumulated: vk::DeviceAddress,
    scratch: vk::DeviceAddress,

    texel_count: u32,

    origin: u32,
    /// pass | border << 8 | size << 16
    dispatch: u32,
    lightmap_group: u32,
    first_row: u32,

    half_scale: f32,
    half_fraction: f32,
    output_scale: f32,
}

/// Front or back faces of a lightmap group
struct Layer {
    group: u32,
    front_face: bool,
    resolution: u32,
    enabled: bool,
}

pub struct GlimDenoiser {
    prepare: ComputeShader,
    filter: ComputeShader,
    smooth: ComputeShader,
    accumulated: Buffer,
    scratch: Buffer,
    layers: Vec<Layer>,
    texel_count: u64,
    directional_count: u64,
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
            };
            if layer.enabled {
                region_size = region_size.max(layer.resolution.min(REGION_SIZE));
            }
            layers.push(layer);
        }
        if region_size == 0 {
            return None;
        }

        let load = |name| {
            load_compute_shader(
                &app.vk,
                name,
                &app.constants,
                &ShaderBindings::default(),
                size_of::<PushConstants>(),
            )
        };

        let directional_count = app.config.lightmap_mode.directional_count() as u64;
        let texel_count = texel_count as u64;
        let accumulated = Buffer::empty(
            &app.vk,
            "Denoiser Samples".to_owned(),
            texel_count * TEXEL_BYTES * (3 + directional_count),
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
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
            accumulated: accumulated.gpu_address,
            scratch: scratch.gpu_address,
            texel_count: texel_count as u32,
            origin: 0,
            dispatch: 0,
            lightmap_group: 0,
            first_row: 0,
            half_scale: 0.0,
            half_fraction: 0.0,
            output_scale: 0.0,
        };
        const { assert!(size_of::<PushConstants>() <= 128) };

        Some(GlimDenoiser {
            prepare: load(ShaderName::DenoisePrepare),
            filter: load(ShaderName::DenoiseFilter),
            smooth: load(ShaderName::DenoiseSmooth),
            accumulated,
            scratch,
            layers,
            texel_count,
            directional_count,
            push,
        })
    }

    pub fn destroy(&mut self, vk: &VulkanContext) {
        self.prepare.destroy(vk);
        self.filter.destroy(vk);
        self.smooth.destroy(vk);
        self.accumulated.destroy(vk);
        self.scratch.destroy(vk);
    }

    /// Same layout as the lightmap, the samples of one term are added to it
    pub fn samples_address(&self) -> vk::DeviceAddress {
        self.accumulated.gpu_address
    }

    fn first_half_offset(&self) -> u64 {
        self.texel_count * TEXEL_BYTES * (1 + self.directional_count)
    }

    fn bounce_input_offset(&self) -> u64 {
        self.first_half_offset() + self.texel_count * TEXEL_BYTES
    }

    /// Diffuse light that the next bounce starts from, without the indirect intensity
    pub fn bounce_input_address(&self) -> vk::DeviceAddress {
        self.accumulated.gpu_address + self.bounce_input_offset()
    }

    /// The first bounce starts from the whole lightmap instead of the last term
    pub fn copy_bounce_input(&self, vk: &VulkanContext, lightmap: &Buffer) {
        self.copy(vk, lightmap, self.bounce_input_offset());
    }

    /// Call before the first sample of every term
    pub fn begin(&self, vk: &VulkanContext) {
        let cmd = vk.begin_single_use_cmd();
        unsafe {
            vk.device
                .cmd_fill_buffer(cmd, self.accumulated.buffer, 0, self.first_half_offset(), 0);
        }
        vk.end_single_use_cmd(cmd);
    }

    /// Call after the first half of the samples, see `half_samples`
    pub fn split(&self, vk: &VulkanContext) {
        self.copy(vk, &self.accumulated, self.first_half_offset());
    }

    fn copy(&self, vk: &VulkanContext, src: &Buffer, dst_offset: u64) {
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset,
            size: self.texel_count * TEXEL_BYTES,
        };
        let cmd = vk.begin_single_use_cmd();
        unsafe {
            vk.device
                .cmd_copy_buffer(cmd, src.buffer, self.accumulated.buffer, &[region]);
        }
        vk.end_single_use_cmd(cmd);
    }

    /// Adds the denoised samples to the lightmap.
    ///
    /// `average`: the samples were averaged by the shader, otherwise each one was divided by `samples` and added.
    pub fn denoise(&self, app: &Glim, samples: u32, average: bool, output_scale: f32) {
        let half = half_samples(samples);
        let mut push = self.push;
        push.half_fraction = half as f32 / samples as f32;
        push.half_scale = if average || half == 0 {
            1.0
        } else {
            samples as f32 / half as f32
        };
        push.output_scale = output_scale;

        for layer in &self.layers {
            push.lightmap_group = layer.group | (layer.front_face as u32) << 31;
            let size = layer.resolution.min(REGION_SIZE);

            for y in (0..layer.resolution).step_by(REGION_SIZE as usize) {
                for x in (0..layer.resolution).step_by(REGION_SIZE as usize) {
                    if app.job.is_cancelled() {
                        return;
                    }
                    push.origin = x | y << 16;

                    // nothing to compare with a single sample
                    if !layer.enabled || half == 0 {
                        dispatch(app, &self.prepare, &mut push, size, COPY, 0);
                        continue;
                    }
                    let push = &mut push;
                    dispatch(app, &self.prepare, push, size, LOAD, BORDER);
                    dispatch(app, &self.prepare, push, size, PATCH, BORDER);
                    dispatch(app, &self.prepare, push, size, DEVIATION, BORDER);
                    dispatch(app, &self.filter, push, size, FIRST, FIRST_BORDER);
                    dispatch(
                        app,
                        &self.prepare,
                        push,
                        size,
                        FIRST_DEVIATION,
                        FIRST_BORDER,
                    );
                    dispatch(app, &self.filter, push, size, SECOND, SECOND_BORDER);
                    dispatch(
                        app,
                        &self.prepare,
                        push,
                        size,
                        SECOND_DEVIATION,
                        SECOND_BORDER,
                    );
                    dispatch(app, &self.smooth, push, size, SMOOTH_WIDE, WIDE_BORDER);
                    dispatch(app, &self.prepare, push, size, FIRST_DEVIATION, WIDE_BORDER);
                    dispatch(app, &self.smooth, push, size, SMOOTH_LAST, 0);
                }
            }
        }
    }
}

fn dispatch(
    app: &Glim,
    shader: &ComputeShader,
    push: &mut PushConstants,
    size: u32,
    pass: u32,
    border: u32,
) {
    push.dispatch = pass | border << 8 | size << 16;

    let vk = &app.vk.device;
    let size = size + border * 2;
    for first_row in (0..size).step_by(DISPATCH_ROWS as usize) {
        push.first_row = first_row;
        let rows = (size - first_row).min(DISPATCH_ROWS);

        let cmd = app.vk.begin_single_use_cmd();
        unsafe {
            vk.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, shader.pipeline);
            vk.cmd_push_constants(
                cmd,
                shader.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(push),
            );
            vk.cmd_dispatch(cmd, size.div_ceil(GROUP_SIZE), rows.div_ceil(GROUP_SIZE), 1);
        }
        app.vk.end_single_use_cmd(cmd);
    }
}
