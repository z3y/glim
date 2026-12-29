use glam::Vec3;
use std::{
    any::Any,
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    ptr::null_mut,
    slice,
    sync::{
        Mutex,
        atomic::{AtomicU32, Ordering},
    },
};

use crate::{
    Glim, LightmapGroup, PreviewBackend,
    job::panic_message,
    lights::Light,
    sh::SHProbeL2,
    skybox::Skybox,
};

#[repr(C)]
#[derive(Clone)]
pub struct GlimConfig {
    pub coordinate_system: CoordinateSystem,

    pub is_preview: bool,
    pub vulkan_validation_layers: bool,
    pub seams_debug: bool,
    pub hardware_rt: bool,
    pub throttle_preview_ms: u32,
    /// index from `app_list_vulkan_devices`, negative picks the best device automatically
    pub vulkan_device_index: i32,
    pub preview_settings: LightmapSettings,

    pub camera_position: Vec3,
    pub camera_forward: Vec3,

    pub probe_samples: u32,
    pub light_falloff: LightFalloffType,

    pub light_tree: bool,

    pub direct_light_samples: u32,
    pub direct_emission_samples: u32,
    pub indirect_samples: u32,
    pub bounce_count: u32,
    pub lightmap_mode: LightmapMode,
    pub mono_sh_decode: MonoShDecode,
    pub skybox_intensity: f32,
    pub indirect_intensity: f32,
    pub lightprobe_deringing: f32,
    pub emissive_multiplier: f32,

    pub ao_intensity: f32,
    pub ao_range: f32,

    pub coverage_max_samples: u32,
    pub coverage_min_threshold: f32,
    pub antialiasing: bool,
    pub leak_detection: LeakDetection,
    /// The lightmaps are sampled with bicubic instead of bilinear filtering
    pub bicubic: bool,
    /// Texels trace rays with a similar direction at the same time, see `BounceSample` in sobol_burley.slang
    pub coherent_rays: bool,
}

/// How far a texel inside geometry can move to the closest visible surface
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LeakDetection {
    Off = 0,
    /// 4 texels in every direction, enough for the 4x4 blocks of BC6H and BC7 after filtering. One more with bicubic.
    BlockCompression = 1,
    /// only what is visible in the texel itself after filtering, for uncompressed formats
    Bilinear = 2,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LightmapMode {
    NonDirectional = 0,
    DominantDirection = 1,
    CombinedSH = 3,
}

impl LightmapMode {
    /// Vectors that are stored for each texel in addition to the diffuse light
    pub fn directional_count(self) -> usize {
        match self {
            LightmapMode::NonDirectional => 0,
            LightmapMode::DominantDirection => 1,
            LightmapMode::CombinedSH => 2,
        }
    }
}

/// The formula shaders use to get the diffuse light from Mono SH, only used with LightmapMode::CombinedSH
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MonoShDecode {
    /// L0 + dot(L1, normal)
    Linear = 0,
    /// Geomerics / Hazel 2017
    Nonlinear = 1,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogType {
    Info = 0,
    Error = 1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiString {
    pub raw: *const u8,
    pub length: u32,
}

impl FfiString {
    #[cfg(test)]
    pub fn new(value: &str) -> Self {
        Self {
            raw: value.as_ptr(),
            length: value.len() as u32,
        }
    }

    pub fn to_string(self) -> String {
        if self.raw.is_null() {
            return String::new();
        }

        unsafe {
            let slice = std::slice::from_raw_parts(self.raw, self.length as usize);
            String::from_utf8_lossy(slice).into_owned()
        }
    }
}

static LOG_MESSAGES: Mutex<VecDeque<(LogType, String)>> = Mutex::new(VecDeque::new());
static LOG_PROGRESS: AtomicU32 = AtomicU32::new(0);

/// Messages are queued until the embedding application reads them with `app_next_log`
pub struct Log;

impl Log {
    fn push(ty: LogType, message: &str) {
        if cfg!(test) {
            println!("{ty:?}: {message}");
        }

        LOG_MESSAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((ty, message.to_owned()));
    }

    pub fn msg(message: &str) {
        Self::push(LogType::Info, message);
    }

    pub fn error(message: &str) {
        Self::push(LogType::Error, message);
    }

    pub fn progress(progress: f32) {
        LOG_PROGRESS.store(progress.to_bits(), Ordering::Relaxed);
    }

    pub fn current_progress() -> f32 {
        f32::from_bits(LOG_PROGRESS.load(Ordering::Relaxed))
    }
}

/// Removes the oldest log message and writes it into `buffer` as UTF-8, cut off if it doesn't fit.
/// Returns the length in bytes or -1 if there are no messages.
#[unsafe(no_mangle)]
pub extern "C" fn app_next_log(ty: *mut LogType, buffer: *mut u8, capacity: u32) -> i32 {
    if ty.is_null() || buffer.is_null() {
        return -1;
    }

    let next = LOG_MESSAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop_front();
    let Some((message_ty, message)) = next else {
        return -1;
    };

    let mut length = message.len().min(capacity as usize);
    while !message.is_char_boundary(length) {
        length -= 1;
    }

    unsafe {
        *ty = message_ty;
        std::ptr::copy_nonoverlapping(message.as_ptr(), buffer, length);
    }
    length as i32
}

#[repr(C)]
#[derive(Clone, Debug)]
pub struct LightmapSettings {
    pub width: u32,
    pub height: u32,

    pub dilate: bool,
    pub denoise: bool,
    pub fix_seams: bool,

    pub discard: bool,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq)]
pub enum CoordinateSystem {
    Default = 0,
    Unity = 1,
}

impl CoordinateSystem {
    #[inline]
    pub fn transform(self, v: &mut Vec3) {
        match self {
            CoordinateSystem::Default => {}
            CoordinateSystem::Unity => v.z = -v.z,
        }
    }

    /// Row of the lightmap buffer for a row of the image file. Buffers start at v = 0, image files
    /// at the top, which is v = 1 in Unity.
    #[inline]
    pub fn file_row(self, y: usize, height: usize) -> usize {
        match self {
            CoordinateSystem::Default => y,
            CoordinateSystem::Unity => height - 1 - y,
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq)]
pub enum LightFalloffType {
    InverseSquare = 0,
    UnityBuiltIn = 1,
}

pub fn setup_failed(app: &mut Glim, err: Box<dyn Any + Send>) {
    Log::error(&panic_message(err));
    app.setup_failed = true;
}

/// Writes the names of all Vulkan devices into `buffer`, separated by '\n', in the order used by
/// `GlimConfig::vulkan_device_index`. Returns the size in bytes needed for all names,
/// nothing is written if `buffer_length` is smaller than that.
#[unsafe(no_mangle)]
pub extern "C" fn app_list_vulkan_devices(buffer: *mut u8, buffer_length: u32) -> u32 {
    let result = catch_unwind(|| crate::vulkan_context::enumerate_device_names().join("\n"));

    let Ok(names) = result else {
        return 0;
    };

    let bytes = names.as_bytes();
    if !buffer.is_null() && bytes.len() <= buffer_length as usize {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
    }

    bytes.len() as u32
}

/// Creates the Vulkan device, the scene is added after with the `app_add_` functions.
/// Returns null on failure, the reason is logged.
#[unsafe(no_mangle)]
pub extern "C" fn app_new(config: GlimConfig, output_dir: FfiString) -> *mut Glim {
    app_new_with_backend(config, output_dir, PreviewBackend::External)
}

/// Same as `app_new` but the preview opens in its own GLFW window
#[cfg(any(test, feature = "glfw"))]
#[unsafe(no_mangle)]
pub extern "C" fn app_new_windowed(config: GlimConfig, output_dir: FfiString) -> *mut Glim {
    app_new_with_backend(config, output_dir, PreviewBackend::Window)
}

fn app_new_with_backend(
    config: GlimConfig,
    output_dir: FfiString,
    backend: PreviewBackend,
) -> *mut Glim {
    Log::progress(0.0);

    let result = catch_unwind(AssertUnwindSafe(|| {
        let output_dir = PathBuf::from(output_dir.to_string());
        let app = Glim::new(config, output_dir, backend);
        Box::into_raw(Box::new(app))
    }));

    match result {
        Ok(val) => val,
        Err(err) => {
            Log::error(&panic_message(err));
            null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_light(app: *mut Glim, mut light: Light) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        light.transform(app.config.coordinate_system);
        app.cpu_lights.push(light);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_lightmap_group(
    app: *mut Glim,
    settings: LightmapSettings,
    albedo_pixels: *const u8,
    albedo_pixels_length: u32,
    emission_pixels: *const u8,
    emission_pixels_length: u32,
    diffuse_guid: FfiString,
    directional_guid: FfiString,
    shadowmask_guid: FfiString,
) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let emission_pixels =
            unsafe { slice::from_raw_parts(emission_pixels, emission_pixels_length as usize) };

        let albedo_pixels =
            unsafe { slice::from_raw_parts(albedo_pixels, albedo_pixels_length as usize) };

        let diffuse_guid = diffuse_guid.to_string();
        let directional_guid = directional_guid.to_string();
        let shadowmask_guid = shadowmask_guid.to_string();

        let mut group = LightmapGroup::new(
            settings,
            albedo_pixels,
            emission_pixels,
            diffuse_guid,
            directional_guid,
            shadowmask_guid,
        );
        group.id = app.groups.len() as u32;
        app.groups.push(group);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_light_cookie(
    app: *mut Glim,
    pixels: *const u8,
    pixels_length: u32,
    width: u32,
    height: u32,
) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let pixels = unsafe { slice::from_raw_parts(pixels, pixels_length as usize) };
        app.add_light_cookie(pixels, width, height);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_alpha_texture(
    app: *mut Glim,
    pixels: *const u8,
    pixels_length: u32,
    width: u32,
    height: u32,
) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let pixels = unsafe { slice::from_raw_parts(pixels, pixels_length as usize) };
        app.add_alpha_texture(pixels, width, height);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_probe(app: *mut Glim, mut position: Vec3, radius: f32) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let system = app.config.coordinate_system;
        system.transform(&mut position);

        let probe = SHProbeL2 {
            position,
            radius,
            ..Default::default()
        };

        app.probes.push(probe);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_set_skybox(
    app: *mut Glim,
    pixels: *const f32,
    pixels_length: u32,
    width: u32,
    height: u32,
) {
    if app.is_null() {
        return;
    }

    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let pixels = unsafe { slice::from_raw_parts(pixels, pixels_length as usize) };
        app.skybox = Skybox::new(&app.vk, width, height, pixels);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}

/// Only for an app that wasn't started, `app_start` takes ownership of it
#[unsafe(no_mangle)]
pub extern "C" fn app_destroy(app: *mut Glim) {
    if app.is_null() {
        return;
    }

    let app = unsafe { Box::from_raw(app) };
    if let Err(err) = catch_unwind(AssertUnwindSafe(move || drop(app))) {
        Log::error(&panic_message(err));
    }
}
