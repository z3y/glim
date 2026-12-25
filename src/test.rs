#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::BufWriter;
    use std::{f32, panic};

    use image::codecs::openexr::OpenExrEncoder;
    use image::{ExtendedColorType, ImageEncoder};

    use crate::job::*;
    use crate::lights::LightType;
    use crate::pack::UVPacker;
    use crate::scene::*;
    use crate::texture2d::encode_r11g11b10;
    use crate::*;
    use glam::{Vec2, Vec3};

    const TEST_NAME: &str = "raster_test";

    const DIRECT_LIGHT_SAMPLES: u32 = 256 * 4;
    const DIRECT_EMISSION_SAMPLES: u32 = 1024 * 4;
    const INDIRECT_SAMPLES: u32 = 256;
    const LIGHT_PROBE_SAMPLES: u32 = 4096;
    const BOUNCE_COUNT: u32 = 5;

    const DENOISE: bool = false;
    const DILATE: bool = true;
    const FIX_SEAMS: bool = false;

    const LIGHT_TREE: bool = true;
    const HARDWARE_RT: bool = true;

    #[test]
    fn test_preview() {
        let mut config = make_config();
        config.is_preview = true;
        test_render(config);
    }

    #[test]
    fn test_bake() {
        let mut config = make_config();
        config.is_preview = false;
        test_render(config);
    }

    fn make_config() -> GlimConfig {
        let preview_settings = LightmapSettings {
            width: 1024,
            height: 1024,
            denoise: false,
            dilate: false,
            fix_seams: false,
            discard: false,
        };

        let config = GlimConfig {
            coordinate_system: CoordinateSystem::Default,
            is_preview: true,
            vulkan_validation_layers: true,
            seams_debug: false,
            hardware_rt: HARDWARE_RT,
            throttle_preview_ms: 0,
            vulkan_device_index: -1,
            preview_settings,
            camera_position: Vec3::new(0.0, 0.0, 5.0),
            camera_forward: Vec3::NEG_Z,
            probe_samples: LIGHT_PROBE_SAMPLES,
            light_falloff: LightFalloffType::InverseSquare,
            light_tree: LIGHT_TREE,
            direct_light_samples: DIRECT_LIGHT_SAMPLES,
            direct_emission_samples: DIRECT_EMISSION_SAMPLES,
            indirect_samples: INDIRECT_SAMPLES,
            bounce_count: BOUNCE_COUNT,
            lightmap_mode: LightmapMode::DominantDirection,
            mono_sh_decode: MonoShDecode::Linear,
            skybox_intensity: 1.0,
            indirect_intensity: 1.0,
            lightprobe_deringing: 4.0,
            emissive_multiplier: 1.0,
            ao_intensity: 0.0,
            ao_range: 1.0,
            coverage_max_samples: 4,
            coverage_min_threshold: 0.1,
            antialiasing: true,
            leak_detection: true,
        };
        config
    }

    fn test_render(config: GlimConfig) {
        let output_dir = FfiString::new("temp");
        // the preview test opens its own GLFW window, Unity uses the external (readback) host
        let app = app_new_windowed(config, output_dir);
        setup_scene(app);

        let job = app_start(app, false);
        assert_eq!(bake_poll(job).state, JobState::Done);
        println!("Baked Probes:\n {:?}", copy_probes(job));
        bake_free(job);
    }

    fn copy_probes(job: *const BakeJob) -> Vec<SHProbeL2> {
        let count = bake_copy_probes(job, std::ptr::null_mut(), 0);
        let mut probes = vec![SHProbeL2::default(); count as usize];
        assert_eq!(bake_copy_probes(job, probes.as_mut_ptr(), count), count);
        probes
    }

    fn wait_finished(job: *const BakeJob) -> JobState {
        let start = Instant::now();
        loop {
            let state = bake_poll(job).state;
            if state != JobState::Running {
                return state;
            }
            assert!(start.elapsed() < Duration::from_secs(60));
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn make_bake_config() -> GlimConfig {
        let mut config = make_config();
        config.is_preview = false;
        config
    }

    #[test]
    fn test_job() {
        // never started
        app_destroy(app_new(make_bake_config(), FfiString::new("temp")));

        let app = app_new(make_bake_config(), FfiString::new("temp"));
        setup_scene(app);
        let job = app_start(app, true);
        bake_cancel(job);
        assert_eq!(wait_finished(job), JobState::Cancelled);
        bake_free(job);

        // freeing a running job cancels and waits
        let app = app_new(make_bake_config(), FfiString::new("temp"));
        setup_scene(app);
        bake_free(app_start(app, true));

        // panics while adding to the scene and while rendering
        let app = app_new(make_bake_config(), FfiString::new("temp"));
        app_set_skybox(app, [0.0f32; 4].as_ptr(), 4, 8, 8);
        let job = app_start(app, true);
        assert_eq!(wait_finished(job), JobState::Failed);
        bake_free(job);

        let app = app_new(make_bake_config(), FfiString::new("temp"));
        setup_scene(app);
        unsafe { &mut *app }.groups.clear();
        let job = app_start(app, true);
        assert_eq!(wait_finished(job), JobState::Failed);
        bake_free(job);

        // still works after
        let mut config = make_bake_config();
        config.direct_light_samples = 1;
        config.direct_emission_samples = 1;
        config.indirect_samples = 1;
        config.probe_samples = 1;
        let app = app_new(config, FfiString::new("temp"));
        setup_scene(app);
        let job = app_start(app, true);
        assert_eq!(wait_finished(job), JobState::Done);
        assert_eq!(copy_probes(job).len(), 1);
        bake_free(job);
    }

    /// Runs the preview the way Unity does: render thread + polling frames and sending input
    #[test]
    fn test_preview_external() {
        use crate::preview::{PreviewCamera, PreviewStats};
        use crate::preview_external::*;

        let mut config = make_config();
        config.is_preview = true;
        config.vulkan_validation_layers = true;
        config.preview_settings.width = 256;
        config.preview_settings.height = 128;
        config.direct_emission_samples = 64;

        let app = app_new(config, FfiString::new("temp"));
        assert!(!app.is_null());
        setup_scene(app);

        let mut lights = unsafe { &*app }.cpu_lights.clone();
        assert!(!lights.is_empty());

        let job = app_start(app, true);

        let wait_frame = |w: u32, h: u32| -> PreviewFrame {
            let start = Instant::now();
            loop {
                assert!(
                    start.elapsed() < Duration::from_secs(60),
                    "no {w}x{h} frame"
                );
                let mut frame = PreviewFrame {
                    pixels: std::ptr::null(),
                    width: 0,
                    height: 0,
                    id: 0,
                };
                if app_preview_acquire_frame(&mut frame) {
                    assert!(!frame.pixels.is_null());
                    // read the whole buffer like the consumer would
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            frame.pixels,
                            (frame.width * frame.height * 8) as usize,
                        )
                    };
                    let sum: u64 = bytes.iter().map(|&b| b as u64).sum();
                    // RGBA16F, alpha of the first pixel is 1.0
                    let alpha = u16::from_le_bytes([bytes[6], bytes[7]]);
                    assert_eq!(alpha, 0x3C00);
                    app_preview_release_frame();
                    println!(
                        "frame {} {}x{} sum {}",
                        frame.id, frame.width, frame.height, sum
                    );
                    if frame.width == w && frame.height == h {
                        return frame;
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        };

        let first = wait_frame(256, 128);

        // a host camera restarts accumulation and produces new frames
        app_preview_set_camera(PreviewCamera {
            position: Vec3::new(0.5, 0.5, 5.0),
            forward: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            fov: 45.0,
            ortho_size: 0.0,
        });

        app_preview_resize(320, 200);
        let resized = wait_frame(320, 200);
        assert!(resized.id > first.id);

        let mut stats = PreviewStats::default();
        app_preview_get_stats(&mut stats);
        assert_eq!((stats.width, stats.height), (320, 200));

        // there are no new frames once all samples are done, changing a light starts over
        let wait_samples = || {
            let start = Instant::now();
            loop {
                let mut stats = PreviewStats::default();
                app_preview_get_stats(&mut stats);
                if stats.sample_index == stats.sample_count {
                    return;
                }
                assert!(start.elapsed() < Duration::from_secs(60));
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        wait_samples();
        std::thread::sleep(Duration::from_millis(100));
        let mut frame = PreviewFrame {
            pixels: std::ptr::null(),
            width: 0,
            height: 0,
            id: 0,
        };
        if app_preview_acquire_frame(&mut frame) {
            app_preview_release_frame();
        }

        bake_set_lights(job, lights.as_ptr(), 0);
        std::thread::sleep(Duration::from_millis(100));
        assert!(!app_preview_acquire_frame(&mut frame));

        lights[0].color *= 2.0;
        bake_set_lights(job, lights.as_ptr(), lights.len() as u32);
        wait_frame(320, 200);

        bake_cancel(job);
        assert_eq!(wait_finished(job), JobState::Cancelled);
        bake_free(job);
    }

    fn setup_scene(app: *mut Glim) {
        let mesh_path = format!("tests/{}.glb", TEST_NAME);

        let emission_path = format!("tests/{}_emission.tga", TEST_NAME);
        let albedo_path = format!("tests/{}_albedo.tga", TEST_NAME);

        let (_, _, emission_pixels) = load_tga_f32(&emission_path).unwrap();
        let (w, h, albedo_pixels) = load_tga_u8(&albedo_path).unwrap();

        let settings = LightmapSettings {
            width: w,
            height: h,
            denoise: DENOISE,
            dilate: DILATE,
            fix_seams: FIX_SEAMS,
            discard: false,
        };

        let packed_emission_pixels: Vec<u8> = emission_pixels
            .chunks_exact(4)
            .flat_map(|rgba| encode_r11g11b10(rgba[0], rgba[1], rgba[2]))
            .collect();

        drop(emission_pixels);

        app_add_lightmap_group(
            app,
            settings,
            albedo_pixels.as_ptr(),
            albedo_pixels.len() as u32,
            packed_emission_pixels.as_ptr(),
            packed_emission_pixels.len() as u32,
            FfiString::new("0"),
            FfiString::new("1"),
            FfiString::new("2"),
        );

        load_gltf(
            app,
            &mesh_path,
            false,
            false,
            false,
            Vec3::new(0.0, 0.0, 0.0),
            0,
            false,
        )
        .expect("failed to load mesh");

        {
            let app = unsafe { &mut *app };
            app.skybox = Skybox::solid(&app.vk, 8, 8, Vec3::new(0.00, 0.00, 0.00));
        }

        app_add_probe(app, Vec3::new(0.0, 1.0, 0.0), 0.0);
    }

    #[allow(dead_code)]
    pub fn load_tga_f32(path: &str) -> std::io::Result<(u32, u32, Vec<f32>)> {
        let img = image::open(path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?
            .to_rgba8();

        let width = img.width();
        let height = img.height();
        let pixels = img.into_raw().iter().map(|&b| b as f32 / 255.0).collect();

        Ok((width, height, pixels))
    }

    #[allow(dead_code)]
    pub fn save_exr_f32(pixels: &[f32], width: u32, height: u32, stride: u32, path: &str) {
        let color_type = match stride {
            3 => ExtendedColorType::Rgb32F,
            4 => ExtendedColorType::Rgba32F,
            _ => panic!("Unsupported stride: {}. Must be 1, 2, 3, or 4.", stride),
        };

        let file = File::create(path).expect("Failed to create EXR output file");
        let writer = BufWriter::new(file);

        let byte_buffer: &[u8] = unsafe {
            std::slice::from_raw_parts(
                pixels.as_ptr() as *const u8,
                pixels.len() * std::mem::size_of::<f32>(),
            )
        };

        let encoder = OpenExrEncoder::new(writer);
        encoder
            .write_image(byte_buffer, width, height, color_type)
            .expect("Failed to encode and save OpenEXR image data");
    }

    #[allow(dead_code)]
    pub fn load_tga_u8(path: &str) -> std::io::Result<(u32, u32, Vec<u8>)> {
        let img = image::open(path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?
            .to_rgba8();

        let width = img.width();
        let height = img.height();
        let pixels = img.into_raw();

        Ok((width, height, pixels))
    }

    fn quaternion_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
        let qv = [q[0], q[1], q[2]];
        let w = q[3];

        let t = [
            2.0 * (qv[1] * v[2] - qv[2] * v[1]),
            2.0 * (qv[2] * v[0] - qv[0] * v[2]),
            2.0 * (qv[0] * v[1] - qv[1] * v[0]),
        ];

        [
            v[0] + w * t[0] + (qv[1] * t[2] - qv[2] * t[1]),
            v[1] + w * t[1] + (qv[2] * t[0] - qv[0] * t[2]),
            v[2] + w * t[2] + (qv[0] * t[1] - qv[1] * t[0]),
        ]
    }

    pub fn load_gltf(
        app: *mut Glim,
        path: &str,
        flip_uv: bool,
        transparent: bool,
        no_shadows: bool,
        position_offset: Vec3,
        group: u32,
        backface_gi: bool,
    ) -> std::io::Result<()> {
        let (document, buffers, _) =
            gltf::import(path).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

        for node in document.nodes() {
            let (t, r, _s) = node.transform().decomposed();

            let position = Vec3::new(t[0], t[1], t[2]);
            let fwd = quaternion_rotate(r, [0.0, 0.0, -1.0]);
            let up = quaternion_rotate(r, [0.0, 1.0, 0.0]);

            if let Some(gltf_light) = node.light() {
                let c = gltf_light.color();
                let intensity = gltf_light.intensity() / 1000.0; // todo

                // intensity *= 1.0 / f32::consts::PI;

                let mut light = Light {
                    position: position,
                    direction: Vec3::new(-fwd[0], -fwd[1], -fwd[2]),
                    up: Vec3::new(up[0], up[1], up[2]),
                    range: gltf_light.range().unwrap_or(25.0),
                    color: Vec3::new(c[0] * intensity, c[1] * intensity, c[2] * intensity),
                    shadow_radius_or_angle: 0.0,
                    ..Default::default()
                };

                match gltf_light.kind() {
                    gltf::khr_lights_punctual::Kind::Directional => {
                        light.ty = LightType::Directional;
                    }
                    gltf::khr_lights_punctual::Kind::Point => {
                        light.ty = LightType::Point;
                    }
                    gltf::khr_lights_punctual::Kind::Spot {
                        inner_cone_angle,
                        outer_cone_angle,
                    } => {
                        let inner_percent = if outer_cone_angle > 0.0 {
                            inner_cone_angle / outer_cone_angle
                        } else {
                            100.0
                        };
                        light.ty = LightType::Spot;
                        light.spot_inner_percent = inner_percent * 100.0;
                        light.spot_outer = outer_cone_angle.to_degrees() * 2.0;
                    }
                };

                // println!("Creating Light:\n{:#?}", light);
                app_add_light(app, light);
            }

            if let Some(_camera) = node.camera() {
                {
                    let app = unsafe { &mut *app };
                    app.camera.set_forward(Vec3::new(fwd[0], fwd[1], fwd[2]));
                    app.camera.position = position;
                }
            }
        }

        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let mut vertices = Vec::<Vec3>::new();
                let mut normals = Vec::<Vec3>::new();
                let mut tangents = Vec::<[f32; 4]>::new();
                let mut uvs = Vec::<Vec2>::new();
                let mut indices = Vec::<u32>::new();

                let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()].0));

                if let Some(iter) = reader.read_positions() {
                    for p in iter {
                        let v = Vec3::new(p[0], p[1], p[2]) + position_offset;
                        vertices.push(v);
                    }
                }

                if let Some(iter) = reader.read_normals() {
                    for n in iter {
                        let v = Vec3::new(n[0], n[1], n[2]);
                        normals.push(v);
                    }
                }

                if let Some(iter) = reader.read_tangents() {
                    for t in iter {
                        tangents.push(t);
                    }
                }

                if let Some(iter) = reader.read_tex_coords(1) {
                    for uv in iter.into_f32() {
                        if flip_uv {
                            uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
                        } else {
                            uvs.push(Vec2::new(uv[0], uv[1]));
                        }
                    }
                } else {
                    if let Some(iter) = reader.read_tex_coords(0) {
                        for uv in iter.into_f32() {
                            if flip_uv {
                                uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
                            } else {
                                uvs.push(Vec2::new(uv[0], uv[1]));
                            }
                        }
                    }
                }

                if let Some(iter) = reader.read_indices() {
                    indices.extend(iter.into_u32());
                }

                if tangents.is_empty() && !uvs.is_empty() && !normals.is_empty() {
                    tangents = generate_tangents(&vertices, &normals, &uvs, &indices);
                }

                assert!(tangents.len() == vertices.len());
                assert!(uvs.len() == vertices.len());
                assert!(normals.len() == vertices.len());

                let mesh = FfiMesh {
                    positions: vertices.as_ptr(),
                    normals: normals.as_ptr(),
                    tangents: tangents.as_ptr(),
                    uv0: uvs.as_ptr(),
                    uv1: std::ptr::null(),
                    indices: indices.as_ptr(),
                    vertex_count: vertices.len() as u32,
                    index_count: indices.len() as u32,
                };
                let mesh = app_add_mesh(app, mesh);
                assert_ne!(mesh, INVALID_MESH);

                let (instance, mut material) = make_instance(mesh, indices.len() as u32);
                let instance = FfiInstance {
                    lightmap_group: group,
                    no_shadows,
                    ..instance
                };
                material.backface_gi = backface_gi;
                material.transparent = transparent;
                material.alpha_blend = transparent;
                app_add_instance(app, instance, &material, 1);
            }
        }

        Ok(())
    }

    fn make_instance(mesh: u32, index_count: u32) -> (FfiInstance, InstanceMaterial) {
        let identity = [Vec3::X, Vec3::Y, Vec3::Z];
        let instance = FfiInstance {
            mesh,
            lightmap_group: 0,
            position_matrix: [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ZERO],
            normal_matrix: identity,
            tangent_matrix: identity,
            lightmap_uvs: std::ptr::null(),
            lightmap_scale: Vec2::ONE,
            lightmap_offset: Vec2::ZERO,
            emission_multiplier: 0.0,
            fix_seams: true,
            no_shadows: false,
            shadow_terminator: true,
        };
        let material = InstanceMaterial {
            index_start: 0,
            index_count,
            main_uv_scale: Vec2::ONE,
            main_uv_offset: Vec2::ZERO,
            alpha_index: -1,
            cutoff: 0.5,
            alpha_intensity: 1.0,
            transmission: 0.0,
            backface_gi: false,
            emissive: true,
            transparent: false,
            alpha_wrap: true,
            alpha_blend: false,
        };
        (instance, material)
    }

    #[test]
    fn test_instances() {
        let mut config = make_bake_config();
        config.coordinate_system = CoordinateSystem::Unity;
        let app = app_new(config, FfiString::new("temp"));

        let pixels = [0u8; 16 * 16 * 4];
        app_add_lightmap_group(
            app,
            LightmapSettings {
                width: 16,
                height: 16,
                denoise: false,
                dilate: false,
                fix_seams: false,
                discard: false,
            },
            pixels.as_ptr(),
            pixels.len() as u32,
            pixels.as_ptr(),
            pixels.len() as u32,
            FfiString::new("0"),
            FfiString::new("1"),
            FfiString::new("2"),
        );

        // quad with a submesh for each triangle and no tangents
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)];
        let normals = [Vec3::Z; 4];
        let uvs = [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE];
        let mut indices = [0, 1, 2, 1, 3, 2];
        let mut mesh = || FfiMesh {
            positions: positions.as_ptr(),
            normals: normals.as_ptr(),
            tangents: std::ptr::null(),
            uv0: uvs.as_ptr(),
            uv1: std::ptr::null(),
            indices: indices.as_mut_ptr(),
            vertex_count: 4,
            index_count: 6,
        };
        let id = app_add_mesh(app, mesh());
        assert_eq!(id, 0);

        let (mut instance, material) = make_instance(id, 3);
        let mut materials = [material, material];
        materials[1].index_start = 3;
        materials[1].main_uv_scale = Vec2::splat(2.0);
        app_add_instance(app, instance, materials.as_ptr(), 2);

        // mirrored, with its own lightmap uvs
        let lightmap_uvs = [Vec2::splat(0.5); 4];
        instance.position_matrix[0] = Vec3::NEG_X;
        instance.position_matrix[3] = Vec3::new(5.0, 0.0, 2.0);
        instance.lightmap_uvs = lightmap_uvs.as_ptr();
        instance.lightmap_offset = Vec2::new(0.25, 0.25);
        instance.no_shadows = true;
        app_add_instance(app, instance, materials.as_ptr(), 1);

        // out of range index
        let mut invalid = mesh();
        let invalid_indices = [0, 1, 4];
        invalid.indices = invalid_indices.as_ptr();
        invalid.index_count = 3;
        assert_eq!(app_add_mesh(app, invalid), INVALID_MESH);

        build_meshes(unsafe { &mut *app });
        {
            let app = unsafe { &*app };

            let mesh = &app.meshes[0];
            assert_eq!(mesh.vertices.len(), 6);
            // z is negated, so the winding is flipped
            assert_eq!(mesh.indices, [0, 2, 1, 3, 5, 4]);
            assert_eq!(mesh.vertices[4].position, Vec3::new(1.0, 1.0, 0.0));
            assert_eq!(mesh.vertices[0].uv, Vec2::new(0.0, 1.0));
            assert_eq!(mesh.vertices[0].decode_normal(), Vec3::NEG_Z);
            assert_eq!(mesh.main_uvs[2][..2], [1.0, 0.0]);
            assert_eq!(mesh.main_uvs[3][..2], [2.0, 0.0]);
            assert_eq!(mesh.tangents[0], [0.0; 4]);

            let mesh = &app.meshes[2];
            assert_eq!(mesh.vertices.len(), 3);
            // the first two vertices are swapped
            assert_eq!(mesh.vertices[0].position, Vec3::new(4.0, 0.0, -2.0));
            assert_eq!(mesh.vertices[1].position, Vec3::new(5.0, 0.0, -2.0));
            assert_eq!(mesh.vertices[0].uv, Vec2::new(0.75, 0.25));
        }
        app_destroy(app);
    }

    fn generate_tangents(
        positions: &[Vec3],
        normals: &[Vec3],
        uvs: &[Vec2],
        indices: &[u32],
    ) -> Vec<[f32; 4]> {
        let n = positions.len();
        let mut tan = vec![[0.0f32; 3]; n];
        let mut bitan = vec![[0.0f32; 3]; n];

        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);

            let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
            let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);

            let e1 = [p1.x - p0.x, p1.y - p0.y, p1.z - p0.z];
            let e2 = [p2.x - p0.x, p2.y - p0.y, p2.z - p0.z];

            let du1 = uv1.x - uv0.x;
            let dv1 = uv1.y - uv0.y;
            let du2 = uv2.x - uv0.x;
            let dv2 = uv2.y - uv0.y;

            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-12 {
                continue; // degenerate UVs, skip this triangle
            }
            let r = 1.0 / det;

            let t = [
                (e1[0] * dv2 - e2[0] * dv1) * r,
                (e1[1] * dv2 - e2[1] * dv1) * r,
                (e1[2] * dv2 - e2[2] * dv1) * r,
            ];
            let b = [
                (e2[0] * du1 - e1[0] * du2) * r,
                (e2[1] * du1 - e1[1] * du2) * r,
                (e2[2] * du1 - e1[2] * du2) * r,
            ];

            for &i in &[i0, i1, i2] {
                for k in 0..3 {
                    tan[i][k] += t[k];
                    bitan[i][k] += b[k];
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let nrm = [normals[i].x, normals[i].y, normals[i].z];
            let t = tan[i];

            // Gram-Schmidt: t' = normalize(t - n * dot(n, t))
            let d = nrm[0] * t[0] + nrm[1] * t[1] + nrm[2] * t[2];
            let mut o = [t[0] - nrm[0] * d, t[1] - nrm[1] * d, t[2] - nrm[2] * d];
            let len = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();

            if len > 1e-8 {
                o = [o[0] / len, o[1] / len, o[2] / len];
            } else {
                // fallback: any vector perpendicular to the normal
                let axis = if nrm[0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let d = nrm[0] * axis[0] + nrm[1] * axis[1] + nrm[2] * axis[2];
                o = [
                    axis[0] - nrm[0] * d,
                    axis[1] - nrm[1] * d,
                    axis[2] - nrm[2] * d,
                ];
                let l = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
                o = [o[0] / l, o[1] / l, o[2] / l];
            }

            // handedness: sign of dot(cross(n, t), bitangent)
            let c = [
                nrm[1] * o[2] - nrm[2] * o[1],
                nrm[2] * o[0] - nrm[0] * o[2],
                nrm[0] * o[1] - nrm[1] * o[0],
            ];
            let b = bitan[i];
            let w = if c[0] * b[0] + c[1] * b[1] + c[2] * b[2] < 0.0 {
                -1.0
            } else {
                1.0
            };

            out.push([o[0], o[1], o[2], w]);
        }
        out
    }

    #[test]
    fn test_uv_packer() -> std::io::Result<()> {
        let path = "tests/packuv_split.glb";

        let mut packer = UVPacker::new(1024, 1024, 25, true, true, false, 1.0);

        let (document, buffers, _) =
            gltf::import(path).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

        let flip_uv = false;
        let scale_multiplier = 1.0;

        let mut mesh_id = 0;
        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let mut positions = Vec::<Vec3>::new();
                let mut uvs = Vec::<Vec2>::new();
                let mut indices = Vec::<u32>::new();

                let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()].0));

                if let Some(iter) = reader.read_positions() {
                    for p in iter {
                        let v = Vec3::new(p[0], p[1], p[2]);
                        positions.push(v);
                    }
                }

                if let Some(iter) = reader.read_tex_coords(1) {
                    for uv in iter.into_f32() {
                        if flip_uv {
                            uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
                        } else {
                            uvs.push(Vec2::new(uv[0], uv[1]));
                        }
                    }
                } else {
                    if let Some(iter) = reader.read_tex_coords(0) {
                        for uv in iter.into_f32() {
                            if flip_uv {
                                uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
                            } else {
                                uvs.push(Vec2::new(uv[0], uv[1]));
                            }
                        }
                    }
                }

                if let Some(iter) = reader.read_indices() {
                    indices.extend(iter.into_u32());
                }

                packer.add_mesh(&positions, &uvs, &indices, scale_multiplier, mesh_id, None);

                mesh_id += 1;
            }
        }

        packer.pack();

        for (i, chart) in packer.charts().iter().enumerate() {
            let file_name = format!("temp/char{}.bmp", i);
            println!("scale_offset {:#?}", packer.get_scale_offset(i));
            chart.bitmap().save_bmp(&file_name);
        }

        match packer.target {
            Some(bm) => {
                let file_name = "temp/atlas.bmp";
                bm.save_bmp(&file_name);
            }
            None => {
                panic!("Packing Failed");
            }
        }

        Ok(())
    }
}
