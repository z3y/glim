//! Bakes small scenes with a known result and compares the lightmap and the probes against it, on
//! hardware ray tracing and on the software BVH. Nothing is loaded from disk, the scenes are built in
//! code so the expected values can be calculated next to them.
//!
//! cargo test --release lighting                                   # correctness
//! cargo test --release bench_bake -- --ignored --nocapture        # timings of a larger scene
//! cargo test --release bench_reference -- --ignored --nocapture   # reference for the bench_bake error

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use glam::{Vec2, Vec3, vec2, vec3};

    use crate::job::*;
    use crate::lights::LightType;
    use crate::pack::UVPacker;
    use crate::scene::*;
    use crate::texture2d::encode_r11g11b10;
    use crate::*;

    /// Square of texels in the lightmap that belongs to one quad or sphere
    #[derive(Clone, Copy)]
    struct Cell {
        x: usize,
        y: usize,
        size: usize,
    }

    #[derive(Clone, Copy)]
    struct Quad {
        origin: Vec3,
        u: Vec3,
        v: Vec3,
        cell: Cell,
    }

    impl Quad {
        fn point(&self, uv: Vec2) -> Vec3 {
            self.origin + self.u * uv.x + self.v * uv.y
        }

        fn normal(&self) -> Vec3 {
            self.u.cross(self.v).normalize()
        }

        fn area(&self) -> f32 {
            self.u.cross(self.v).length()
        }
    }

    #[derive(Clone, Copy)]
    struct Material {
        albedo: f32,
        emission: Vec3,
        alpha: f32,
        alpha_index: i32,
        /// alpha blended with `alpha`, or cutout if there is an alpha texture
        transparent: bool,
        backface_gi: bool,
    }

    const DIFFUSE: Material = Material {
        albedo: 0.0,
        emission: Vec3::ZERO,
        alpha: 1.0,
        alpha_index: -1,
        transparent: false,
        backface_gi: false,
    };

    struct TestScene {
        config: GlimConfig,
        resolution: usize,
        albedo: Vec<u8>,
        emission: Vec<u8>,
        positions: Vec<Vec3>,
        normals: Vec<Vec3>,
        uvs: Vec<Vec2>,
        // only different from `uvs` with collapsed charts
        output_uvs: Vec<Vec2>,
        indices: Vec<u32>,
        materials: Vec<InstanceMaterial>,
        lights: Vec<Light>,
        probes: Vec<Vec3>,
        /// size, pixels
        alpha_textures: Vec<(u32, Vec<u8>)>,
        sky: Vec3,
        // shelf packing, add large cells first
        shelf: Cell,
    }

    struct Baked {
        resolution: usize,
        diffuse: Vec<[f32; 3]>,
        probes: Vec<SHProbeL2>,
    }

    impl Baked {
        fn texel(&self, cell: Cell, x: usize, y: usize) -> f32 {
            self.diffuse[(cell.y + y) * self.resolution + cell.x + x][1]
        }

        fn average(&self, cell: Cell) -> f32 {
            let mut sum = 0.0;
            for y in 0..cell.size {
                for x in 0..cell.size {
                    sum += self.texel(cell, x, y);
                }
            }
            sum / (cell.size * cell.size) as f32
        }
    }

    impl TestScene {
        fn new(resolution: usize, hardware_rt: bool) -> TestScene {
            let settings = LightmapSettings {
                width: resolution as u32,
                height: resolution as u32,
                denoise: false,
                dilate: false,
                fix_seams: false,
                discard: false,
            };
            let config = GlimConfig {
                coordinate_system: CoordinateSystem::Default,
                is_preview: false,
                vulkan_validation_layers: true,
                seams_debug: false,
                hardware_rt,
                throttle_preview_ms: 0,
                vulkan_device_index: -1,
                preview_settings: settings,
                camera_position: Vec3::ZERO,
                camera_forward: Vec3::NEG_Z,
                probe_samples: 512,
                light_falloff: LightFalloffType::InverseSquare,
                light_tree: true,
                direct_light_samples: 128,
                direct_emission_samples: 256,
                indirect_samples: 128,
                bounce_count: 0,
                lightmap_mode: LightmapMode::DominantDirection,
                mono_sh_decode: MonoShDecode::Linear,
                skybox_intensity: 1.0,
                indirect_intensity: 1.0,
                lightprobe_deringing: 0.0,
                emissive_multiplier: 1.0,
                ao_intensity: 0.0,
                ao_range: 1.0,
                coverage_max_samples: 4,
                coverage_min_threshold: 0.1,
                antialiasing: true,
                leak_detection: LeakDetection::BlockCompression,
                bicubic: false,
            };

            TestScene {
                config,
                resolution,
                albedo: vec![0; resolution * resolution * 4],
                emission: vec![0; resolution * resolution * 4],
                positions: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                output_uvs: Vec::new(),
                indices: Vec::new(),
                materials: Vec::new(),
                lights: Vec::new(),
                probes: Vec::new(),
                alpha_textures: Vec::new(),
                sky: Vec3::ZERO,
                shelf: Cell {
                    x: 0,
                    y: 0,
                    size: 0,
                },
            }
        }

        fn add_cell(&mut self, size: usize, material: &Material) -> Cell {
            if self.shelf.x + size > self.resolution {
                self.shelf.x = 0;
                self.shelf.y += self.shelf.size;
                self.shelf.size = 0;
            }
            self.shelf.size = self.shelf.size.max(size);
            let cell = Cell {
                x: self.shelf.x,
                y: self.shelf.y,
                size,
            };
            self.shelf.x += size;
            assert!(cell.y + size <= self.resolution, "lightmap is full");

            let albedo = (material.albedo * 255.0).round() as u8;
            let e = material.emission;
            let emission = encode_r11g11b10(e.x, e.y, e.z);
            for y in cell.y..cell.y + size {
                for x in cell.x..cell.x + size {
                    let index = (y * self.resolution + x) * 4;
                    self.albedo[index..index + 4].copy_from_slice(&[albedo, albedo, albedo, 255]);
                    self.emission[index..index + 4].copy_from_slice(&emission);
                }
            }
            cell
        }

        fn lightmap_uv(&self, cell: Cell, uv: Vec2) -> Vec2 {
            (vec2(cell.x as f32, cell.y as f32) + uv * cell.size as f32) / self.resolution as f32
        }

        fn add_material(&mut self, index_start: usize, material: &Material) {
            self.materials.push(InstanceMaterial {
                index_start: index_start as u32,
                index_count: (self.indices.len() - index_start) as u32,
                main_uv_scale: Vec2::ONE,
                main_uv_offset: Vec2::ZERO,
                alpha_index: material.alpha_index,
                cutoff: 0.5,
                alpha_intensity: material.alpha,
                transmission: 0.0,
                backface_gi: material.backface_gi,
                emissive: material.emission != Vec3::ZERO,
                transparent: material.transparent,
                alpha_wrap: false,
                alpha_blend: material.transparent && material.alpha_index < 0,
            });
        }

        /// Faces `u` x `v`
        fn quad(
            &mut self,
            origin: Vec3,
            u: Vec3,
            v: Vec3,
            size: usize,
            material: Material,
        ) -> Quad {
            let cell = self.add_cell(size, &material);
            let quad = Quad { origin, u, v, cell };

            let base = self.positions.len() as u32;
            let start = self.indices.len();
            for uv in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
                self.positions.push(quad.point(uv));
                self.normals.push(quad.normal());
                self.uvs.push(self.lightmap_uv(cell, uv));
            }
            self.indices
                .extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
            self.add_material(start, &material);
            quad
        }

        fn sphere(
            &mut self,
            center: Vec3,
            radius: f32,
            segments: u32,
            size: usize,
            material: Material,
        ) {
            let cell = self.add_cell(size, &material);
            let base = self.positions.len() as u32;
            let start = self.indices.len();
            let columns = segments * 2;

            for y in 0..=segments {
                for x in 0..=columns {
                    let uv = vec2(x as f32 / columns as f32, y as f32 / segments as f32);
                    let (sin_theta, cos_theta) = (uv.y * PI).sin_cos();
                    let (sin_phi, cos_phi) = (uv.x * 2.0 * PI).sin_cos();
                    let normal = vec3(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
                    self.positions.push(center + normal * radius);
                    self.normals.push(normal);
                    self.uvs.push(self.lightmap_uv(cell, uv));
                }
            }
            for y in 0..segments {
                for x in 0..columns {
                    let a = base + y * (columns + 1) + x;
                    let b = a + columns + 1;
                    if y > 0 {
                        self.indices.extend([a, a + 1, b + 1]);
                    }
                    if y + 1 < segments {
                        self.indices.extend([a, b + 1, b]);
                    }
                }
            }
            self.add_material(start, &material);
        }

        /// Axis aligned room, the walls face inside
        fn room(&mut self, min: Vec3, max: Vec3, size: usize, material: Material) -> [Quad; 6] {
            let d = max - min;
            let (x, y, z) = (Vec3::X * d.x, Vec3::Y * d.y, Vec3::Z * d.z);
            [
                self.quad(min, z, x, size, material),
                self.quad(min + y, x, z, size, material),
                self.quad(min, x, y, size, material),
                self.quad(min + z, y, x, size, material),
                self.quad(min, y, z, size, material),
                self.quad(min + x, z, y, size, material),
            ]
        }

        fn output_path(&self, name: &str) -> String {
            let suffix = if self.config.hardware_rt { "hw" } else { "sw" };
            format!("temp/{name}_{suffix}")
        }

        fn bake(self, name: &str) -> Baked {
            let path = self.output_path(name);
            std::fs::create_dir_all(&path).unwrap();
            let settings = self.config.preview_settings.clone();
            let fix_seams = settings.fix_seams;

            let app = app_new(self.config, FfiString::new(&path));
            assert!(!app.is_null());
            app_add_lightmap_group(
                app,
                settings,
                self.albedo.as_ptr(),
                self.albedo.len() as u32,
                self.emission.as_ptr(),
                self.emission.len() as u32,
                FfiString::new("0"),
                FfiString::new("1"),
                FfiString::new("2"),
            );

            let mesh = app_add_mesh(
                app,
                FfiMesh {
                    positions: self.positions.as_ptr(),
                    normals: self.normals.as_ptr(),
                    // used by the alpha textures and the lightmap
                    uv0: self.uvs.as_ptr(),
                    uv1: std::ptr::null(),
                    indices: self.indices.as_ptr(),
                    vertex_count: self.positions.len() as u32,
                    index_count: self.indices.len() as u32,
                },
            );
            assert_ne!(mesh, INVALID_MESH);

            for (size, pixels) in &self.alpha_textures {
                app_add_alpha_texture(app, pixels.as_ptr(), pixels.len() as u32, *size, *size);
            }

            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let instance = FfiInstance {
                mesh,
                lightmap_group: 0,
                position_matrix: [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ZERO],
                normal_matrix: axes,
                lightmap_uvs: std::ptr::null(),
                lightmap_scale: Vec2::ONE,
                lightmap_offset: Vec2::ZERO,
                output_uvs: if self.output_uvs.is_empty() {
                    std::ptr::null()
                } else {
                    self.output_uvs.as_ptr()
                },
                output_scale: Vec2::ONE,
                output_offset: Vec2::ZERO,
                emission_multiplier: 1.0,
                fix_seams,
                no_shadows: false,
                shadow_terminator: true,
            };
            app_add_instance(
                app,
                instance,
                self.materials.as_ptr(),
                self.materials.len() as u32,
            );

            for light in &self.lights {
                app_add_light(app, *light);
            }
            for &probe in &self.probes {
                app_add_probe(app, probe, 0.0);
            }

            const SKY_SIZE: usize = 4;
            let mut sky = Vec::new();
            for _ in 0..SKY_SIZE * SKY_SIZE * 6 {
                sky.extend([self.sky.x, self.sky.y, self.sky.z, 1.0]);
            }
            app_set_skybox(
                app,
                sky.as_ptr(),
                sky.len() as u32,
                SKY_SIZE as u32,
                SKY_SIZE as u32,
            );

            let job = app_start(app, false);
            assert_eq!(bake_poll(job).state, JobState::Done);
            let count = bake_copy_probes(job, std::ptr::null_mut(), 0);
            let mut probes = vec![SHProbeL2::default(); count as usize];
            bake_copy_probes(job, probes.as_mut_ptr(), count);
            bake_free(job);

            Baked {
                resolution: self.resolution,
                diffuse: load_exr(&format!("{path}/Lightmap-0_Diffuse.exr")),
                probes,
            }
        }
    }

    fn load_exr(path: &str) -> Vec<[f32; 3]> {
        let image = image::open(path).unwrap().to_rgb32f();
        image.pixels().map(|pixel| pixel.0).collect()
    }

    fn assert_near(what: &str, value: f32, expected: f32, tolerance: f32) {
        println!("{what}: {value} expected {expected}");
        assert!(
            (value - expected).abs() <= tolerance,
            "{what} is {value} instead of {expected}"
        );
    }

    /// Lightmap value at `p` lit by a one sided quad with a radiance of 1 and nothing in between
    fn quad_light(p: Vec3, normal: Vec3, light: &Quad, inside: impl Fn(Vec2) -> bool) -> f32 {
        const STEPS: usize = 200;
        let mut sum = 0.0;
        for y in 0..STEPS {
            for x in 0..STEPS {
                let uv = (vec2(x as f32, y as f32) + 0.5) / STEPS as f32;
                if !inside(uv) {
                    continue;
                }
                let d = light.point(uv) - p;
                let l = d.normalize();
                let cos = l.dot(normal).max(0.0) * (-l).dot(light.normal()).max(0.0);
                sum += cos / (PI * d.length_squared());
            }
        }
        sum * light.area() / (STEPS * STEPS) as f32
    }

    /// Compares every texel of `receiver` with the exact value in its center
    /// `noise` is the largest error of a single texel, relative to the average
    fn assert_quad(
        what: &str,
        baked: &Baked,
        receiver: &Quad,
        noise: f32,
        expected: impl Fn(Vec3) -> f32,
    ) {
        let size = receiver.cell.size;
        let mut sum = 0.0;
        let mut expected_sum = 0.0;
        let mut max_error: f32 = 0.0;
        for y in 0..size {
            for x in 0..size {
                let uv = (vec2(x as f32, y as f32) + 0.5) / size as f32;
                let value = baked.texel(receiver.cell, x, y);
                let expected = expected(receiver.point(uv));
                sum += value;
                expected_sum += expected;
                max_error = max_error.max((value - expected).abs());
            }
        }
        let average = expected_sum / (size * size) as f32;
        println!("{what}: max texel error {max_error}");
        let value = sum / (size * size) as f32;
        assert_near(what, value, average, average * 0.005);
        assert!(
            max_error <= average * noise,
            "{what}: max texel error {max_error}"
        );
    }

    const FLOOR_NORMAL: Vec3 = Vec3::Y;

    fn floor(scene: &mut TestScene, size: usize) -> Quad {
        scene.quad(
            vec3(-1.0, 0.0, -1.0),
            Vec3::Z * 2.0,
            Vec3::X * 2.0,
            size,
            DIFFUSE,
        )
    }

    /// Facing down, centered above the floor
    fn ceiling_quad(scene: &mut TestScene, height: f32, size: Vec2, material: Material) -> Quad {
        scene.quad(
            vec3(-size.x * 0.5, height, -size.y * 0.5),
            Vec3::X * size.x,
            Vec3::Z * size.y,
            16,
            material,
        )
    }

    /// Every surface of a closed room emits 1 and reflects half of the light, so all of them receive
    /// 1 + albedo + albedo^2 + .. no matter what the room looks like
    fn lighting_furnace(hardware_rt: bool) {
        for light_tree in [false, true] {
            let mut scene = TestScene::new(128, hardware_rt);
            scene.config.light_tree = light_tree;
            scene.config.bounce_count = 3;
            let material = Material {
                albedo: 0.5,
                emission: Vec3::ONE,
                ..DIFFUSE
            };
            let walls = scene.room(vec3(-1.0, 0.0, -2.0), vec3(1.5, 1.0, 2.0), 32, material);
            for i in 0..512 {
                let p = vec3((i % 8) as f32, (i / 8 % 8) as f32, (i / 64) as f32) / 7.0;
                scene
                    .probes
                    .push(vec3(-0.8, 0.2, -1.8) + p * vec3(2.1, 0.6, 3.6));
            }
            let baked = scene.bake(&format!("lighting_furnace_{light_tree}"));

            let albedo = 128.0 / 255.0;
            let lightmap = 1.0 + albedo + albedo * albedo + albedo * albedo * albedo;
            for wall in &walls {
                assert_near("wall", baked.average(wall.cell), lightmap, 0.01);
            }

            let probes = probe_floats(&baked.probes);
            for band in 0..9 {
                let mut sum = 0.0;
                for probe in probes.chunks_exact(27) {
                    sum += probe[band * 3];
                }
                let expected = if band == 0 {
                    1.0 + albedo * lightmap
                } else {
                    0.0
                };
                let what = format!("probe band {band}");
                assert_near(&what, sum / baked.probes.len() as f32, expected, 0.005);
            }
        }
    }

    fn lighting_lights(hardware_rt: bool) {
        let area = vec2(1.0, 0.6);

        // close enough that the size of the area lights matters, and far away
        for height in [0.5, 1.5] {
            let position = Vec3::Y * height;
            for ty in [
                LightType::Directional,
                LightType::Point,
                LightType::Spot,
                LightType::Area,
                LightType::Disc,
            ] {
                let mut scene = TestScene::new(64, hardware_rt);
                scene.config.direct_emission_samples = 1024;
                let receiver = floor(&mut scene, 32);

                // pointing down, only the directional light is added with its forward
                let direction = match ty {
                    LightType::Directional => vec3(0.6, -0.8, 0.0),
                    _ => Vec3::Y,
                };
                scene.lights.push(Light {
                    ty,
                    position,
                    direction,
                    up: Vec3::Z,
                    range: 1000.0,
                    spot_outer: 170.0,
                    spot_inner_percent: 99.0,
                    area_or_cookie_size: match ty {
                        LightType::Disc => Vec2::splat(0.5),
                        _ => area,
                    },
                    ..Default::default()
                });
                let baked = scene.bake(&format!("lighting_{ty:?}_{height}"));

                let rectangle = Quad {
                    origin: vec3(-area.x * 0.5, height, -area.y * 0.5),
                    u: Vec3::X * area.x,
                    v: Vec3::Z * area.y,
                    cell: receiver.cell,
                };
                let square = Quad {
                    origin: vec3(-0.5, height, -0.5),
                    u: Vec3::X,
                    v: Vec3::Z,
                    cell: receiver.cell,
                };
                assert_quad(
                    &format!("{ty:?} {height}"),
                    &baked,
                    &receiver,
                    0.1,
                    |p| match ty {
                        LightType::Directional => 0.8,
                        LightType::Point | LightType::Spot => {
                            let d = position - p;
                            d.normalize().dot(FLOOR_NORMAL) / d.length_squared()
                        }
                        LightType::Area => quad_light(p, FLOOR_NORMAL, &rectangle, |_| true),
                        LightType::Disc => {
                            quad_light(p, FLOOR_NORMAL, &square, |uv| (uv - 0.5).length() <= 0.5)
                        }
                    },
                );
            }
        }
    }

    fn lighting_emission(hardware_rt: bool) {
        for light_tree in [false, true] {
            let mut scene = TestScene::new(64, hardware_rt);
            scene.config.light_tree = light_tree;
            scene.config.direct_emission_samples = 1024;
            let receiver = floor(&mut scene, 32);
            let material = Material {
                emission: Vec3::ONE,
                ..DIFFUSE
            };
            let emitter = ceiling_quad(&mut scene, 0.7, vec2(1.0, 0.6), material);
            let baked = scene.bake(&format!("lighting_emission_{light_tree}"));
            assert_quad("emission", &baked, &receiver, 0.25, |p| {
                quad_light(p, FLOOR_NORMAL, &emitter, |_| true)
            });
        }
    }

    /// With few samples the denoised result still has to be the exact lighting, up to the edges of the receiver and
    /// without anything from the emitter next to it in the lightmap. The largest error of a texel without a denoiser is
    /// several times the tolerance.
    fn lighting_denoiser(hardware_rt: bool) {
        for (name, mode) in [
            ("diffuse", LightmapMode::NonDirectional),
            ("directional", LightmapMode::DominantDirection),
            ("sh", LightmapMode::CombinedSH),
        ] {
            let mut direction = [[0.0f32; 3]; 2];
            let mut average = [0.0; 2];
            let mut roughness = [0.0; 2];
            for (i, denoise) in [false, true].into_iter().enumerate() {
                let mut scene = TestScene::new(128, hardware_rt);
                scene.config.lightmap_mode = mode;
                scene.config.direct_emission_samples = 16;
                scene.config.direct_light_samples = 16;
                scene.config.indirect_samples = 16;
                scene.config.preview_settings.denoise = denoise;
                let receiver = floor(&mut scene, 64);
                let material = Material {
                    emission: Vec3::ONE,
                    ..DIFFUSE
                };
                let emitter = ceiling_quad(&mut scene, 0.7, vec2(1.0, 0.6), material);
                let path = scene.output_path("lighting_denoiser");
                let baked = scene.bake("lighting_denoiser");

                let noise = if denoise { 0.1 } else { 1.0 };
                // the file has L0 instead of the diffuse light for combined SH
                if mode != LightmapMode::CombinedSH {
                    let what = format!("{name} denoise {denoise}");
                    assert_quad(&what, &baked, &receiver, noise, |p| {
                        quad_light(p, FLOOR_NORMAL, &emitter, |_| true)
                    });
                }

                average[i] = baked.average(receiver.cell);
                for y in 0..receiver.cell.size {
                    for x in 1..receiver.cell.size - 1 {
                        let texel = |x| baked.texel(receiver.cell, x, y);
                        roughness[i] += (texel(x - 1) + texel(x + 1) - 2.0 * texel(x)).abs();
                    }
                }

                if mode == LightmapMode::NonDirectional {
                    continue;
                }
                let image = image::open(format!("{path}/Lightmap-0_Directional.tga")).unwrap();
                let texels: Vec<[f32; 3]> = image.to_rgb32f().pixels().map(|p| p.0).collect();
                for texel in &texels {
                    for channel in 0..3 {
                        direction[i][channel] += texel[channel] / texels.len() as f32;
                    }
                }
            }
            assert_near(name, average[1], average[0], average[0] * 0.005);
            println!("{name}: roughness {roughness:?}");
            assert!(roughness[1] < roughness[0] * 0.2);
            // the directional part uses the same weights, on average nothing changes
            for channel in 0..3 {
                let expected = direction[0][channel];
                assert_near(name, direction[1][channel], expected, 0.01);
            }
        }
    }

    /// Smooth normals of flat surfaces can point away from the face, the texels are still on the same surface.
    /// They are filtered in every direction, not only along the one where the normal isn't tilted.
    fn lighting_denoiser_tilted_normals(hardware_rt: bool) {
        for tilt in [vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0)] {
            // second differences along both axes of the lightmap
            let mut roughness = [[0.0f32; 2]; 2];
            for (i, denoise) in [false, true].into_iter().enumerate() {
                let mut scene = TestScene::new(128, hardware_rt);
                scene.config.lightmap_mode = LightmapMode::NonDirectional;
                scene.config.direct_emission_samples = 16;
                scene.config.direct_light_samples = 16;
                scene.config.indirect_samples = 16;
                scene.config.preview_settings.denoise = denoise;
                let receiver = floor(&mut scene, 64);
                for normal in &mut scene.normals {
                    *normal = (*normal + tilt).normalize();
                }
                let material = Material {
                    emission: Vec3::ONE,
                    ..DIFFUSE
                };
                ceiling_quad(&mut scene, 0.7, vec2(1.0, 0.6), material);
                let baked = scene.bake("lighting_denoiser_tilted_normals");

                for y in 1..receiver.cell.size - 1 {
                    for x in 1..receiver.cell.size - 1 {
                        let texel = |x, y| baked.texel(receiver.cell, x, y);
                        let center = 2.0 * texel(x, y);
                        roughness[i][0] += (texel(x - 1, y) + texel(x + 1, y) - center).abs();
                        roughness[i][1] += (texel(x, y - 1) + texel(x, y + 1) - center).abs();
                    }
                }
            }
            println!("tilt {tilt}: roughness {roughness:?}");
            for axis in 0..2 {
                assert!(roughness[1][axis] < roughness[0][axis] * 0.2);
            }
        }
    }

    /// Texels on the edge between two flat shaded faces have the average light of both. They have to stay that way, and
    /// not get filtered with the texels of only one side.
    fn lighting_denoiser_shared_texels(hardware_rt: bool) {
        for angle in [45.0f32, 80.0] {
            let mut results = Vec::new();
            let mut receiver = None;
            for (samples, denoise) in [(4096, false), (32, false), (32, true)] {
                let mut scene = TestScene::new(128, hardware_rt);
                scene.config.lightmap_mode = LightmapMode::NonDirectional;
                scene.config.direct_emission_samples = samples;
                scene.config.direct_light_samples = samples;
                scene.config.indirect_samples = samples;
                scene.config.preview_settings.denoise = denoise;

                const SIZE: usize = 64;
                let cell = scene.add_cell(SIZE, &DIFFUSE);
                // the fold isn't aligned to the texels
                let fold = |v: f32| 0.35 + v * 0.3;
                let start = scene.indices.len();
                for (side, tilt) in [(0, 0.0), (1, angle.to_radians())] {
                    // rotated around the fold
                    let along = vec3(0.3, 0.0, 1.0).normalize();
                    let point = |u: f32, v: f32| {
                        let hinge = vec3(fold(v), 0.0, v);
                        let offset = vec3(u - fold(v), 0.0, 0.0);
                        let rotation = glam::Quat::from_axis_angle(along, -tilt);
                        hinge + rotation * offset
                    };
                    let edge = [fold(0.0), fold(1.0)];
                    let (left, right) = if side == 0 {
                        ([0.0; 2], edge)
                    } else {
                        (edge, [1.0; 2])
                    };
                    let corners = [(left[0], 0.0), (left[1], 1.0), (right[1], 1.0), (right[0], 0.0)];
                    let points = corners.map(|(u, v)| point(u, v));
                    let normal = (points[1] - points[0]).cross(points[2] - points[0]).normalize();
                    let base = scene.positions.len() as u32;
                    for ((u, v), p) in corners.into_iter().zip(points) {
                        scene.positions.push(p);
                        scene.normals.push(normal);
                        scene.uvs.push(scene.lightmap_uv(cell, vec2(u, v)));
                    }
                    scene.indices.extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
                }
                scene.add_material(start, &DIFFUSE);
                let material = Material {
                    emission: Vec3::ONE,
                    ..DIFFUSE
                };
                // facing down
                scene.quad(vec3(-2.0, 1.5, -1.0), Vec3::X * 3.0, Vec3::Z * 3.0, 16, material);
                results.push(scene.bake("lighting_denoiser_shared_texels"));
                receiver = Some((cell, fold));
            }

            let (cell, fold) = receiver.unwrap();
            let mut errors = [0.0f32; 2];
            let mut contrast = 0.0;
            let mut count = 0;
            for y in 0..cell.size {
                let row = |v: usize| (fold(v as f32 / cell.size as f32) * cell.size as f32) as usize;
                let (first, last) = (row(y), row(y + 1));
                let reference = |x| results[0].texel(cell, x, y);
                contrast += (reference(first - 2) - reference(last + 2)).abs();
                for x in first..=last {
                    for i in 0..2 {
                        errors[i] += (results[i + 1].texel(cell, x, y) - reference(x)).powi(2);
                    }
                    count += 1;
                }
            }
            contrast /= cell.size as f32;
            let errors = errors.map(|error| (error / count as f32).sqrt() / contrast);
            println!("{angle} degrees: error on the edge relative to the contrast {errors:?}");
            assert!(errors[1] < 0.075);
        }
    }

    /// A single sample can't be split into halves and is copied, like the texels of groups with the denoiser off
    fn lighting_denoiser_copy(hardware_rt: bool) {
        let mut results = Vec::new();
        for denoise in [false, true] {
            let mut scene = TestScene::new(64, hardware_rt);
            scene.config.direct_emission_samples = 1;
            scene.config.direct_light_samples = 1;
            scene.config.indirect_samples = 1;
            scene.config.bounce_count = 2;
            scene.config.indirect_intensity = 1.5;
            scene.config.preview_settings.denoise = denoise;
            floor(&mut scene, 32);
            let material = Material {
                emission: Vec3::ONE,
                ..DIFFUSE
            };
            ceiling_quad(&mut scene, 0.7, vec2(1.0, 0.6), material);
            results.push(scene.bake("lighting_denoiser_copy").diffuse);
        }
        for (off, glim) in results[0].iter().zip(&results[1]) {
            assert!((off[1] - glim[1]).abs() <= off[1] * 0.002, "{off:?} {glim:?}");
        }
    }

    /// The light tree and rays that hit the surface have to agree on how much a transparent surface emits
    fn lighting_transparent_emission(hardware_rt: bool) {
        for light_tree in [false, true] {
            let mut scene = TestScene::new(64, hardware_rt);
            scene.config.light_tree = light_tree;
            // noisy without the light tree
            scene.config.direct_emission_samples = 4096;
            let receiver = floor(&mut scene, 32);
            let material = Material {
                emission: Vec3::ONE,
                transparent: true,
                alpha: 0.25,
                ..DIFFUSE
            };
            let emitter = ceiling_quad(&mut scene, 0.7, vec2(1.0, 0.6), material);
            let baked = scene.bake(&format!("lighting_transparent_emission_{light_tree}"));
            assert_quad("transparent emission", &baked, &receiver, 1.2, |p| {
                quad_light(p, FLOOR_NORMAL, &emitter, |_| true) * 0.25
            });
        }
    }

    /// Dim lights must not shine through walls
    fn lighting_blocked_dim_emission(hardware_rt: bool) {
        let mut scene = TestScene::new(64, hardware_rt);
        let receiver = floor(&mut scene, 16);
        ceiling_quad(&mut scene, 0.5, vec2(20.0, 20.0), DIFFUSE);
        let material = Material {
            emission: Vec3::splat(0.002),
            ..DIFFUSE
        };
        ceiling_quad(&mut scene, 1.0, vec2(1.0, 1.0), material);
        scene.probes.push(vec3(0.0, 0.25, 0.0));
        let baked = scene.bake("lighting_blocked_dim_emission");
        assert_near("blocked", baked.average(receiver.cell), 0.0, 0.0);
        assert_near("blocked probe", baked.probes[0].l0.y, 0.0, 0.0);
    }

    /// Two layers that let through 40% and 50%
    fn lighting_transmittance(hardware_rt: bool) {
        let mut scene = TestScene::new(64, hardware_rt);
        let receiver = floor(&mut scene, 16);
        for (height, alpha) in [(0.5, 0.6), (0.6, 0.5)] {
            let material = Material {
                transparent: true,
                alpha,
                backface_gi: true,
                ..DIFFUSE
            };
            ceiling_quad(&mut scene, height, vec2(8.0, 8.0), material);
        }
        scene.lights.push(Light {
            direction: Vec3::NEG_Y,
            ..Default::default()
        });
        scene.sky = Vec3::ONE;
        let baked = scene.bake("lighting_transmittance");
        // light and sky, the sky is only hidden by the 8x8 quads
        assert_near("light and sky", baked.average(receiver.cell), 0.4, 0.02);
    }

    /// The strongest deringing has a window of 2, where the second band is exactly at the cutoff
    fn lighting_deringing(hardware_rt: bool) {
        let mut scene = TestScene::new(32, hardware_rt);
        floor(&mut scene, 16);
        scene.config.lightprobe_deringing = 2.0;
        scene.lights.push(Light {
            direction: Vec3::NEG_Y,
            ..Default::default()
        });
        scene.probes.push(vec3(0.0, 1.0, 0.0));
        let baked = scene.bake("lighting_deringing");

        let probe = &baked.probes[0];
        let window = (2.0 / PI).powi(4);
        assert_near("L0", probe.l0.y, 0.25, 1e-3);
        assert_near("L1", probe.l1_1.y, 0.5 * window, 1e-3);
        assert_near("L2", probe.l20.y, 0.0, 1e-3);
    }

    /// A mixed light above a wall that covers half of the floor
    fn lighting_shadowmask(hardware_rt: bool) {
        let mut scene = TestScene::new(64, hardware_rt);
        let receiver = floor(&mut scene, 32);
        scene.quad(
            vec3(0.0, 0.1, -5.0),
            Vec3::X * 5.0,
            Vec3::Z * 10.0,
            16,
            DIFFUSE,
        );
        for (channel, direction) in [(0, Vec3::NEG_Y), (1, Vec3::Y)] {
            scene.lights.push(Light {
                direction,
                mixed: true,
                occlusion_channel: channel,
                ..Default::default()
            });
        }
        scene.probes.push(vec3(-0.5, 0.05, 0.0));
        scene.probes.push(vec3(0.5, 0.05, 0.0));
        let resolution = scene.resolution;
        let path = scene.output_path("lighting_shadowmask");
        let baked = scene.bake("lighting_shadowmask");

        // mixed lights are not in the lightmap
        assert_near("lightmap", baked.average(receiver.cell), 0.0, 0.0);

        let mask = image::open(format!("{path}/Lightmap-0_ShadowMask.tga"))
            .unwrap()
            .to_rgba8();
        for y in 1..receiver.cell.size - 1 {
            for x in 1..receiver.cell.size - 1 {
                let p =
                    receiver.point((vec2(x as f32, y as f32) + 0.5) / receiver.cell.size as f32);
                if p.x.abs() < 0.1 {
                    continue;
                }
                let (x, y) = (receiver.cell.x + x, receiver.cell.y + y);
                assert!(x < resolution && y < resolution);
                let lit = if p.x < 0.0 { 255 } else { 0 };
                assert_eq!(mask.get_pixel(x as u32, y as u32).0[..2], [lit, 0], "{p}");
            }
        }

        for (probe, lit) in baked.probes.iter().zip([1.0, 0.0]) {
            assert_near("probe occlusion", probe.occlusion0, lit, 1e-3);
            assert_eq!(probe.occlusion_light0, 0);
            assert_eq!(probe.occlusion_light1, 1);
        }
    }

    /// Every texel is shared by three triangles facing different ways and only one of them is lit
    fn lighting_shared_texels(hardware_rt: bool) {
        for samples in [128, 4] {
            let mut scene = TestScene::new(64, hardware_rt);
            scene.config.direct_light_samples = samples;
            // the diagonals of the quads leave small pieces
            scene.config.coverage_max_samples = 32;
            scene.config.coverage_min_threshold = 0.0;
            let lit = floor(&mut scene, 16);
            let shared = scene.add_cell(16, &DIFFUSE);

            let start = scene.indices.len();
            for x in 0..shared.size {
                let edges = [0.0, 0.5, 0.8, 1.0];
                for i in 0..3 {
                    let origin = vec3(5.0 + x as f32 * 6.0 + i as f32 * 2.0, 0.0, 0.0);
                    // the second one faces up, the others down
                    let (u, v) = if i == 1 {
                        (Vec3::Z, Vec3::X)
                    } else {
                        (Vec3::X, Vec3::Z)
                    };
                    let base = scene.positions.len() as u32;
                    for corner in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
                        let left = edges[i];
                        let texel = x as f32 + left + (edges[i + 1] - left) * corner.x;
                        let uv = vec2(texel / shared.size as f32, corner.y);
                        scene.positions.push(origin + u * corner.x + v * corner.y);
                        scene.normals.push(u.cross(v));
                        let uv = scene.lightmap_uv(shared, uv);
                        scene.uvs.push(uv);
                    }
                    scene
                        .indices
                        .extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
                }
            }
            scene.add_material(start, &DIFFUSE);

            scene.lights.push(Light {
                ty: LightType::Directional,
                direction: Vec3::NEG_Y,
                color: Vec3::ONE,
                ..Default::default()
            });
            let baked = scene.bake(&format!("lighting_shared_texels_{samples}"));

            let expected = baked.average(lit.cell) * 0.3;
            assert!(expected > 0.0);
            // the shares are rounded to whole samples in a texel, but not on average
            assert_near(
                "average",
                baked.average(shared),
                expected,
                expected * if samples == 4 { 0.1 } else { 0.01 },
            );
            for y in 0..shared.size {
                for x in 0..shared.size {
                    let error = (baked.texel(shared, x, y) - expected).abs() * 0.3 / expected;
                    // the diagonal of a quad splits it in two triangles, each one is rounded
                    assert!(error <= 2.01 / samples as f32, "{x} {y} error {error}");
                }
            }
        }
    }

    /// Closed box, the sides face outside
    fn solid_box(scene: &mut TestScene, min: Vec3, max: Vec3) {
        let d = max - min;
        let (x, y, z) = (Vec3::X * d.x, Vec3::Y * d.y, Vec3::Z * d.z);
        scene.quad(min, x, z, 4, DIFFUSE);
        scene.quad(min + y, z, x, 4, DIFFUSE);
        scene.quad(min, y, x, 4, DIFFUSE);
        scene.quad(min + z, x, y, 4, DIFFUSE);
        scene.quad(min, z, y, 4, DIFFUSE);
        scene.quad(min + x, y, z, 4, DIFFUSE);
    }

    /// Floor with 1 texel for each unit, X and Z are the lightmap axes. It starts at `start` texels from the
    /// corner of the cell, so the first texels can be partly covered.
    fn texel_floor(scene: &mut TestScene, size: usize, start: f32, segments: usize) -> Cell {
        let cell = scene.add_cell(size, &DIFFUSE);
        let index_start = scene.indices.len();
        let base = scene.positions.len() as u32;
        let columns = segments as u32 + 1;
        for z in 0..=segments {
            for x in 0..=segments {
                let uv = vec2(x as f32, z as f32) / segments as f32;
                let texel = start + uv * (size as f32 - start);
                scene.positions.push(vec3(texel.x, 0.0, texel.y));
                scene.normals.push(FLOOR_NORMAL);
                let uv = scene.lightmap_uv(cell, texel / size as f32);
                scene.uvs.push(uv);
            }
        }
        for z in 0..segments as u32 {
            for x in 0..segments as u32 {
                let a = base + z * columns + x;
                let b = a + columns;
                scene.indices.extend([a, b, b + 1, a, b + 1, a + 1]);
            }
        }
        scene.add_material(index_start, &DIFFUSE);
        cell
    }

    fn sun_from_above(scene: &mut TestScene) {
        scene.lights.push(Light {
            ty: LightType::Directional,
            direction: Vec3::NEG_Y,
            color: Vec3::ONE,
            ..Default::default()
        });
    }

    /// A solid wall stands on a floor in the sun. The texels it cuts through have to be fully lit, and so do the
    /// hidden ones that a visible texel is filtered or compressed with.
    fn lighting_leak_detection(hardware_rt: bool) {
        let solid = [5.6, 18.4, 5.6, 18.4];
        // the way out of the second box is through the first one
        let overlapping = [5.6, 7.2, 6.6, 18.4];
        for (name, mode, bicubic, walls, hidden) in [
            ("block", LeakDetection::BlockCompression, false, solid, 10..=13),
            ("overlapping", LeakDetection::BlockCompression, false, overlapping, 10..=13),
            ("bilinear", LeakDetection::Bilinear, false, solid, 7..=16),
            ("block_bicubic", LeakDetection::BlockCompression, true, solid, 11..=12),
            ("bicubic", LeakDetection::Bilinear, true, solid, 8..=15),
        ] {
            // the second one has triangles smaller than a texel
            for segments in [1, 80] {
                let mut scene = TestScene::new(128, hardware_rt);
                scene.config.leak_detection = mode;
                scene.config.bicubic = bicubic;
                scene.config.coverage_max_samples = 32;
                scene.config.coverage_min_threshold = 0.0;
                let cell = texel_floor(&mut scene, 32, 0.0, segments);
                for wall in walls.chunks_exact(2) {
                    let min = vec3(wall[0], -3.0, -9.0);
                    solid_box(&mut scene, min, vec3(wall[1], 9.0, 41.0));
                    if walls == solid {
                        break;
                    }
                }
                sun_from_above(&mut scene);
                let baked = scene.bake(&format!("lighting_leak_{name}_{segments}"));

                let sun = baked.texel(cell, 0, 16);
                assert!(sun > 0.0);
                let mut worst = 0.0f32;
                for y in 0..32 {
                    for x in 0..32 {
                        let expected = if hidden.contains(&x) { 0.0 } else { sun };
                        let error = (baked.texel(cell, x, y) - expected).abs() / sun;
                        if error > 0.01 {
                            println!("{name} {segments}: {x} {y} error {error}");
                        }
                        worst = worst.max(error);
                    }
                }
                assert!(worst < 0.01, "{name} {segments}: error {worst}");
            }
        }
    }

    /// The search area of a texel reaches 4 texels from its center. If the wall doesn't cover all of it, the texel has
    /// to be lit, even if only a corner of the area is visible.
    fn lighting_leak_corners(hardware_rt: bool) {
        let mut scene = TestScene::new(128, hardware_rt);
        let cell = texel_floor(&mut scene, 32, 0.0, 1);
        // around (16.3, 16.1), sides at an angle to the lightmap axes
        let center = vec3(16.3, 0.0, 16.1);
        let half = 11.0;
        let (sin, cos) = 0.5f32.sin_cos();
        let (right, forward) = (vec3(cos, 0.0, sin), vec3(-sin, 0.0, cos));
        let (x, y, z) = (right * half * 2.0, Vec3::Y * 12.0, forward * half * 2.0);
        let min = center - right * half - forward * half - Vec3::Y * 3.0;
        scene.quad(min + y, z, x, 4, DIFFUSE);
        scene.quad(min, y, x, 4, DIFFUSE);
        scene.quad(min + z, x, y, 4, DIFFUSE);
        scene.quad(min, z, y, 4, DIFFUSE);
        scene.quad(min + x, y, z, 4, DIFFUSE);
        sun_from_above(&mut scene);
        let baked = scene.bake("lighting_leak_corners");

        // how far a point is outside the wall, negative inside
        let outside = |x: f32, z: f32| {
            let d = vec3(x, 0.0, z) - center;
            d.dot(right).abs().max(d.dot(forward).abs()) - half
        };
        let sun = baked.texel(cell, 0, 0);
        assert!(sun > 0.0);
        let mut hidden = 0;
        for y in 0..32 {
            for x in 0..32 {
                let (left, top) = (x as f32 - 3.5, y as f32 - 3.5);
                let mut visible = f32::MIN;
                for (cx, cy) in [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0), (8.0, 8.0)] {
                    visible = visible.max(outside(left + cx, top + cy));
                }
                let value = baked.texel(cell, x, y);
                if visible > 0.05 {
                    assert!((value - sun).abs() < sun * 0.01, "{x} {y} is {value}");
                } else if visible < 0.0 {
                    hidden += 1;
                    assert_eq!(value, 0.0, "{x} {y}");
                }
            }
        }
        assert!(hidden > 0);
    }

    /// The wall is thinner than a texel and only one side is lit, a texel can't mix both of them. An inverted wall is
    /// like the pockets of a thin mesh that goes through itself, the texels next to it are not inside of anything.
    /// With double sided GI on only one side, rays that go through the wall still have to enter and leave it.
    fn lighting_leak_thin_wall(hardware_rt: bool) {
        for (inverted, double_sided) in [(false, false), (true, false), (false, true)] {
            let mut scene = TestScene::new(128, hardware_rt);
            let cell = texel_floor(&mut scene, 32, 0.0, 1);
            let start = scene.indices.len();
            solid_box(&mut scene, vec3(9.6, -3.0, -9.0), vec3(9.75, 9.0, 41.0));
            if inverted {
                for triangle in scene.indices[start..].chunks_exact_mut(3) {
                    triangle.swap(0, 1);
                }
                for normal in &mut scene.normals[4..] {
                    *normal = -*normal;
                }
            }
            if double_sided {
                // the side at the lowest x
                let side = scene.materials.len() - 2;
                scene.materials[side].backface_gi = true;
            }
            scene.quad(vec3(9.7, 8.0, -9.0), Vec3::X * 50.0, Vec3::Z * 50.0, 4, DIFFUSE);
            sun_from_above(&mut scene);
            let baked = scene.bake(&format!("lighting_leak_thin_wall_{inverted}_{double_sided}"));

            let sun = baked.texel(cell, 0, 16);
            assert!(sun > 0.0);
            for y in 0..32 {
                for x in 0..32 {
                    // the diagonal of the floor has one triangle on each side
                    if x == y {
                        continue;
                    }
                    // double sided surfaces don't limit where in a texel the samples start, the wall cuts this one
                    if double_sided && x == 9 {
                        continue;
                    }
                    let expected = if x < 10 { sun } else { 0.0 };
                    let value = baked.texel(cell, x, y);
                    assert!((value - expected).abs() < sun * 0.01, "{inverted} {double_sided} {x} {y} is {value}");
                }
            }
        }
    }

    /// The first row and column are only covered by 30%, and the shadow starts right next to them
    fn lighting_partial_texels(hardware_rt: bool) {
        for start in [0.7, 0.95] {
            let mut scene = TestScene::new(128, hardware_rt);
            scene.config.coverage_min_threshold = 0.0;
            let cell = texel_floor(&mut scene, 32, start, 1);
            scene.quad(vec3(1.0, 5.0, 1.0), Vec3::X * 50.0, Vec3::Z * 50.0, 4, DIFFUSE);
            sun_from_above(&mut scene);
            let baked = scene.bake(&format!("lighting_partial_texels_{start}"));

            let sun = baked.texel(cell, 0, 0);
            assert!(sun > 0.0);
            let mut worst = 0.0f32;
            for y in 0..32 {
                for x in 0..32 {
                    let expected = if x == 0 || y == 0 { sun } else { 0.0 };
                    worst = worst.max((baked.texel(cell, x, y) - expected).abs() / sun);
                }
            }
            assert!(worst < 0.01, "start {start} error {worst}");
        }
    }

    /// The same scene with Unity's axes and V direction, only the rows of the file are flipped
    fn lighting_unity_rows(hardware_rt: bool) {
        let bake = |system: CoordinateSystem, name: &str| {
            let mut scene = TestScene::new(64, hardware_rt);
            scene.config.coordinate_system = system;
            scene.config.bounce_count = 2;
            // the two bakes have different noise
            scene.config.indirect_samples = 512;
            // the second row of cells isn't full, so the lightmap is different upside down
            let white = Material {
                albedo: 0.8,
                ..DIFFUSE
            };
            let quads = scene.room(Vec3::ZERO, vec3(2.0, 1.0, 3.0), 16, white);
            let light = Material {
                emission: Vec3::splat(5.0),
                ..DIFFUSE
            };
            scene.quad(vec3(0.2, 0.9, 0.2), Vec3::X * 0.5, Vec3::Z * 0.5, 8, light);
            (scene.bake(name), quads)
        };
        let (expected, quads) = bake(CoordinateSystem::Default, "lighting_rows_default");
        let (mut baked, _) = bake(CoordinateSystem::Unity, "lighting_rows_unity");
        let rows: Vec<_> = baked.diffuse.chunks_exact(baked.resolution).rev().collect();
        baked.diffuse = rows.concat();

        for quad in &quads {
            let cell = quad.cell;
            let average = expected.average(cell);
            assert!(average > 0.0);
            assert_near("average", baked.average(cell), average, average * 0.02);

            let mut error = 0.0;
            for y in 0..cell.size {
                for x in 0..cell.size {
                    error += (baked.texel(cell, x, y) - expected.texel(cell, x, y)).abs();
                }
            }
            error /= (cell.size * cell.size) as f32;
            assert_near("texel error", error, 0.0, average * 0.1);
        }
    }

    /// Thin strips packed into single rows and columns right next to each other. Each one faces a
    /// different direction, so any light that leaks between them changes the result.
    fn lighting_collapsed_charts(hardware_rt: bool) {
        lighting_packed_charts(hardware_rt, 64, true, false);
    }

    /// The same with bicubic filtering, which also needs a margin around collapsed charts
    fn lighting_bicubic_charts(hardware_rt: bool) {
        for collapse in [false, true] {
            lighting_packed_charts(hardware_rt, 128, collapse, true);
        }
    }

    fn lighting_packed_charts(hardware_rt: bool, size: usize, collapse: bool, bicubic: bool) {
        const STRIPS: usize = 100;

        let mut scene = TestScene::new(size, hardware_rt);
        scene.config.preview_settings.dilate = true;
        scene.config.preview_settings.fix_seams = true;
        scene.config.bicubic = bicubic;
        sun_from_above(&mut scene);

        let mut packer = UVPacker::new(size as u32, size as u32, 10, true, 1.0);
        packer.collapse_charts = collapse;
        packer.bicubic = bicubic;

        // both parts of a strip share an edge, so it's a seam
        for i in 0..STRIPS * 2 {
            let strip = i / 2;
            let angle = (strip * 37 % STRIPS) as f32 / STRIPS as f32 * 1.4;
            let origin = vec3((strip % 10) as f32 * 2.0, 0.0, (strip / 10) as f32 * 4.0);
            let across = vec3(angle.cos(), angle.sin(), 0.0) * 0.02;
            let along = match strip % 3 {
                0 => Vec3::Z * 0.01,
                _ => Vec3::Z * 2.0,
            };
            // some charts are large enough to keep their margin
            let across = if strip % 7 == 0 { across * 20.0 } else { across };
            let base = scene.positions.len() as u32;
            for uv in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
                let offset = uv.x + (i % 2) as f32;
                scene
                    .positions
                    .push(origin + across * offset + along * uv.y);
                scene.normals.push(along.cross(across).normalize());
                // some are horizontal
                let source = vec2(offset * across.length() + i as f32 * 0.001, uv.y * along.z);
                let uv = if strip % 2 == 0 { source } else { vec2(source.y, source.x) };
                scene.uvs.push(uv);
            }
            scene
                .indices
                .extend([0, 2, 1, 0, 3, 2].map(|index| base + index));
        }
        scene.add_material(0, &DIFFUSE);

        packer.add_mesh(
            &scene.positions,
            &scene.uvs,
            &scene.indices,
            1.0,
            0,
            None,
        );
        assert!(packer.pack());
        assert_eq!(packer.has_collapsed_charts(0), collapse);

        let count = scene.uvs.len();
        let mut output_uvs = vec![Vec2::ZERO; count];
        assert!(packer.get_mesh_uvs(0, false, &mut output_uvs));
        assert!(packer.get_mesh_uvs(0, true, &mut scene.uvs));
        if collapse {
            scene.output_uvs = output_uvs.clone();
        }

        let normals = scene.normals.clone();
        let baked = scene.bake(&format!("lighting_packed_charts_{collapse}_{bicubic}"));

        let sample = |uv: Vec2| sample_lightmap(&baked, uv, bicubic);

        let mut brightest = 0.0f32;
        for i in 0..count {
            brightest = brightest.max(sample(output_uvs[i]) / normals[i].y);
        }
        assert!(brightest > 0.0);
        for i in 0..count {
            let expected = normals[i].y * brightest;
            let value = sample(output_uvs[i]);
            assert!(
                (value - expected).abs() < 0.01 * brightest,
                "vertex {i} is {value} instead of {expected}"
            );
        }
    }

    /// Bilinear, or bicubic with a cubic B-spline
    fn sample_lightmap(baked: &Baked, uv: Vec2, bicubic: bool) -> f32 {
        let size = baked.resolution as i32;
        let p = uv * size as f32 - 0.5;
        let weight = |d: f32| match d.abs() {
            d if !bicubic => (1.0 - d).max(0.0),
            d if d < 1.0 => (4.0 - 6.0 * d * d + 3.0 * d * d * d) / 6.0,
            d => (2.0 - d).max(0.0).powi(3) / 6.0,
        };
        let mut sum = 0.0;
        for y in p.y.floor() as i32 - 1..p.y.floor() as i32 + 3 {
            for x in p.x.floor() as i32 - 1..p.x.floor() as i32 + 3 {
                let tx = x.clamp(0, size - 1) as usize;
                let ty = y.clamp(0, size - 1) as usize;
                let weight = weight(p.x - x as f32) * weight(p.y - y as f32);
                sum += baked.diffuse[ty * size as usize + tx][1] * weight;
            }
        }
        sum
    }

    /// Concave charts with edges in every direction, each one has a different brightness that is the same everywhere
    /// on it. Anything else is light from other charts or texels without any.
    fn lighting_chart_leaks(hardware_rt: bool) {
        const POINTS: usize = 9;

        let mut failed = false;
        for (bicubic, collapse) in [(false, false), (false, true), (true, false), (true, true)] {
            for (charts, size) in [(40, 128), (400, 256), (1500, 256)] {
                let mut seed = 7u32;
                let mut random = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed >> 8) as f32 / (1 << 24) as f32
                };

                let mut scene = TestScene::new(size, hardware_rt);
                scene.config.preview_settings.dilate = true;
                scene.config.coverage_min_threshold = 0.05;
                scene.config.bicubic = bicubic;
                sun_from_above(&mut scene);

                for chart in 0..charts {
                    let origin = vec3((chart % 40) as f32 * 8.0, 0.0, (chart / 40) as f32 * 8.0);
                    let angle = random() * 1.4;
                    let right = vec3(angle.cos(), angle.sin(), 0.0);
                    let normal = vec3(-angle.sin(), angle.cos(), 0.0);
                    let extent = vec2(0.1 + random(), 0.1 + random() * random() * 3.0);
                    let base = scene.positions.len() as u32;
                    for i in 0..=POINTS {
                        let mut uv = extent * 0.5;
                        if i > 0 {
                            let angle = i as f32 / POINTS as f32 * std::f32::consts::TAU;
                            let radius = 0.1 + 0.4 * random();
                            uv += extent * Vec2::from_angle(angle) * radius;
                        }
                        scene.positions.push(origin + right * uv.x + Vec3::Z * uv.y);
                        scene.normals.push(normal);
                        scene.uvs.push(uv);
                    }
                    for i in 0..POINTS as u32 {
                        let next = 1 + (i + 1) % POINTS as u32;
                        scene.indices.extend([base, base + next, base + 1 + i]);
                    }
                }
                scene.add_material(0, &DIFFUSE);

                let mut packer = UVPacker::new(size as u32, size as u32, 10, true, 0.0);
                packer.collapse_charts = collapse;
                packer.bicubic = bicubic;
                packer.add_mesh(
                    &scene.positions,
                    &scene.uvs,
                    &scene.indices,
                    1.0,
                    0,
                    None,
                );
                assert!(packer.pack());

                let count = scene.uvs.len();
                let mut output_uvs = vec![Vec2::ZERO; count];
                assert!(packer.get_mesh_uvs(0, false, &mut output_uvs));
                assert!(packer.get_mesh_uvs(0, true, &mut scene.uvs));
                if packer.has_collapsed_charts(0) {
                    scene.output_uvs = output_uvs.clone();
                }

                let normals = scene.normals.clone();
                let indices = scene.indices.clone();
                let baked = scene.bake(&format!("lighting_chart_leaks_{bicubic}_{collapse}"));

                // the light of a surface that faces the sun
                let mut full = Vec::with_capacity(count);
                for i in 0..count {
                    full.push(sample_lightmap(&baked, output_uvs[i], bicubic) / normals[i].y);
                }
                full.sort_unstable_by(f32::total_cmp);
                let full = full[count / 2];
                assert!(full > 0.0);

                const STEPS: usize = 12;
                let mut worst = 0.0f32;
                let mut leaks = 0;
                let mut samples = 0;
                for triangle in indices.chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|i| output_uvs[triangle[i] as usize]);
                    let expected = normals[triangle[0] as usize].y;
                    for i in 0..=STEPS {
                        for j in 0..=STEPS - i {
                            let (u, v) = (i as f32 / STEPS as f32, j as f32 / STEPS as f32);
                            let uv = a + (b - a) * u + (c - a) * v;
                            let value = sample_lightmap(&baked, uv, bicubic) / full;
                            let error = (value - expected).abs();
                            worst = worst.max(error);
                            leaks += (error > 0.01) as usize;
                            samples += 1;
                        }
                    }
                }
                println!(
                    "LEAKS bicubic {bicubic} collapse {collapse} {charts} in {size}: worst {worst:.4}, {leaks} of {samples} samples"
                );
                failed |= worst > 0.01;
            }
        }
        assert!(!failed);
    }

    /// Strips that are a single texel wide in the lightmap, without any space between them. Every second one is below
    /// a plate and nearly dark. All normals are the same.
    /// Returns the first and last texel of each strip.
    fn collapsed_strips(hardware_rt: bool, samples: u32, denoise: bool) -> (Baked, Vec<[Vec2; 2]>) {
        const GAP: f32 = 0.04;
        const SIZE: usize = 256;
        const STRIPS: usize = 1500;

        let mut scene = TestScene::new(SIZE, hardware_rt);
        scene.config.direct_emission_samples = samples;
        scene.config.direct_light_samples = samples;
        scene.config.indirect_samples = samples;
        scene.config.preview_settings.denoise = denoise;
        scene.config.preview_settings.dilate = true;
        scene.config.lightmap_mode = LightmapMode::NonDirectional;

        let mut packer = UVPacker::new(SIZE as u32, SIZE as u32, 10, true, 1.0);
        packer.collapse_charts = true;

        let mut add_quad = |origin: Vec3, size: Vec2| {
            let base = scene.positions.len() as u32;
            let source = vec2(base as f32 * 0.37, 0.0);
            for uv in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
                let p = uv * size;
                scene.positions.push(origin + vec3(p.x, 0.0, p.y));
                scene.normals.push(Vec3::Y);
                scene.uvs.push(source + p);
            }
            let indices = [0, 2, 1, 0, 3, 2].map(|index| base + index);
            scene.indices.extend(indices);
        };
        for strip in 0..STRIPS {
            let height = if strip % 2 == 0 { 0.0 } else { -GAP };
            let x = (strip / 2 % 50) as f32 * 0.2;
            let z = (strip / 100) as f32 * 0.6;
            let length = 0.2 + (strip / 2 * 7 % 11) as f32 * 0.03;
            add_quad(vec3(x, height, z), vec2(0.02, length));
        }
        add_quad(vec3(-3.0, -GAP * 0.5, -3.0), vec2(16.0, 15.0));
        // soft shadows over all strips
        for slat in 0..10 {
            add_quad(vec3(slat as f32, 0.8, 0.0), vec2(0.5, 9.0));
        }
        scene.add_material(0, &DIFFUSE);

        scene.lights.push(Light {
            ty: LightType::Area,
            position: vec3(5.0, 3.0, 4.5),
            direction: Vec3::Y,
            up: Vec3::Z,
            range: 100.0,
            area_or_cookie_size: vec2(3.0, 3.0),
            color: Vec3::ONE,
            ..Default::default()
        });

        packer.add_mesh(&scene.positions, &scene.uvs, &scene.indices, 1.0, 0, None);
        assert!(packer.pack());
        assert!(packer.has_collapsed_charts(0));
        let mut output_uvs = vec![Vec2::ZERO; scene.uvs.len()];
        assert!(packer.get_mesh_uvs(0, false, &mut output_uvs));
        assert!(packer.get_mesh_uvs(0, true, &mut scene.uvs));
        scene.output_uvs = output_uvs.clone();

        let mut strips = Vec::with_capacity(STRIPS);
        for uvs in output_uvs.chunks_exact(4).take(STRIPS) {
            let start = uvs[0].min(uvs[2]) * SIZE as f32;
            let end = uvs[0].max(uvs[2]) * SIZE as f32;
            strips.push([start.floor(), end.floor()]);
        }
        (scene.bake("collapsed_strips"), strips)
    }

    /// Light can't get from one collapsed chart to the ones next to it, even if they are closer together than a texel
    fn lighting_collapsed_denoiser(hardware_rt: bool) {
        let (reference, strips) = collapsed_strips(hardware_rt, 8192, false);
        let mut errors = [0.0; 2];
        for (i, denoise) in [false, true].into_iter().enumerate() {
            let (baked, _) = collapsed_strips(hardware_rt, 64, denoise);
            let mut lit = 0.0;
            let mut leaked = 0.0;
            let mut error = 0.0;
            for (strip, [start, end]) in strips.iter().enumerate() {
                for y in start.y as usize..=end.y as usize {
                    for x in start.x as usize..=end.x as usize {
                        let texel = y * baked.resolution + x;
                        let value = baked.diffuse[texel][1];
                        let difference = value - reference.diffuse[texel][1];
                        if strip % 2 == 0 {
                            lit += value;
                            error += difference.powi(2);
                        } else {
                            leaked += difference.abs();
                        }
                    }
                }
            }
            println!("denoise {denoise}: lit {lit} leaked {leaked} error {error}");
            assert!(lit > 0.0);
            assert!(leaked < lit * 0.002, "denoise {denoise}: {leaked} of {lit}");
            errors[i] = error;
        }
        // only a few texels to average in each strip, but it still has to be better
        assert!(errors[1] < errors[0] * 0.5);
    }

    macro_rules! lighting_tests {
        ($($name:ident,)*) => {
            mod hardware {
                $(#[test] fn $name() { super::$name(true); })*
            }
            mod software {
                $(#[test] fn $name() { super::$name(false); })*
            }
        };
    }

    // separate tests, so they run at the same time
    lighting_tests! {
        lighting_furnace,
        lighting_unity_rows,
        lighting_collapsed_charts,
        lighting_bicubic_charts,
        lighting_chart_leaks,
        lighting_collapsed_denoiser,
        lighting_lights,
        lighting_emission,
        lighting_denoiser,
        lighting_denoiser_tilted_normals,
        lighting_denoiser_shared_texels,
        lighting_denoiser_copy,
        lighting_transparent_emission,
        lighting_blocked_dim_emission,
        lighting_transmittance,
        lighting_deringing,
        lighting_shadowmask,
        lighting_shared_texels,
        lighting_leak_detection,
        lighting_leak_corners,
        lighting_leak_thin_wall,
        lighting_partial_texels,
    }

    struct Random(u32);
    impl Random {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn range(&mut self, min: f32, max: f32) -> f32 {
            min + (max - min) * self.next()
        }
    }

    /// A hall with an open roof, smooth spheres, cutout leaves, small emissive quads and every type of
    /// light, most of them with a short range. Uses all bake shaders except the shadowmask.
    fn bench_scene(hardware_rt: bool, quality: u32) -> TestScene {
        let mut scene = TestScene::new(2048, hardware_rt);
        let config = &mut scene.config;
        config.vulkan_validation_layers = false;
        config.direct_light_samples = 32 * quality;
        config.direct_emission_samples = 64 * quality;
        config.indirect_samples = 64 * quality;
        config.probe_samples = 256 * quality;
        config.bounce_count = 2;
        config.lightprobe_deringing = 4.0;
        scene.sky = vec3(0.2, 0.3, 0.5);

        let mut random = Random(0x9E3779B9);
        let gray = Material {
            albedo: 0.6,
            ..DIFFUSE
        };
        let size = vec3(24.0, 5.0, 16.0);
        let (x, y, z) = (Vec3::X * size.x, Vec3::Y * size.y, Vec3::Z * size.z);
        scene.quad(Vec3::ZERO, z, x, 1024, gray);
        scene.quad(Vec3::ZERO, x, y, 512, gray);
        scene.quad(z, y, x, 512, gray);
        scene.quad(Vec3::ZERO, y, z, 512, gray);
        scene.quad(x, z, y, 512, gray);
        // half of the roof
        scene.quad(y, x * 0.5, z, 512, gray);

        for _ in 0..80 {
            let radius = random.range(0.2, 0.6);
            let center = vec3(
                random.range(1.0, size.x - 1.0),
                random.range(radius, 3.0),
                random.range(1.0, size.z - 1.0),
            );
            scene.sphere(center, radius, 24, 64, gray);
        }

        // round leaf
        const ALPHA_SIZE: u32 = 64;
        let mut alpha = Vec::new();
        for y in 0..ALPHA_SIZE {
            for x in 0..ALPHA_SIZE {
                let d = (vec2(x as f32, y as f32) + 0.5) / ALPHA_SIZE as f32 - 0.5;
                alpha.push(if d.length() < 0.45 { 255 } else { 0 });
            }
        }
        scene.alpha_textures.push((ALPHA_SIZE, alpha));
        let first_leaf = scene.indices.len();
        for _ in 0..2000 {
            let center = vec3(
                random.range(14.0, 22.0),
                random.range(2.0, 4.5),
                random.range(4.0, 12.0),
            );
            let u = vec3(random.next(), random.next(), random.next()) - 0.5;
            let u = u.normalize() * 0.3;
            let v = u.cross(Vec3::Y).normalize() * 0.3;
            let leaf = Material {
                transparent: true,
                backface_gi: true,
                alpha_index: 0,
                ..gray
            };
            scene.quad(center, u, v, 8, leaf);
        }
        // the leaves need uvs over the whole alpha texture, so it's baked into an atlas of the
        // same layout as the lightmap would be: repeat it with a scale that matches the cells
        let cells = (scene.resolution / 8) as f32;
        for material in &mut scene.materials {
            if material.index_start as usize >= first_leaf {
                material.main_uv_scale = Vec2::splat(cells);
                material.alpha_wrap = true;
            }
        }

        for i in 0..64 {
            let center = vec3(
                random.range(0.5, size.x - 0.5),
                random.range(0.3, 4.0),
                random.range(0.5, size.z - 0.5),
            );
            let u = vec3(random.next(), random.next(), random.next()) - 0.5;
            let u = u.normalize() * random.range(0.05, 0.4);
            let v = u.cross(Vec3::X).normalize() * random.range(0.05, 0.4);
            let emissive = Material {
                emission: vec3(1.0 + (i % 3) as f32 * 4.0, 4.0, 1.0 + (i % 5) as f32 * 2.0),
                backface_gi: i % 4 == 0,
                ..gray
            };
            scene.quad(center, u, v, 8, emissive);
        }

        for i in 0..40 {
            let ty = match i {
                0 => LightType::Directional,
                1 | 2 => LightType::Area,
                3 | 4 => LightType::Disc,
                _ if i % 3 == 0 => LightType::Spot,
                _ => LightType::Point,
            };
            scene.lights.push(Light {
                ty,
                position: vec3(
                    random.range(1.0, size.x - 1.0),
                    random.range(2.5, 4.5),
                    random.range(1.0, size.z - 1.0),
                ),
                direction: if i == 0 {
                    vec3(-0.5, -0.8, 0.2).normalize()
                } else {
                    Vec3::Y
                },
                up: Vec3::Z,
                range: random.range(3.0, 7.0),
                color: vec3(random.next(), random.next(), random.next()),
                shadow_radius_or_angle: if i == 0 { 0.02 } else { 0.05 },
                spot_outer: 80.0,
                spot_inner_percent: 60.0,
                area_or_cookie_size: vec2(0.8, 0.5),
                ..Default::default()
            });
        }

        for x in 0..48 {
            for y in 0..8 {
                for z in 0..32 {
                    let p = vec3(x as f32 / 48.0, y as f32 / 8.0, z as f32 / 32.0);
                    scene.probes.push(p * size + vec3(0.25, 0.3, 0.25));
                }
            }
        }
        scene
    }

    /// Rectangle with square texels, unlike `quad`
    struct Chart {
        origin: Vec3,
        u: Vec3,
        v: Vec3,
        material: Material,
    }

    /// Fills rows from the tallest chart down, with a texel between all of them
    fn add_charts(scene: &mut TestScene, charts: &mut Vec<Chart>, density: f32) {
        for chart in charts.iter_mut() {
            // same rectangle and side, the longest edge is horizontal
            if chart.v.length() > chart.u.length() {
                chart.origin += chart.u;
                (chart.u, chart.v) = (chart.v, -chart.u);
            }
        }
        charts.sort_by(|a, b| b.v.length().total_cmp(&a.v.length()));
        for chart in charts {
            add_chart(scene, chart, density);
        }
        scene.shelf = Cell {
            x: 0,
            y: scene.shelf.y + scene.shelf.size + 1,
            size: 0,
        };
    }

    fn add_chart(scene: &mut TestScene, chart: &Chart, density: f32) {
        let &Chart {
            origin,
            u,
            v,
            material,
        } = chart;
        let width = ((u.length() * density).round() as usize).max(1);
        let height = ((v.length() * density).round() as usize).max(1);
        let shelf = &mut scene.shelf;
        if shelf.x + width > scene.resolution {
            shelf.x = 0;
            shelf.y += shelf.size + 1;
            shelf.size = 0;
        }
        shelf.size = shelf.size.max(height);
        let (x, y) = (shelf.x, shelf.y);
        shelf.x += width + 1;
        assert!(y + height <= scene.resolution, "lightmap is full");

        let albedo = (material.albedo * 255.0).round() as u8;
        let e = material.emission;
        let emission = encode_r11g11b10(e.x, e.y, e.z);
        for row in y..y + height {
            for column in x..x + width {
                let index = (row * scene.resolution + column) * 4;
                scene.albedo[index..index + 4].copy_from_slice(&[albedo, albedo, albedo, 255]);
                scene.emission[index..index + 4].copy_from_slice(&emission);
            }
        }

        let base = scene.positions.len() as u32;
        let start = scene.indices.len();
        for uv in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
            scene.positions.push(origin + u * uv.x + v * uv.y);
            scene.normals.push(u.cross(v).normalize());
            let texel = vec2(x as f32, y as f32) + uv * vec2(width as f32, height as f32);
            scene.uvs.push(texel / scene.resolution as f32);
        }
        scene
            .indices
            .extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
        scene.add_material(start, &material);
    }

    fn chart(charts: &mut Vec<Chart>, origin: Vec3, u: Vec3, v: Vec3, material: Material) {
        charts.push(Chart {
            origin,
            u,
            v,
            material,
        });
    }

    /// All sides face outside
    fn block(charts: &mut Vec<Chart>, min: Vec3, max: Vec3, material: Material) {
        let d = max - min;
        let (x, y, z) = (Vec3::X * d.x, Vec3::Y * d.y, Vec3::Z * d.z);
        chart(charts, min, y, x, material);
        chart(charts, min + z, x, y, material);
        chart(charts, min, z, y, material);
        chart(charts, min + x, y, z, material);
        chart(charts, min, x, z, material);
        chart(charts, min + y, z, x, material);
    }

    /// Two rooms with a door between them. The first one has windows for the sun and the sky, a small lamp and
    /// furniture, the second one only gets indirect light. Made for the denoiser: contact shadows, thin shelves,
    /// charts of a few texels, curved surfaces and soft gradients on large walls.
    fn interior_scene(hardware_rt: bool, samples: [u32; 3]) -> TestScene {
        let mut scene = TestScene::new(1024, hardware_rt);
        let config = &mut scene.config;
        config.vulkan_validation_layers = false;
        config.direct_light_samples = samples[0];
        config.direct_emission_samples = samples[1];
        config.indirect_samples = samples[2];
        config.probe_samples = 0;
        config.bounce_count = 4;
        scene.sky = vec3(0.8, 1.1, 1.6);

        const DENSITY: f32 = 40.0;
        const HEIGHT: f32 = 3.0;
        const THICKNESS: f32 = 0.2;
        let white = Material {
            albedo: 0.75,
            ..DIFFUSE
        };
        let wood = Material {
            albedo: 0.4,
            ..DIFFUSE
        };
        let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
        let mut charts = Vec::new();

        // floor and ceiling of both rooms
        chart(&mut charts, Vec3::ZERO, z * 6.0, x * 6.0, wood);
        chart(&mut charts, y * HEIGHT, x * 6.0, z * 6.0, white);
        chart(&mut charts, x * 6.2, z * 6.0, x * 4.0, wood);
        chart(&mut charts, vec3(6.2, HEIGHT, 0.0), x * 4.0, z * 6.0, white);
        // walls between the rooms, around the door
        let wall = |charts: &mut Vec<Chart>, min: Vec3, max: Vec3| block(charts, min, max, white);
        wall(&mut charts, x * 6.0, vec3(6.0 + THICKNESS, HEIGHT, 3.5));
        wall(&mut charts, vec3(6.0, 0.0, 4.5), vec3(6.0 + THICKNESS, HEIGHT, 6.0));
        // around the windows
        wall(&mut charts, x * -THICKNESS, vec3(0.0, 0.9, 6.0));
        wall(&mut charts, vec3(-THICKNESS, 2.4, 0.0), vec3(0.0, HEIGHT, 6.0));
        for (start, end) in [(0.0, 1.0), (2.2, 3.4), (4.6, 6.0)] {
            wall(&mut charts, vec3(-THICKNESS, 0.9, start), vec3(0.0, 2.4, end));
        }
        // the rest of the walls
        chart(&mut charts, Vec3::ZERO, x * 6.0, y * HEIGHT, white);
        chart(&mut charts, z * 6.0, y * HEIGHT, x * 6.0, white);
        chart(&mut charts, x * 6.2, x * 4.0, y * HEIGHT, white);
        chart(&mut charts, vec3(6.2, 0.0, 6.0), y * HEIGHT, x * 4.0, white);
        chart(&mut charts, x * 10.2, z * 6.0, y * HEIGHT, white);

        // tables
        for (corner, size) in [
            (vec3(1.6, 0.0, 2.0), vec3(1.6, 0.75, 0.9)),
            (vec3(7.6, 0.0, 1.0), vec3(1.4, 0.6, 1.4)),
        ] {
            let top = corner + size;
            block(&mut charts, vec3(corner.x, top.y - 0.06, corner.z), top, wood);
            for leg in [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE] {
                let min = corner + vec3(leg.x * (size.x - 0.08), 0.0, leg.y * (size.z - 0.08));
                block(&mut charts, min, min + vec3(0.08, size.y - 0.06, 0.08), wood);
            }
        }
        // shelf
        for i in 0..5 {
            let min = vec3(3.6, 0.1 + i as f32 * 0.45, 0.02);
            block(&mut charts, min, min + vec3(1.8, 0.04, 0.35), wood);
        }
        for i in 0..2 {
            let min = vec3(3.56 + i as f32 * 1.84, 0.0, 0.02);
            block(&mut charts, min, min + vec3(0.04, 2.1, 0.35), wood);
        }
        let mut random = Random(0x2545F491);
        for i in 0..28 {
            let size = vec3(0.06, random.range(0.15, 0.33), random.range(0.15, 0.28));
            let min = vec3(
                3.65 + (i % 7) as f32 * 0.24 + random.range(0.0, 0.1),
                0.142 + (i / 7) as f32 * 0.45,
                0.03,
            );
            block(&mut charts, min, min + size, white);
        }
        // boxes on the floor
        for (corner, size) in [
            (vec3(4.6, 0.0, 4.6), 0.9),
            (vec3(4.8, 0.9, 4.9), 0.45),
            (vec3(9.0, 0.0, 4.4), 0.8),
            (vec3(6.6, 0.0, 5.2), 0.5),
        ] {
            block(&mut charts, corner, corner + size, white);
        }

        // lamp on the table
        let lamp = Material {
            emission: vec3(30.0, 22.0, 12.0),
            ..white
        };
        block(&mut charts, vec3(2.8, 1.05, 2.2), vec3(2.88, 1.13, 2.28), lamp);
        add_charts(&mut scene, &mut charts, DENSITY);

        for (center, radius) in [
            (vec3(2.1, 0.75 + 0.2, 2.4), 0.2),
            (vec3(3.4, 0.4, 4.2), 0.4),
            (vec3(8.2, 0.6 + 0.25, 1.6), 0.25),
            (vec3(7.8, 0.35, 3.6), 0.35),
        ] {
            scene.sphere(center, radius, 24, 64, white);
        }

        // the sun, and a ceiling light of the second room
        scene.lights.push(Light {
            ty: LightType::Directional,
            direction: vec3(0.75, -0.55, -0.25).normalize(),
            up: Vec3::Y,
            range: 100.0,
            color: vec3(6.0, 5.4, 4.6),
            shadow_radius_or_angle: 0.02,
            ..Default::default()
        });
        scene.lights.push(Light {
            ty: LightType::Area,
            position: vec3(9.4, 2.9, 5.0),
            direction: Vec3::NEG_Y,
            up: Vec3::Z,
            range: 20.0,
            color: vec3(1.0, 1.2, 1.5),
            area_or_cookie_size: vec2(0.5, 0.15),
            ..Default::default()
        });
        scene
    }

    /// Relative error of all texels in percent, for each one and for the average of the 9x9 texels around it.
    /// The second one is from blotches and lost detail, noise mostly averages out.
    fn denoise_error(diffuse: &[[f32; 3]], reference: &[[f32; 3]], resolution: usize) -> (f32, f32) {
        const RADIUS: usize = 4;
        let green = |values: &[[f32; 3]], i: usize| values[i][1];

        let mut sum = 0.0;
        let mut count = 0;
        for i in 0..reference.len() {
            sum += green(reference, i);
            count += (green(reference, i) > 0.0) as usize;
        }
        // very dark texels would have a large error that isn't visible
        let dark = sum / count as f32 * 0.05;

        let mut errors = vec![0.0f32; reference.len()];
        for i in 0..reference.len() {
            let expected = green(reference, i);
            if expected > 0.0 {
                let error = (green(diffuse, i) - expected) / (expected + dark);
                errors[i] = error.clamp(-1.0, 1.0);
            }
        }

        let mut texel_error = 0.0f64;
        let mut low_error = 0.0f64;
        for y in 0..resolution {
            for x in 0..resolution {
                let i = y * resolution + x;
                if green(reference, i) <= 0.0 {
                    continue;
                }
                let mut sum = 0.0;
                let mut weight = 0.0;
                for v in y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(resolution) {
                    for u in x.saturating_sub(RADIUS)..(x + RADIUS + 1).min(resolution) {
                        let j = v * resolution + u;
                        if green(reference, j) > 0.0 {
                            sum += errors[j];
                            weight += 1.0;
                        }
                    }
                }
                texel_error += (errors[i] as f64).powi(2);
                low_error += (sum as f64 / weight).powi(2);
            }
        }
        let percent = |sum: f64| ((sum / count as f64).sqrt() * 100.0) as f32;
        (percent(texel_error), percent(low_error))
    }

    /// Unevenness that isn't in the reference, in percent. Only counts parts without any detail in the reference, where
    /// even small differences are visible: the first one is between neighboring texels, the second one between 5x5
    /// averages 5 texels apart.
    fn unevenness(diffuse: &[[f32; 3]], reference: &[[f32; 3]], resolution: usize) -> (f32, f32) {
        let mut sum = 0.0;
        for texel in reference {
            sum += texel[1];
        }
        let dark = sum / reference.len() as f32 * 0.05;

        let mut results = [0.0f32; 2];
        for (result, radius, step) in [(0, 0usize, 1usize), (1, 2, 5)] {
            let extent = radius + step;
            let texels = ((radius * 2 + 1) * (radius * 2 + 1)) as f32;
            let mut sum = 0.0f64;
            let mut count = 0;
            for y in extent..resolution - extent {
                'texels: for x in extent..resolution - extent {
                    let mut average = [[0.0f32; 3]; 2];
                    for (i, offset) in [(0, 0), (1, step), (2, step * 2)] {
                        for v in y - radius..=y + radius {
                            for u in x + offset - step - radius..=x + offset - step + radius {
                                let texel = v * resolution + u;
                                if reference[texel][1] <= 0.0 {
                                    continue 'texels;
                                }
                                average[0][i] += diffuse[texel][1];
                                average[1][i] += reference[texel][1];
                            }
                        }
                    }
                    let bend = |v: [f32; 3]| (v[0] + v[2] - 2.0 * v[1]) / (average[1][1] + dark * texels);
                    // the reference has a bit of noise too
                    if bend(average[1]).abs() < 0.01 {
                        sum += (bend(average[0]) - bend(average[1])).abs() as f64;
                        count += 1;
                    }
                }
            }
            results[result] = (sum / count as f64 * 100.0) as f32;
        }
        (results[0], results[1])
    }

    fn save_png(path: &str, pixels: &[[f32; 3]], resolution: usize, exposure: f32) {
        let mut bytes = Vec::with_capacity(pixels.len() * 3);
        for pixel in pixels {
            for value in pixel {
                let value = (value * exposure).max(0.0);
                let mapped = (value / (1.0 + value * 0.3)).min(1.0).powf(1.0 / 2.2);
                bytes.push((mapped * 255.0 + 0.5) as u8);
            }
        }
        let size = resolution as u32;
        image::save_buffer(path, &bytes, size, size, image::ColorType::Rgb8).unwrap();
    }

    const DENOISE_REFERENCE: &str = "temp/denoise_reference.exr";

    /// Error with and without the denoiser compared with the result of bench_denoise_reference, and images of both in temp
    #[test]
    #[ignore]
    fn bench_denoise() {
        let reference = load_exr(DENOISE_REFERENCE);
        let average = average(reference.as_flattened()) as f32;
        // places that get little light, low frequency noise is the most visible there
        let mut sorted = Vec::with_capacity(reference.len());
        for texel in &reference {
            if texel[1] > 0.0 {
                sorted.push(texel[1]);
            }
        }
        sorted.sort_unstable_by(f32::total_cmp);
        let limit = sorted[sorted.len() / 10];
        let mut dark_reference = reference.clone();
        for texel in &mut dark_reference {
            if texel[1] > limit {
                *texel = [0.0; 3];
            }
        }
        for (name, samples) in [("default", [64, 512, 512]), ("high", [256, 2048, 2048])] {
            for denoise in [false, true] {
                let mut scene = interior_scene(true, samples);
                scene.config.preview_settings.denoise = denoise;
                scene.config.preview_settings.dilate = true;
                let resolution = scene.resolution;
                let baked = scene.bake("denoise");
                let (error, low_error) = denoise_error(&baked.diffuse, &reference, resolution);
                let (_, dark_error) = denoise_error(&baked.diffuse, &dark_reference, resolution);
                let (fine, coarse) = unevenness(&baked.diffuse, &reference, resolution);
                println!(
                    "RESULT {name} denoise {denoise}: error {error:.3}% low frequency {low_error:.3}% in the darkest texels {dark_error:.3}% unevenness {fine:.3}% {coarse:.3}%"
                );
                let path = format!("temp/denoise_{name}_{denoise}.png");
                save_png(&path, &baked.diffuse, resolution, 0.35 / average);
            }
        }
        save_png("temp/denoise_reference.png", &reference, 1024, 0.35 / average);
    }

    #[test]
    #[ignore]
    fn bench_denoise_reference() {
        interior_scene(true, [8192, 65536, 65536]).bake("denoise_reference");
        let path = "temp/denoise_reference_hw/Lightmap-0_Diffuse.exr";
        std::fs::copy(path, DENOISE_REFERENCE).unwrap();
    }

    /// Difference between the path tracer and DENOISE_REFERENCE, which has to be from the bounce cache, without the
    /// denoiser. A block of texels is biased if its average differs by a lot more than the noise in it explains.
    /// Writes the difference to temp, brighter than the cache is red, darker is blue.
    #[test]
    #[ignore]
    fn bench_cache_bias() {
        const BLOCK: usize = 8;
        const COUNT: f32 = (BLOCK * BLOCK) as f32;
        let cache = load_exr(DENOISE_REFERENCE);
        let scene = interior_scene(true, [1024, 8192, 4096]);
        let resolution = scene.resolution;
        let paths = scene.bake("cache_bias").diffuse;

        let cache_average = average(cache.as_flattened()) as f32;
        let paths_average = average(paths.as_flattened()) as f32;
        println!("RESULT average: cache {cache_average} paths {paths_average}");

        let mut image = vec![[0.0f32; 3]; cache.len()];
        for (pixel, (cache, paths)) in image.iter_mut().zip(cache.iter().zip(&paths)) {
            let difference = (paths[1] - cache[1]) / (cache[1] + cache_average * 0.05);
            *pixel = [difference.max(0.0), 0.0, (-difference).max(0.0)];
        }

        // difference, average of the cache, position
        let mut biased = Vec::new();
        let mut blocks = 0;
        'blocks: for block in 0..(resolution / BLOCK) * (resolution / BLOCK) {
            let x = block % (resolution / BLOCK) * BLOCK;
            let y = block / (resolution / BLOCK) * BLOCK;
            let mut light = 0.0;
            let mut sum = 0.0;
            let mut sum_squares = 0.0;
            for v in y..y + BLOCK {
                for u in x..x + BLOCK {
                    let i = v * resolution + u;
                    if cache[i][1] <= 0.0 {
                        continue 'blocks;
                    }
                    let difference = paths[i][1] - cache[i][1];
                    light += cache[i][1] / COUNT;
                    sum += difference / COUNT;
                    sum_squares += difference * difference / COUNT;
                }
            }
            blocks += 1;
            let noise = ((sum_squares - sum * sum).max(0.0) / COUNT).sqrt();
            if sum.abs() > noise * 5.0 && sum.abs() > light * 0.01 {
                biased.push((sum, light, x, y));
            }
        }
        println!("RESULT {} of {blocks} blocks have a bias over 1%", biased.len());
        biased.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        for (difference, light, x, y) in biased.iter().take(16) {
            let percent = difference / light * 100.0;
            println!("RESULT {x} {y}: cache {light:.4} difference {difference:.4} ({percent:.1}%)");
        }
        save_png("temp/cache_bias.png", &image, resolution, 5.0);
    }

    const REFERENCE: &str = "temp/bench_reference.exr";
    const PROBES_REFERENCE: &str = "temp/bench_reference_probes.bin";

    fn probe_floats(probes: &[SHProbeL2]) -> Vec<f32> {
        let mut floats = Vec::with_capacity(probes.len() * 27);
        for p in probes {
            for band in [
                p.l0, p.l1_1, p.l10, p.l11, p.l2_2, p.l2_1, p.l20, p.l21, p.l22,
            ] {
                floats.extend(band.to_array());
            }
        }
        floats
    }

    /// Root mean square error, clamped so a few fireflies don't hide everything else
    fn error(values: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(values.len(), reference.len());
        let mut sum = 0.0;
        for i in 0..values.len() {
            let d = (values[i] - reference[i]).clamp(-1.0, 1.0) as f64;
            sum += d * d;
        }
        (sum / values.len() as f64).sqrt() as f32
    }

    fn average(values: &[f32]) -> f64 {
        values.iter().map(|&v| v as f64).sum::<f64>() / values.len() as f64
    }

    /// The timings are in the `Benchmarks` line. Compares with the result of bench_reference if there is one
    #[test]
    #[ignore]
    fn bench_bake() {
        for hardware_rt in [true, false] {
            println!("hardware_rt: {hardware_rt}");
            let baked = bench_scene(hardware_rt, 1).bake("bench");

            let probes = probe_floats(&baked.probes);
            let diffuse = baked.diffuse.as_flattened();
            println!(
                "average: lightmap {} probes {}",
                average(diffuse),
                average(&probes)
            );
            if !std::path::Path::new(REFERENCE).exists() {
                continue;
            }
            let reference = load_exr(REFERENCE);
            let mut probes_reference = Vec::new();
            for bytes in std::fs::read(PROBES_REFERENCE).unwrap().chunks_exact(4) {
                probes_reference.push(f32::from_le_bytes(bytes.try_into().unwrap()));
            }
            println!(
                "error: lightmap {} probes {}, reference average: lightmap {} probes {}",
                error(diffuse, reference.as_flattened()),
                error(&probes, &probes_reference),
                average(reference.as_flattened()),
                average(&probes_reference)
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_reference() {
        let baked = bench_scene(true, 32).bake("bench_reference");
        std::fs::copy("temp/bench_reference_hw/Lightmap-0_Diffuse.exr", REFERENCE).unwrap();
        let mut bytes = Vec::new();
        for value in probe_floats(&baked.probes) {
            bytes.extend(value.to_le_bytes());
        }
        std::fs::write(PROBES_REFERENCE, bytes).unwrap();
    }
}
