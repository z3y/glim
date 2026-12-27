//! Scene geometry as it's added by the embedding application.
//!
//! A mesh is copied once in local space and shared by all of its instances. The world space meshes
//! used for baking are built from them on the render thread.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
};

use glam::{Vec2, Vec3};

use crate::{
    Glim,
    bindings::{CoordinateSystem, setup_failed},
    mesh::Vertex,
};

/// Returned by `app_add_mesh` if the mesh can't be used
pub const INVALID_MESH: u32 = u32::MAX;

/// Pointers of missing attributes are null, at least one uv channel is required
#[repr(C)]
pub struct FfiMesh {
    pub positions: *const Vec3,
    pub normals: *const Vec3,
    pub uv0: *const Vec2,
    pub uv1: *const Vec2,
    /// triangles of all submeshes
    pub indices: *const u32,

    pub vertex_count: u32,
    pub index_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiInstance {
    /// from `app_add_mesh`
    pub mesh: u32,
    pub lightmap_group: u32,

    /// columns of the local to world matrices, the last one of `position_matrix` is the translation
    pub position_matrix: [Vec3; 4],
    pub normal_matrix: [Vec3; 3],

    /// replaces the lightmap uvs of the mesh if it's not null, one for each vertex
    pub lightmap_uvs: *const Vec2,
    pub lightmap_scale: Vec2,
    pub lightmap_offset: Vec2,

    /// Lightmap uvs that are used after the bake, only different for collapsed charts of the UV packer.
    /// `lightmap_uvs` or the ones from the mesh are used if it's null, with this scale and offset.
    pub output_uvs: *const Vec2,
    pub output_scale: Vec2,
    pub output_offset: Vec2,

    /// scales the emission of this mesh, on top of the global emissive multiplier
    pub emission_multiplier: f32,

    pub fix_seams: bool,
    pub no_shadows: bool,
    /// smooth surface shadow ray offset (Cycles shadow terminator geometry offset 0.1), off is 0
    pub shadow_terminator: bool,
}

/// Triangles of an instance that use the same material
#[repr(C)]
#[derive(Clone, Copy)]
pub struct InstanceMaterial {
    pub index_start: u32,
    pub index_count: u32,

    pub main_uv_scale: Vec2,
    pub main_uv_offset: Vec2,

    pub alpha_index: i32,
    pub cutoff: f32,
    /// multiplied with the alpha texture (material color alpha)
    pub alpha_intensity: f32,
    /// [0, 1] blend only, fraction of the covered part that transmits light tinted by the albedo
    pub transmission: f32,

    pub backface_gi: bool,
    pub emissive: bool,
    pub transparent: bool,
    pub alpha_wrap: bool,
    /// only used when `transparent` is set.
    /// true: real alpha blending, shadows are partial and bounce rays pass through with probability 1 - alpha.
    /// false: alpha test against `cutoff`.
    pub alpha_blend: bool,
}

/// Vectors of missing attributes are empty
struct SourceMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uv0: Vec<Vec2>,
    uv1: Vec<Vec2>,
    indices: Vec<u32>,
}

struct Instance {
    data: FfiInstance,
    /// copy of `FfiInstance::lightmap_uvs`, empty if it uses the ones from the mesh
    lightmap_uvs: Vec<Vec2>,
    /// copy of `FfiInstance::output_uvs`
    output_uvs: Vec<Vec2>,
    /// range in `Scene::materials`
    materials_start: usize,
    materials_count: usize,
}

impl Instance {
    fn has_output_uvs(&self) -> bool {
        !self.output_uvs.is_empty()
            || self.data.output_scale != self.data.lightmap_scale
            || self.data.output_offset != self.data.lightmap_offset
    }
}

#[derive(Default)]
pub struct Scene {
    meshes: Vec<SourceMesh>,
    instances: Vec<Instance>,
    materials: Vec<InstanceMaterial>,
}

// must match core.slang
const ALPHA_TEXTURE_NONE: u32 = 0xFFFF;
const ALPHA_WRAP_BIT: u32 = 1 << 16;
const ALPHA_BLEND_BIT: u32 = 1 << 17;

const UNUSED: u32 = u32::MAX;

unsafe fn copy_attribute<T: Copy>(data: *const T, count: usize) -> Vec<T> {
    if data.is_null() {
        return Vec::new();
    }
    unsafe { slice::from_raw_parts(data, count) }.to_vec()
}

/// Zero for very short vectors, same as Vector3.normalized
fn normalize(v: Vec3) -> Vec3 {
    let length = v.length();
    if length > 1e-5 {
        v / length
    } else {
        Vec3::ZERO
    }
}

fn transform_vector(matrix: &[Vec3; 3], v: Vec3) -> Vec3 {
    matrix[0] * v.x + matrix[1] * v.y + matrix[2] * v.z
}

fn transform_point(matrix: &[Vec3; 4], p: Vec3) -> Vec3 {
    matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z + matrix[3]
}

fn finite_or(value: f32, default: f32) -> f32 {
    if value.is_finite() { value } else { default }
}

/// Index in `Glim::meshes`
fn variant_index(instance: &FfiInstance, material: &InstanceMaterial) -> usize {
    let mut index = 0;
    if material.transparent {
        index += 1;
    }
    if instance.no_shadows {
        index += 2;
    }
    index
}

/// Data for every corner of a triangle, stored in the free zw of the main uvs.
/// See TriangleAlpha in core.slang and Surface::Get in mesh.slang
fn pack_material(instance: &FfiInstance, material: &InstanceMaterial) -> [[f32; 2]; 3] {
    let mut packed = ALPHA_TEXTURE_NONE;
    if material.alpha_index >= 0 {
        packed = material.alpha_index as u32 & 0xFFFF;
    }
    if material.alpha_wrap {
        packed |= ALPHA_WRAP_BIT;
    }
    if material.alpha_blend {
        packed |= ALPHA_BLEND_BIT;
    }

    let mut transmission = 0.0;
    if material.alpha_blend {
        transmission = finite_or(material.transmission, 0.0).clamp(0.0, 1.0);
    }

    [
        [f32::from_bits(packed), material.cutoff],
        [
            finite_or(material.alpha_intensity, 1.0).max(0.0),
            transmission,
        ],
        [finite_or(instance.emission_multiplier, 1.0).max(0.0), 0.0],
    ]
}

/// Creates the world space meshes from everything that was added and frees the source data
pub fn build_meshes(app: &mut Glim) {
    let scene = std::mem::take(&mut app.scene);
    let system = app.config.coordinate_system;

    // negating z flips the winding
    let corner_order = if system == CoordinateSystem::Unity { [0, 2, 1] } else { [0, 1, 2] };

    let mut index_counts = [0; crate::GEOMETRIES_VARIANTS];
    let mut vertex_counts = [0; crate::GEOMETRIES_VARIANTS];
    let mut max_vertex_count = 0;
    for instance in &scene.instances {
        let mesh = &scene.meshes[instance.data.mesh as usize];
        max_vertex_count = max_vertex_count.max(mesh.positions.len());

        for i in 0..instance.materials_count {
            let material = &scene.materials[instance.materials_start + i];
            let variant = variant_index(&instance.data, material);
            let index_count = material.index_count as usize;
            index_counts[variant] += index_count;
            // at most, submeshes usually use less
            vertex_counts[variant] += index_count.min(mesh.positions.len());
        }
    }
    let has_output_uvs = scene.instances.iter().any(|x| x.has_output_uvs());
    for i in 0..index_counts.len() {
        if has_output_uvs {
            app.meshes[i].output_uvs.reserve_exact(vertex_counts[i]);
        }
        app.meshes[i].indices.reserve_exact(index_counts[i]);
        app.meshes[i].main_uvs.reserve_exact(index_counts[i]);
        app.meshes[i].vertices.reserve_exact(vertex_counts[i]);
    }

    // source vertex to the vertex in the target mesh, reused for all instances
    let mut remap = vec![UNUSED; max_vertex_count];

    for instance in &scene.instances {
        if app.job.is_cancelled() {
            return;
        }

        let data = &instance.data;
        let mesh = &scene.meshes[data.mesh as usize];
        let resolution = app.groups[data.lightmap_group as usize].settings.width;

        // meshes always have one of the uv channels
        let main_uvs = if mesh.uv0.is_empty() {
            &mesh.uv1
        } else {
            &mesh.uv0
        };
        let lightmap_uvs = if !instance.lightmap_uvs.is_empty() {
            &instance.lightmap_uvs
        } else if !mesh.uv1.is_empty() {
            &mesh.uv1
        } else {
            &mesh.uv0
        };

        let output_uvs = if !instance.output_uvs.is_empty() {
            &instance.output_uvs
        } else {
            lightmap_uvs
        };

        let matrix = &data.position_matrix;
        let determinant = matrix[0].dot(matrix[1].cross(matrix[2]));

        for i in 0..instance.materials_count {
            let material = &scene.materials[instance.materials_start + i];
            let target = &mut app.meshes[variant_index(data, material)];
            let packed_material = pack_material(data, material);

            let mut flags = 0;
            if material.backface_gi {
                flags |= Vertex::BACKFACE_GI_BIT;
            }
            // a zero multiplier removes the mesh from the light tree and emission lookups entirely
            if material.emissive && data.emission_multiplier > 0.0 {
                flags |= Vertex::EMISSIVE_BIT;
            }
            if data.fix_seams && !app.config.is_preview {
                flags |= Vertex::FIX_SEAMS_BIT;
            }
            if data.shadow_terminator {
                flags |= Vertex::SHADOW_TERMINATOR_BIT;
            }

            // vertices store material flags, they can't be shared between materials
            remap[..mesh.positions.len()].fill(UNUSED);

            let start = material.index_start as usize;
            let end = start + material.index_count as usize;

            for triangle in mesh.indices[start..end].chunks_exact(3) {
                let mut source = [triangle[0], triangle[1], triangle[2]];
                if determinant < 0.0 {
                    source.swap(0, 1);
                }

                for vertex in source {
                    let vertex = vertex as usize;
                    if remap[vertex] != UNUSED {
                        continue;
                    }
                    remap[vertex] = target.vertices.len() as u32;

                    let mut position = transform_point(matrix, mesh.positions[vertex]);
                    system.transform(&mut position);

                    let mut normal =
                        normalize(transform_vector(&data.normal_matrix, mesh.normals[vertex]));
                    system.transform(&mut normal);

                    let uv = lightmap_uvs[vertex] * data.lightmap_scale + data.lightmap_offset;

                    target.vertices.push(Vertex::new(
                        position,
                        normal,
                        uv,
                        data.lightmap_group,
                        resolution,
                        flags,
                    ));
                    if has_output_uvs {
                        target
                            .output_uvs
                            .push(output_uvs[vertex] * data.output_scale + data.output_offset);
                    }
                }

                for corner in 0..3 {
                    let vertex = source[corner_order[corner]] as usize;
                    let uv = main_uvs[vertex] * material.main_uv_scale + material.main_uv_offset;
                    let [z, w] = packed_material[corner];

                    target.indices.push(remap[vertex]);
                    target.main_uvs.push([uv.x, uv.y, z, w]);
                }
            }
        }
    }
}

/// Copies the mesh and returns its id for `app_add_instance`, `INVALID_MESH` if it can't be used
#[unsafe(no_mangle)]
pub extern "C" fn app_add_mesh(app: *mut Glim, mesh: FfiMesh) -> u32 {
    if app.is_null() {
        return INVALID_MESH;
    }
    let app = unsafe { &mut *app };

    if mesh.positions.is_null() || mesh.normals.is_null() || mesh.indices.is_null() {
        return INVALID_MESH;
    }
    if mesh.uv0.is_null() && mesh.uv1.is_null() {
        return INVALID_MESH;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        let vertex_count = mesh.vertex_count as usize;
        let index_count = mesh.index_count as usize;

        let indices = unsafe { slice::from_raw_parts(mesh.indices, index_count) };
        for &index in indices {
            if index >= mesh.vertex_count {
                return INVALID_MESH;
            }
        }

        let source = unsafe {
            SourceMesh {
                positions: copy_attribute(mesh.positions, vertex_count),
                normals: copy_attribute(mesh.normals, vertex_count),
                uv0: copy_attribute(mesh.uv0, vertex_count),
                uv1: copy_attribute(mesh.uv1, vertex_count),
                indices: indices.to_vec(),
            }
        };

        app.scene.meshes.push(source);
        app.scene.meshes.len() as u32 - 1
    }));

    match result {
        Ok(id) => id,
        Err(err) => {
            setup_failed(app, err);
            INVALID_MESH
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn app_add_instance(
    app: *mut Glim,
    instance: FfiInstance,
    materials: *const InstanceMaterial,
    materials_count: u32,
) {
    if app.is_null() || materials.is_null() || materials_count == 0 {
        return;
    }
    let app = unsafe { &mut *app };

    let result = catch_unwind(AssertUnwindSafe(|| {
        let materials = unsafe { slice::from_raw_parts(materials, materials_count as usize) };
        let scene = &mut app.scene;

        assert!(
            (instance.mesh as usize) < scene.meshes.len(),
            "instance of an unknown mesh"
        );
        let mesh = &scene.meshes[instance.mesh as usize];

        for material in materials {
            let end = material.index_start as usize + material.index_count as usize;
            assert!(
                end <= mesh.indices.len() && material.index_count % 3 == 0,
                "invalid index range"
            );
        }

        let lightmap_uvs = unsafe { copy_attribute(instance.lightmap_uvs, mesh.positions.len()) };
        let output_uvs = unsafe { copy_attribute(instance.output_uvs, mesh.positions.len()) };

        scene.instances.push(Instance {
            data: instance,
            lightmap_uvs,
            output_uvs,
            materials_start: scene.materials.len(),
            materials_count: materials.len(),
        });
        scene.materials.extend_from_slice(materials);
    }));

    if let Err(err) = result {
        setup_failed(app, err);
    }
}
