//! Expands meshes for conservative rasterization of the meta pass, see ConservativeMeshCache.cs
//!
//! Every triangle is replaced by its footprint in lightmap texels, the convex hull of its vertices ± half a texel.
//! Attributes are extrapolated with the barycentric coordinates of the hull vertices.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

use glam::Vec2;
use rayon::prelude::*;

/// A triangle and a square have 7 sides combined, one more for float precision
const MAX_VERTICES: usize = 8;
const MAX_INDICES: usize = (MAX_VERTICES - 2) * 3;

/// Every triangle has a fixed amount of output vertices, the unused ones are zero
type Expanded<const N: usize> = [[f32; N]; MAX_VERTICES];

/// Mirrored in ConservativeMeshCache.cs. Pointers of missing attributes are null.
#[repr(C)]
pub struct ConservativeMesh {
    indices: *const [i32; 3],
    lightmap_uv: *const [f32; 2],
    positions: *const [f32; 3],
    normals: *const [f32; 3],
    tangents: *const [f32; 4],
    colors: *const [f32; 4],
    /// all vertices of the first channel, then all of the second...
    uvs: *const [f32; 4],

    out_indices: *mut [i32; MAX_INDICES],
    out_positions: *mut Expanded<3>,
    out_normals: *mut Expanded<3>,
    out_tangents: *mut Expanded<4>,
    out_colors: *mut Expanded<4>,
    out_uvs: *mut Expanded<4>,

    vertex_count: u32,
    triangle_count: u32,
    uv_channel_count: u32,
    /// lightmap uv to texels
    scale: [f32; 2],
}

// triangles only write to their own part of the output
unsafe impl Sync for ConservativeMesh {}

/// Andrew's monotone chain. Returns the counter-clockwise hull and its vertex count.
fn convex_hull(mut points: [Vec2; 12]) -> ([Vec2; 24], usize) {
    // insertion sort, also has to finish with NaN
    for i in 1..points.len() {
        let p = points[i];
        let mut j = i;
        while j > 0 && (points[j - 1].x > p.x || (points[j - 1].x == p.x && points[j - 1].y > p.y))
        {
            points[j] = points[j - 1];
            j -= 1;
        }
        points[j] = p;
    }

    let mut hull = [Vec2::ZERO; 24];
    let mut count = 0;
    let mut add = |p: Vec2, min_count: usize| {
        while count >= min_count
            && (hull[count - 1] - hull[count - 2]).perp_dot(p - hull[count - 2]) <= 0.0
        {
            count -= 1;
        }
        hull[count] = p;
        count += 1;
        count
    };

    let mut lower = 0;
    for &p in &points {
        lower = add(p, 2);
    }
    for &p in points.iter().rev().skip(1) {
        add(p, lower + 1);
    }

    // the first point is repeated at the end
    (hull, count - 1)
}

/// Barycentric coordinates of the footprint vertices, with the same winding as the triangle.
/// None if the triangle is degenerate.
fn footprint([p0, p1, p2]: [Vec2; 3]) -> Option<(Expanded<3>, usize)> {
    let area = (p1 - p0).perp_dot(p2 - p0);
    if area.abs() < 1e-8 {
        return None;
    }
    let inverse_area = 1.0 / area;

    let mut corners = [Vec2::ZERO; 12];
    for (corners, p) in corners.chunks_exact_mut(4).zip([p0, p1, p2]) {
        corners[0] = p + Vec2::new(-0.5, -0.5);
        corners[1] = p + Vec2::new(0.5, -0.5);
        corners[2] = p + Vec2::new(-0.5, 0.5);
        corners[3] = p + Vec2::new(0.5, 0.5);
    }

    let (mut hull, count) = convex_hull(corners);
    if count < 3 {
        return None;
    }
    let count = count.min(MAX_VERTICES);
    if area < 0.0 {
        hull[..count].reverse();
    }

    let mut weights = [[0.0; 3]; MAX_VERTICES];
    for (w, &q) in weights.iter_mut().zip(&hull[..count]) {
        let w1 = (q - p0).perp_dot(p2 - p0) * inverse_area;
        let w2 = (p1 - p0).perp_dot(q - p0) * inverse_area;
        *w = [1.0 - w1 - w2, w1, w2];
    }
    Some((weights, count))
}

fn extrapolate<const N: usize>([a, b, c]: [[f32; N]; 3], weights: &[[f32; 3]]) -> Expanded<N> {
    let mut out = [[0.0; N]; MAX_VERTICES];
    for (out, w) in out.iter_mut().zip(weights) {
        for i in 0..N {
            out[i] = a[i] * w[0] + b[i] * w[1] + c[i] * w[2];
        }
    }
    out
}

fn normalize_or([x, y, z]: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length_squared = x * x + y * y + z * z;
    if length_squared > f32::MIN_POSITIVE {
        let scale = 1.0 / length_squared.sqrt();
        [x * scale, y * scale, z * scale]
    } else {
        fallback
    }
}

fn extrapolate_normals(normals: [[f32; 3]; 3], weights: &[[f32; 3]]) -> Expanded<3> {
    let mut out = extrapolate(normals, weights);
    for n in &mut out[..weights.len()] {
        *n = normalize_or(*n, normals[0]);
    }
    out
}

fn extrapolate_tangents(tangents: [[f32; 4]; 3], weights: &[[f32; 3]]) -> Expanded<4> {
    let [fx, fy, fz, sign] = tangents[0];
    let mut out = extrapolate(tangents, weights);
    for t in &mut out[..weights.len()] {
        let [x, y, z] = normalize_or([t[0], t[1], t[2]], [fx, fy, fz]);
        *t = [x, y, z, sign];
    }
    out
}

impl ConservativeMesh {
    /// Writes the whole output of the triangle, so the memory doesn't have to be initialized
    unsafe fn expand_triangle(&self, triangle: usize) {
        let vertex_count = self.vertex_count as usize;
        let indices = unsafe { *self.indices.add(triangle) }.map(|i| i as u32 as usize);

        let expanded = if indices.iter().all(|&i| i < vertex_count) {
            let scale = Vec2::from_array(self.scale);
            footprint(
                indices.map(|i| Vec2::from_array(unsafe { *self.lightmap_uv.add(i) }) * scale),
            )
        } else {
            None
        };
        let (weights, count) = expanded.unwrap_or_default();
        let weights = &weights[..count];

        // indices that aren't used make degenerate triangles
        let first = (triangle * MAX_VERTICES) as i32;
        let mut out_indices = [first; MAX_INDICES];
        for (k, out) in (1..count as i32 - 1).zip(out_indices.chunks_exact_mut(3)) {
            out[1] = first + k;
            out[2] = first + k + 1;
        }

        let source = expanded.map(|_| indices);
        unsafe {
            self.out_indices.add(triangle).write(out_indices);

            write(self.positions, source, self.out_positions, triangle, |v| {
                extrapolate(v, weights)
            });
            write(self.normals, source, self.out_normals, triangle, |v| {
                extrapolate_normals(v, weights)
            });
            write(self.tangents, source, self.out_tangents, triangle, |v| {
                extrapolate_tangents(v, weights)
            });
            write(self.colors, source, self.out_colors, triangle, |v| {
                extrapolate(v, weights)
            });
            for channel in 0..self.uv_channel_count as usize {
                let uvs = self.uvs.add(channel * vertex_count);
                let out = channel * self.triangle_count as usize + triangle;
                write(uvs, source, self.out_uvs, out, |v| extrapolate(v, weights));
            }
        }
    }
}

/// Writes zeros without source vertices, nothing if the mesh doesn't have the attribute
unsafe fn write<const N: usize>(
    values: *const [f32; N],
    source: Option<[usize; 3]>,
    out: *mut Expanded<N>,
    out_index: usize,
    expand: impl FnOnce([[f32; N]; 3]) -> Expanded<N>,
) {
    if values.is_null() {
        return;
    }
    let expanded = match source {
        Some(indices) => expand(indices.map(|i| unsafe { *values.add(i) })),
        None => [[0.0; N]; MAX_VERTICES],
    };
    unsafe { out.add(out_index).write(expanded) };
}

/// Expands all meshes in parallel and blocks until they are done.
/// Triangles with indices out of range are skipped like degenerate ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn conservative_meshes_expand(
    meshes: *const ConservativeMesh,
    mesh_count: u32,
) -> bool {
    if mesh_count == 0 {
        return true;
    }
    let meshes = unsafe { slice::from_raw_parts(meshes, mesh_count as usize) };

    catch_unwind(AssertUnwindSafe(|| {
        meshes.par_iter().for_each(|mesh| {
            (0..mesh.triangle_count as usize)
                .into_par_iter()
                .with_min_len(64)
                .for_each(|triangle| unsafe { mesh.expand_triangle(triangle) });
        });
    }))
    .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    fn signed_area(points: &[Vec2]) -> f32 {
        let next = points.iter().cycle().skip(1);
        points
            .iter()
            .zip(next)
            .map(|(a, b)| a.perp_dot(*b))
            .sum::<f32>()
            * 0.5
    }

    fn footprint_points(triangle: [Vec2; 3]) -> Vec<Vec2> {
        let (weights, count) = footprint(triangle).unwrap();
        let [a, b, c] = triangle;
        weights[..count]
            .iter()
            .map(|w| a * w[0] + b * w[1] + c * w[2])
            .collect()
    }

    #[test]
    fn conservative_mesh_footprint() {
        let triangles = [
            // 7 sides, no edge is axis aligned
            ([[0.0, 0.0], [5.0, 1.0], [2.0, 4.0]], 7),
            // two edges are the same as the sides of the texel
            ([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]], 5),
            // much smaller than a texel
            ([[0.0, 0.0], [0.05, 0.01], [0.02, 0.04]], 7),
        ];
        for (triangle, sides) in triangles {
            let [a, b, c] = triangle.map(Vec2::from_array);
            // area of the triangle, the texel, and the triangle swept along the texel
            let size = a.max(b).max(c) - a.min(b).min(c);
            let expected = signed_area(&[a, b, c]) + 1.0 + size.x + size.y;

            let points = footprint_points([a, b, c]);
            assert_eq!(points.len(), sides);
            assert!((signed_area(&points) - expected).abs() < 1e-3);

            // same winding as the source
            let points = footprint_points([a, c, b]);
            assert_eq!(points.len(), sides);
            assert!((signed_area(&points) + expected).abs() < 1e-3);
        }
    }

    #[test]
    fn conservative_mesh_degenerate() {
        assert!(footprint([Vec2::ONE; 3]).is_none());
        assert!(footprint([Vec2::ZERO, Vec2::ONE, Vec2::ONE * 2.0]).is_none());
        // only has to finish
        footprint([Vec2::NAN, Vec2::ZERO, Vec2::ONE]);
        footprint([Vec2::INFINITY, Vec2::ZERO, Vec2::ONE]);
        footprint([Vec2::ZERO, Vec2::splat(1e30), Vec2::new(-1e30, 0.0)]);
    }

    #[test]
    fn conservative_mesh_normalize() {
        assert_eq!(normalize_or([0.0; 3], [0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(
            normalize_or([f32::NAN; 3], [1.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0]
        );
        assert_eq!(normalize_or([0.0, 0.0, 4.0], [1.0; 3]), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn conservative_mesh_expand() {
        let indices = [[0, 1, 2], [0, 0, 1], [0, 1, 3], [0, -1, 2], [0, 2, 1]];
        let lightmap_uv = [[0.0, 0.0], [0.5, 0.0], [0.0, 0.25]];
        // linear in the lightmap uv
        let positions = lightmap_uv.map(|[u, v]| [u, v, 1.0 + u + v]);
        let tangents = [
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let uvs = [
            lightmap_uv.map(|[u, v]| [u, v, 0.0, 1.0]),
            lightmap_uv.map(|[u, v]| [v, u, 2.0, 3.0]),
        ];

        let mut out_indices = [[-1; MAX_INDICES]; 5];
        let mut out_positions = [[[f32::NAN; 3]; MAX_VERTICES]; 5];
        let mut out_tangents = [[[f32::NAN; 4]; MAX_VERTICES]; 5];
        let mut out_uvs = [[[[f32::NAN; 4]; MAX_VERTICES]; 5]; 2];

        let mesh = ConservativeMesh {
            indices: indices.as_ptr(),
            lightmap_uv: lightmap_uv.as_ptr(),
            positions: positions.as_ptr(),
            normals: null(),
            tangents: tangents.as_ptr(),
            colors: null(),
            uvs: uvs.as_ptr().cast(),
            out_indices: out_indices.as_mut_ptr(),
            out_positions: out_positions.as_mut_ptr(),
            out_normals: null_mut(),
            out_tangents: out_tangents.as_mut_ptr(),
            out_colors: null_mut(),
            out_uvs: out_uvs.as_mut_ptr().cast(),
            vertex_count: 3,
            triangle_count: 5,
            uv_channel_count: 2,
            scale: [16.0, 32.0],
        };
        assert!(unsafe { conservative_meshes_expand(&mesh, 1) });

        for triangle in [0, 4] {
            let first = triangle as i32 * 8;
            let expected = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            assert_eq!(out_indices[triangle], expected.map(|i| i + first));

            for vertex in 0..5 {
                let [x, y, z] = out_positions[triangle][vertex];
                assert!((z - (1.0 + x + y)).abs() < 1e-5);
                for (value, expected) in [
                    (out_uvs[0][triangle][vertex], [x, y, 0.0, 1.0]),
                    (out_uvs[1][triangle][vertex], [y, x, 2.0, 3.0]),
                ] {
                    for i in 0..4 {
                        assert!((value[i] - expected[i]).abs() < 1e-5);
                    }
                }

                let [x, y, z, w] = out_tangents[triangle][vertex];
                assert!((Vec2::new(x, y).length_squared() + z * z - 1.0).abs() < 1e-5);
                assert_eq!(w, -1.0);
            }
            assert_eq!(out_positions[triangle][5..], [[0.0; 3]; 3]);

            let min = |i: usize| {
                out_positions[triangle]
                    .iter()
                    .map(|p| p[i])
                    .fold(0.0, f32::min)
            };
            assert_eq!([min(0), min(1)], [-0.5 / 16.0, -0.5 / 32.0]);
        }

        // degenerate and out of range
        for triangle in [1, 2, 3] {
            assert_eq!(out_indices[triangle], [triangle as i32 * 8; MAX_INDICES]);
            assert_eq!(out_positions[triangle], [[0.0; 3]; MAX_VERTICES]);
            assert_eq!(out_tangents[triangle], [[0.0; 4]; MAX_VERTICES]);
            assert_eq!(out_uvs[1][triangle], [[0.0; 4]; MAX_VERTICES]);
        }
    }
}
