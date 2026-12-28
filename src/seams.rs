// Mostly adapted from https://gist.github.com/ssylvan/18fb6875824c14aa2b8c
// The MIT License (MIT)
// Copyright © 2023 Sebastian Sylvan
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use crate::bindings::Log;
use crate::mesh::Mesh;
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone)]
struct Edge {
    a: u32,
    b: u32,
}

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        (self.a == other.a && self.b == other.b) || (self.a == other.b && self.b == other.a)
    }
}

impl Eq for Edge {}

impl Hash for Edge {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (a, b) = if self.a < self.b {
            (self.a, self.b)
        } else {
            (self.b, self.a)
        };

        a.hash(state);
        b.hash(state);
    }
}

impl Edge {
    #[inline]
    fn new(a: u32, b: u32) -> Self {
        Self { a, b }
    }
}

#[derive(Debug, Clone)]
pub struct Seam {
    edge0_uv0: Vec2,
    edge1_uv0: Vec2,
    edge0_uv1: Vec2,
    edge1_uv1: Vec2,
    group: u32,
}

/// Relative difference across the seam where the constraint starts fading out.
const CONTRAST_FADE_START: f32 = 0.5;
/// Relative difference across the seam where the constraint is fully disabled.
const CONTRAST_FADE_END: f32 = 0.8;

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn vec3_eq_approx(a: Vec3, b: Vec3) -> bool {
    const EPS: f32 = 0.001;
    (a - b).length_squared() < EPS * EPS
}

#[inline]
fn vec2_eq_approx(a: Vec2, b: Vec2) -> bool {
    const EPS: f32 = 0.001;
    (a - b).length_squared() < EPS * EPS
}

/// Compare decoded normals. Around -Z almost equal normals can be in opposite corners of the
/// octahedral map.
#[inline]
fn normals_eq_approx(a: Vec3, b: Vec3) -> bool {
    const EPS: f32 = 0.002;
    (a - b).length_squared() < EPS * EPS
}

pub fn find_seams(mesh: &Mesh) -> Vec<Seam> {
    let start_time = std::time::Instant::now();

    let verts = &mesh.vertices;

    // Collapsed charts have no margin. The uvs for baking are at the edges of the texel, filtering there
    // would change the charts next to it.
    let uv = |vertex: u32| -> Vec2 {
        match mesh.output_uvs.get(vertex as usize) {
            Some(uv) => *uv,
            None => verts[vertex as usize].uv,
        }
    };

    // same position and normal, but not connected in the lightmap
    let is_split = |a: u32, b: u32| -> bool {
        let is_same_uv = vec2_eq_approx(uv(a), uv(b));
        let (a, b) = (&verts[a as usize], &verts[b as usize]);
        vec3_eq_approx(a.position, b.position)
            && !is_same_uv
            && normals_eq_approx(a.decode_normal(), b.decode_normal())
    };

    // 1 if the edges are split, 2 if they are split and have opposite directions
    let is_seam = |e0: &Edge, e1: &Edge| -> u8 {
        let (v0, v1) = (&verts[e0.a as usize], &verts[e1.a as usize]);
        if v0.group() != v1.group() || !v1.fix_seams() {
            return 0;
        }

        if is_split(e0.a, e1.a) && is_split(e0.b, e1.b) {
            return 1;
        }
        if is_split(e0.a, e1.b) && is_split(e0.b, e1.a) {
            return 2;
        }
        0
    };

    let mut edges = HashSet::new();

    let indices = &mesh.indices;

    let mut i = 0;
    while i + 2 < indices.len() {
        let i0 = indices[i + 0];
        let i1 = indices[i + 1];
        let i2 = indices[i + 2];

        if verts[i0 as usize].fix_seams() {
            edges.insert(Edge::new(i0, i1));
            edges.insert(Edge::new(i1, i2));
            edges.insert(Edge::new(i2, i0));
        }

        i += 3;
    }

    // Canonicalise up front so `a` is a stable endpoint to hash on.
    let edges: Vec<Edge> = edges
        .into_iter()
        .map(|e| if e.a > e.b { Edge::new(e.b, e.a) } else { e })
        .collect();

    let reference_dir = Vec2::new(1.0, 1.0).normalize_or_zero();

    // A seam requires both endpoints to be position-coincident within EPS, so only edges
    // with an endpoint near e0.a can ever match. Bucket edges by quantised endpoint
    // position and test just those, turning the old all-pairs scan into O(E) expected.
    // Cell size is EPS, so two positions within EPS are never more than one cell apart on
    // any axis and the 3x3x3 neighbourhood is an exact superset of the candidates.
    const CELL: f32 = 0.001;

    let cell_of = |p: Vec3| -> (i32, i32, i32) {
        (
            (p.x / CELL).floor() as i32,
            (p.y / CELL).floor() as i32,
            (p.z / CELL).floor() as i32,
        )
    };

    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (index, edge) in edges.iter().enumerate() {
        // Index both endpoints: a reversed-orientation match (is_seam == 2) pairs e1.b with e0.a.
        for vertex in [edge.a, edge.b] {
            let v = verts[vertex as usize];
            grid.entry(cell_of(v.position))
                .or_default()
                .push(index as u32);
        }
    }

    let build_seam = |e0: &Edge, e1: &Edge| -> Seam {
        let ve0a = verts[e0.a as usize];
        let ve0b = verts[e0.b as usize];
        let mut edge0_uv0 = uv(e0.a);
        let mut edge0_uv1 = uv(e0.b);
        let edge0_p0 = ve0a.position;
        let edge0_p1 = ve0b.position;

        let ve1a = verts[e1.a as usize];
        let ve1b = verts[e1.b as usize];
        let mut edge1_uv0 = uv(e1.a);
        let mut edge1_uv1 = uv(e1.b);
        let edge1_p0 = ve1a.position;
        let edge1_p1 = ve1b.position;

        let seam_dir = (edge0_uv0 - edge1_uv0).normalize_or_zero();
        if seam_dir.dot(reference_dir) < 0.0 {
            std::mem::swap(&mut edge0_uv0, &mut edge1_uv0);
            std::mem::swap(&mut edge0_uv1, &mut edge1_uv1);
        }

        debug_assert!(vec3_eq_approx(edge0_p0, edge1_p0));
        debug_assert!(vec3_eq_approx(edge0_p1, edge1_p1));

        // both seams should be confirmed above to be part of the same group already
        let group = ve0a.group();

        Seam {
            edge0_uv0,
            edge0_uv1,
            edge1_uv0,
            edge1_uv1,
            group,
        }
    };

    let seams: Vec<Seam> = (0..edges.len())
        .into_par_iter()
        .map(|i| {
            let e0 = &edges[i];
            let ve0a = verts[e0.a as usize];
            let (cx, cy, cz) = cell_of(ve0a.position);

            let mut candidates = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            // j > i keeps each unordered pair tested once, as the old scan did.
                            candidates.extend(bucket.iter().copied().filter(|&j| j as usize > i));
                        }
                    }
                }
            }
            // An edge is filed under both endpoints, so it can appear twice per neighbourhood.
            candidates.sort_unstable();
            candidates.dedup();

            let mut local = Vec::new();
            for j in candidates {
                let mut e1 = edges[j as usize].clone();

                let seam = is_seam(e0, &e1);
                if seam != 0 {
                    if seam == 2 {
                        std::mem::swap(&mut e1.a, &mut e1.b);
                    }
                    local.push(build_seam(e0, &e1));
                }
            }
            local
        })
        .flatten()
        .collect();

    let now = std::time::Instant::now();

    let elapsed = now.duration_since(start_time).as_secs_f32();

    Log::msg(&format!(
        "Found {} Seams out of {} Edges in {}s",
        seams.len(),
        edges.len(),
        elapsed
    ));

    seams
}

/// Bilinear taps on both sides of a seam. The weights of the second side are negative, so the
/// two sides match when the weighted sum of the pixels is zero.
struct Constraint {
    pixels: [u32; 8],
    weights: [f32; 8],
}

pub fn fix_seams(
    pixels: &mut [Vec4],
    width: u32,
    height: u32,
    seams: &[Seam],
    debug: bool,
    group: u32,
    channels: usize,
) {
    debug_assert!(channels == 3 || channels == 4);

    let sample_scale = (width * height).isqrt() as f32 * 1.5;

    let edge_constraint_weight = 5.0;
    let tolerance = 0.001;
    let iterations = 100;

    let size = Vec2::new(width as f32, height as f32);

    // Pixels next to a seam and their index in the solver
    let mut pixel_lookup: HashMap<u32, u32> = HashMap::new();
    let mut solver_pixels: Vec<u32> = Vec::new();
    let mut constraints: Vec<Constraint> = Vec::new();

    // Per pixel [min, max] of the original colors it is tied to through a constraint. The
    // unconstrained least squares solve can overshoot (ringing, negative values) when the two
    // sides differ a lot, which shows up as dark/odd blotches; clamping to this range stops it.
    let mut range_min: Vec<Vec4> = Vec::new();
    let mut range_max: Vec<Vec4> = Vec::new();

    let mut samples_count = 0;

    for seam in seams {
        if seam.group != group {
            continue;
        }

        // Use the longer side so a side with higher texel density isn't undersampled.
        let length = f32::max(
            seam.edge0_uv0.distance(seam.edge0_uv1),
            seam.edge1_uv0.distance(seam.edge1_uv1),
        );
        let samples = u32::max(3, (length * sample_scale).ceil() as u32);
        samples_count += samples;

        for i in 0..samples {
            let t = i as f32 / (samples - 1) as f32;

            let uv_a = seam.edge0_uv0.lerp(seam.edge0_uv1, t);
            let uv_b = seam.edge1_uv0.lerp(seam.edge1_uv1, t);
            let (taps_a, weights_a) = bilinear_taps(uv_a * size - 0.5, width, height);
            let (taps_b, weights_b) = bilinear_taps(uv_b * size - 0.5, width, height);

            if debug {
                for k in 0..4 {
                    let w = pixels[taps_a[k] as usize].w;
                    pixels[taps_a[k] as usize] = Vec4::new(1.0, 0.0, 0.0, w);
                    let w = pixels[taps_b[k] as usize].w;
                    pixels[taps_b[k] as usize] = Vec4::new(0.0, 1.0, 0.0, w);
                }
                continue;
            }

            let mut color_a = Vec4::ZERO;
            let mut color_b = Vec4::ZERO;
            let mut lo = Vec4::MAX;
            let mut hi = Vec4::MIN;
            for k in 0..4 {
                let a = pixels[taps_a[k] as usize];
                let b = pixels[taps_b[k] as usize];
                color_a += a * weights_a[k];
                color_b += b * weights_b[k];
                // in the center of a texel the others aren't read, they can be from a different chart
                if weights_a[k] > 0.0 {
                    lo = lo.min(a);
                    hi = hi.max(a);
                }
                if weights_b[k] > 0.0 {
                    lo = lo.min(b);
                    hi = hi.max(b);
                }
            }

            // Contrast across the seam at this sample: relative difference of the bilinear values.
            // Large differences are usually real lighting (e.g. a shadow edge lying on the seam),
            // so fade the constraint out instead of forcing both sides to meet.
            let mut contrast = 0.0f32;
            for c in 0..channels {
                let denom = f32::max(color_a[c].abs(), color_b[c].abs()).max(1e-4);
                contrast = contrast.max((color_a[c] - color_b[c]).abs() / denom);
            }

            let fade = 1.0 - smoothstep(CONTRAST_FADE_START, CONTRAST_FADE_END, contrast);
            if fade <= 0.0 {
                continue;
            }

            let mut constraint = Constraint {
                pixels: [0; 8],
                weights: [0.0; 8],
            };
            for k in 0..8 {
                let (tap, weight) = if k < 4 {
                    (taps_a[k], weights_a[k])
                } else {
                    (taps_b[k - 4], -weights_b[k - 4])
                };

                let index = *pixel_lookup.entry(tap).or_insert_with(|| {
                    solver_pixels.push(tap);
                    range_min.push(pixels[tap as usize]);
                    range_max.push(pixels[tap as usize]);
                    solver_pixels.len() as u32 - 1
                });

                constraint.pixels[k] = index;
                constraint.weights[k] = weight * edge_constraint_weight * fade;

                let i = index as usize;
                range_min[i] = range_min[i].min(lo);
                range_max[i] = range_max[i].max(hi);
            }
            constraints.push(constraint);
        }
    }

    Log::msg(&format!(
        "Seams: using {} of {} samples, the rest has too much contrast",
        constraints.len(),
        samples_count
    ));

    if constraints.is_empty() {
        return;
    }

    let solutions: Vec<Vec<f32>> = (0..channels)
        .into_par_iter()
        .map(|c| {
            let mut colors = Vec::with_capacity(solver_pixels.len());
            for &pixel in &solver_pixels {
                colors.push(pixels[pixel as usize][c]);
            }
            conjugate_gradient(&constraints, colors, iterations, tolerance)
        })
        .collect();

    for (i, &pixel) in solver_pixels.iter().enumerate() {
        for c in 0..channels {
            pixels[pixel as usize][c] = solutions[c][i].clamp(range_min[i][c], range_max[i][c]);
        }
    }
}

/// Pixel indices of the 4 bilinear taps (clamped to the image, never wrapped) plus their weights.
fn bilinear_taps(sample: Vec2, width: u32, height: u32) -> ([u32; 4], [f32; 4]) {
    let base = sample.floor();
    let f = sample - base;
    let x0 = (base.x as i32).clamp(0, width as i32 - 1) as u32;
    let y0 = (base.y as i32).clamp(0, height as i32 - 1) as u32;
    let x1 = (base.x as i32 + 1).clamp(0, width as i32 - 1) as u32;
    let y1 = (base.y as i32 + 1).clamp(0, height as i32 - 1) as u32;

    let taps = [
        y0 * width + x0,
        y0 * width + x1,
        y1 * width + x1,
        y1 * width + x0,
    ];
    let weights = [
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        f.x * f.y,
        (1.0 - f.x) * f.y,
    ];
    (taps, weights)
}

/// Least squares solve that keeps the pixels close to `colors` while satisfying the constraints.
/// With the constraints as rows of J, it solves (J^T * J + I) * x = colors
fn conjugate_gradient(
    constraints: &[Constraint],
    colors: Vec<f32>,
    iterations: usize,
    tolerance: f32,
) -> Vec<f32> {
    let n = colors.len();

    let mut x = colors;
    let mut ap = vec![0.0; n];

    // colors - (J^T * J + I) * x is just -(J^T * J) * x, because x starts as colors
    let mut r = vec![0.0; n];
    add_constraints(&mut r, constraints, &x, -1.0);

    let mut p = r.clone();
    let mut rsq = dot(&r, &r);
    if rsq == 0.0 {
        return x;
    }

    for _ in 0..iterations {
        ap.copy_from_slice(&p);
        add_constraints(&mut ap, constraints, &p, 1.0);

        let denom = dot(&p, &ap);
        if denom.abs() < 1e-20 {
            break;
        }
        let alpha = rsq / denom;

        for i in 0..n {
            x[i] += p[i] * alpha;
            r[i] -= ap[i] * alpha;
        }

        let rsq_new = dot(&r, &r);
        if rsq_new < tolerance * tolerance * n as f32 {
            break;
        }

        let beta = rsq_new / rsq;
        for i in 0..n {
            p[i] = p[i] * beta + r[i];
        }
        rsq = rsq_new;
    }

    x
}

/// out += J^T * J * x * scale
fn add_constraints(out: &mut [f32], constraints: &[Constraint], x: &[f32], scale: f32) {
    for constraint in constraints {
        let mut sum = 0.0;
        for k in 0..8 {
            sum += x[constraint.pixels[k] as usize] * constraint.weights[k];
        }
        sum *= scale;
        for k in 0..8 {
            out[constraint.pixels[k] as usize] += sum * constraint.weights[k];
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Vertex;

    /// Two triangles sharing an edge that is split in the lightmap, facing every direction.
    /// Their normals only differ by the rounding error of a rotated mesh.
    #[test]
    fn seams_found_for_every_normal() {
        const NOISE: f32 = 1e-7;

        for normal in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE.normalize()] {
            for normal in [normal, -normal] {
                let vertex = |x: f32, y: f32, u: f32, noise: f32| -> Vertex {
                    let tangent = normal.any_orthonormal_vector();
                    let position = tangent * x + normal.cross(tangent) * y;
                    let normal = (normal + Vec3::splat(noise)).normalize();
                    let flags = Vertex::FIX_SEAMS_BIT;
                    Vertex::new(position, normal, Vec2::new(u, y * 0.4), 0, 64, flags)
                };

                let mesh = Mesh {
                    vertices: vec![
                        vertex(0.0, 0.0, 0.0, NOISE),
                        vertex(1.0, 0.0, 0.4, NOISE),
                        vertex(1.0, 1.0, 0.4, NOISE),
                        vertex(1.0, 0.0, 0.6, -NOISE),
                        vertex(2.0, 0.0, 1.0, -NOISE),
                        vertex(1.0, 1.0, 0.6, -NOISE),
                    ],
                    indices: vec![0, 1, 2, 3, 4, 5],
                    main_uvs: Vec::new(),
                    output_uvs: Vec::new(),
                    transparent: false,
                    no_shadows: false,
                };

                let seams = find_seams(&mesh);
                assert_eq!(seams.len(), 1, "normal {normal:?}");
            }
        }
    }
}
