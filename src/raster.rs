use std::ops::Range;

use glam::{Vec2, Vec3, Vec4, vec3};
use rayon::slice::ParallelSliceMut;

use crate::{LightmapGroup, Mesh, bindings::MonoShDecode};

#[repr(C, align(16))]
#[derive(Debug, Clone)]
pub struct VisibilityTexel {
    pub bary: Vec2,
    pub primitive_id: u32,
    pub x: u16,
    pub y: u16,
}

impl VisibilityTexel {
    #[inline]
    fn index(&self, resolution: usize) -> usize {
        self.y as usize * resolution + self.x as usize
    }

    /// Morton (Z-order) cell id used to order the compacted texels. Neighbouring
    /// threads then get texels from small 2D tiles instead of long rows, which keeps
    /// their rays more coherent. Must match GetCompactedIndex in compaction.slang.
    #[inline]
    fn cell(&self) -> usize {
        morton_encode(self.x as u32, self.y as u32) as usize
    }
}

#[inline]
fn interleave_with_zero(x: u32) -> u32 {
    let mut x = x & 0x0000ffff;
    x = (x ^ (x << 8)) & 0x00ff00ff;
    x = (x ^ (x << 4)) & 0x0f0f0f0f;
    x = (x ^ (x << 2)) & 0x33333333;
    x = (x ^ (x << 1)) & 0x55555555;
    x
}

#[inline]
pub fn morton_encode(x: u32, y: u32) -> u32 {
    interleave_with_zero(x) | (interleave_with_zero(y) << 1)
}

/// Number of Morton cells covering a resolution x resolution lightmap.
#[inline]
fn morton_cell_count(resolution: usize) -> usize {
    let r = resolution.next_power_of_two();
    r * r
}

type P = (f64, f64);

const MAX_VERTS: usize = 8;
const MIN_COVERAGE_AREA: f64 = 1e-9;
const MIN_TRI_AREA2: f64 = 1e-12;

/// Sutherland-Hodgman against one axis-aligned half-plane.
fn clip_half_plane(
    src: &[P; MAX_VERTS],
    n: usize,
    axis: usize,
    bound: f64,
    keep_ge: bool,
    dst: &mut [P; MAX_VERTS],
) -> usize {
    #[inline(always)]
    fn coord(p: P, axis: usize) -> f64 {
        if axis == 0 { p.0 } else { p.1 }
    }

    let mut out = 0;
    if n == 0 {
        return 0;
    }

    let signed = |p: P| -> f64 {
        let c = coord(p, axis);
        if keep_ge { c - bound } else { bound - c }
    };

    let mut prev = src[n - 1];
    let mut prev_d = signed(prev);
    for i in 0..n {
        let cur = src[i];
        let cur_d = signed(cur);

        let prev_in = prev_d >= 0.0;
        let cur_in = cur_d >= 0.0;

        if prev_in != cur_in {
            // Edge crosses the plane: emit intersection.
            let t = prev_d / (prev_d - cur_d);
            let mut ip = (prev.0 + (cur.0 - prev.0) * t, prev.1 + (cur.1 - prev.1) * t);
            // Snap the clipped coordinate exactly onto the bound.
            if axis == 0 {
                ip.0 = bound
            } else {
                ip.1 = bound
            }
            if out < MAX_VERTS {
                dst[out] = ip;
                out += 1;
            }
        }
        if cur_in && out < MAX_VERTS {
            dst[out] = cur;
            out += 1;
        }

        prev = cur;
        prev_d = cur_d;
    }
    out
}

/// Returns (signed area, centroid) of a polygon, computed relative to `origin`
/// to keep precision high for large texel coordinates.
fn area_centroid(poly: &[P; MAX_VERTS], n: usize, origin: P) -> (f64, P) {
    if n < 3 {
        return (0.0, origin);
    }
    let mut a2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut prev = (poly[n - 1].0 - origin.0, poly[n - 1].1 - origin.1);
    for i in 0..n {
        let cur = (poly[i].0 - origin.0, poly[i].1 - origin.1);
        let cross = prev.0 * cur.1 - cur.0 * prev.1;
        a2 += cross;
        cx += (prev.0 + cur.0) * cross;
        cy += (prev.1 + cur.1) * cross;
        prev = cur;
    }
    if a2.abs() < f64::MIN_POSITIVE {
        return (0.0, origin);
    }
    let inv = 1.0 / (3.0 * a2); // centroid = sum / (6A) = sum / (3 * 2A)
    (a2 * 0.5, (origin.0 + cx * inv, origin.1 + cy * inv))
}

/// The normal of a lightmap texel, averaged over its triangles by coverage
fn texel_normal(texels: &Texels, texel: usize, mesh: &Mesh) -> Vec3 {
    let mut normal = Vec3::ZERO;
    for i in texels.triangles(texel) {
        let sample = &texels.visibility[i];
        let primitive_id = sample.primitive_id as usize;
        let i0 = mesh.indices[primitive_id * 3 + 0] as usize;
        let i1 = mesh.indices[primitive_id * 3 + 1] as usize;
        let i2 = mesh.indices[primitive_id * 3 + 2] as usize;

        let n0 = mesh.vertices[i0].decode_normal();
        let n1 = mesh.vertices[i1].decode_normal();
        let n2 = mesh.vertices[i2].decode_normal();

        let u = sample.bary.x;
        let v = sample.bary.y;
        let w = 1.0 - u - v;

        normal += (n0 * w + n1 * u + n2 * v).normalize_or_zero() * texels.coverage[i];
    }
    normal.normalize_or_zero()
}

#[inline]
fn read_vec3(values: &[f32], index: usize) -> Vec3 {
    vec3(
        values[index * 3 + 0],
        values[index * 3 + 1],
        values[index * 3 + 2],
    )
}

// The functions below write the coverage to w, dilation prefers texels with more of it

pub fn render_normals(buffer: &mut [Vec4], texels: &Texels, mesh: &Mesh, group: &LightmapGroup) {
    let resolution = group.settings.width as usize;

    let count = resolution * resolution;
    assert!(buffer.len() >= count);

    let buffer = &mut buffer[0..count];
    buffer.fill(Vec4::ZERO);

    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }

        let index = texels.first(texel).index(resolution);
        buffer[index] = texel_normal(texels, texel, mesh).extend(texels.total_coverage(texel));
    }
}

/// mono_sh: outputs L0 instead of the diffuse brightness.
///
/// The real L0 is the average light from all directions, and no formula can get the right brightness back from L0 and L1
/// alone. So L0 is instead whatever the shader needs to end up with the diffuse brightness on a surface without a
/// normal map.
pub fn decompact_diffuse(
    buffer: &mut [Vec4],
    texels: &Texels,
    lightmap_texels: &[f32],
    mesh: &Mesh,
    group: &LightmapGroup,
    mono_sh: Option<MonoShDecode>,
) {
    let resolution = group.settings.width as usize;

    let count = resolution * resolution;

    let buffer = &mut buffer[0..count];
    buffer.fill(Vec4::ZERO);

    // offsets are in units of all texels, back faces included
    let l0_offset = texels.texel_count();
    let l1_offset = texels.texel_count() * 2;

    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }

        let mut diffuse = read_vec3(lightmap_texels, texel);

        if let Some(decode) = mono_sh {
            let l0 = read_vec3(lightmap_texels, texel + l0_offset);
            let l1 = read_vec3(lightmap_texels, texel + l1_offset);

            let mut normal = texel_normal(texels, texel, mesh);
            normal.z = -normal.z; // unity, L1 is already flipped

            diffuse /= decode_mono_sh(mono_sh_ratio(l0, l1), normal, decode);
        }

        if !diffuse.is_finite() {
            continue;
        }

        let index = texels.first(texel).index(resolution);
        buffer[index] = diffuse.extend(texels.total_coverage(texel));
    }
}

pub fn decompact_shadowmask(
    buffer: &mut [Vec4],
    buffer_coverage: &mut [f32],
    texels: &Texels,
    lightmap_texels: &[f32],
    mesh: &Mesh,
    group: &LightmapGroup,
) {
    let resolution = group.settings.width as usize;

    let count = resolution * resolution;

    let buffer = &mut buffer[0..count];
    buffer.fill(Vec4::ZERO);

    buffer_coverage.fill(0.0);

    // shadowmask is only baked for front faces
    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }

        let index = texels.first(texel).index(resolution);
        buffer[index] = Vec4::from_slice(&lightmap_texels[texel * 4..]);
        buffer_coverage[index] = texels.total_coverage(texel);
    }
}

pub fn encode_directional(pixels: &mut [Vec4], normals: &[Vec4]) {
    for (i, px) in pixels.iter_mut().enumerate() {
        let mut dir = Vec3::new(px.x, px.y, px.z);

        if dir.length() > 0.0 {
            dir = if dir.length() > 1.0 {
                dir.normalize_or_zero()
            } else {
                dir
            };

            let n = normals[i].truncate();

            let nol = dir.dot(n);

            dir.z = -dir.z; // unity
            px.x = dir.x * 0.5 + 0.5;
            px.y = dir.y * 0.5 + 0.5;
            px.z = dir.z * 0.5 + 0.5;
            px.w = nol * 0.5 + 0.5;
        } else {
            px.x = 0.5;
            px.y = 0.5;
            px.z = 0.5;
            px.w = 0.5;
        }
    }
}

pub fn decompact_directional(
    buffer: &mut [Vec4],
    texels: &Texels,
    lightmap_texels: &[f32],
    mesh: &Mesh,
    group: &LightmapGroup,
) {
    let resolution = group.settings.width as usize;

    let count = resolution * resolution;

    let buffer = &mut buffer[0..count];
    buffer.fill(Vec4::ZERO);

    let directional_offset = texels.texel_count();

    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }

        let diffuse = read_vec3(lightmap_texels, texel);
        let directional = read_vec3(lightmap_texels, texel + directional_offset);

        if !diffuse.is_finite() || !directional.is_finite() {
            continue;
        }

        let luminance = luminance(diffuse);
        if luminance > 0.0 {
            let mut dir = directional / luminance;

            if dir.length() > 1.0 {
                dir = dir.normalize_or_zero();
            }

            let index = texels.first(texel).index(resolution);
            buffer[index] = dir.extend(texels.total_coverage(texel));
        }
    }
}

#[inline]
pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// L1 relative to L0, the way it's stored in the texture: a single light has a length of 1
#[inline]
fn mono_sh_ratio(l0: Vec3, l1: Vec3) -> Vec3 {
    let safe_l0 = luminance(l0).max(1e-4);
    (l1 / (safe_l0 * 2.0)).clamp(Vec3::NEG_ONE, Vec3::ONE)
}

/// The diffuse brightness a shader gets for this normal if L0 is 1
fn decode_mono_sh(ratio: Vec3, normal: Vec3, decode: MonoShDecode) -> f32 {
    let brightness = match decode {
        MonoShDecode::Linear => 1.0 + 2.0 * ratio.dot(normal),
        MonoShDecode::Nonlinear => {
            let length = ratio.length();
            let focus = length.min(1.0);
            let power = 1.0 + 2.0 * focus;
            let facing = (0.5 + 0.5 * ratio.dot(normal) / length.max(1e-6)).clamp(0.0, 1.0);
            let even = (1.0 - focus) / (1.0 + focus);
            even + (1.0 - even) * (1.0 + power) * facing.powf(power)
        }
    };

    // Light from above the surface never gets this low, only noise does
    brightness.max(0.25)
}

#[inline]
fn encode_combined_sh(l0: Vec3, l1: Vec3) -> Vec3 {
    mono_sh_ratio(l0, l1) * 0.5 + 0.5
}

pub fn decompact_combined_sh(
    buffer: &mut [Vec4],
    texels: &Texels,
    lightmap_texels: &[f32],
    mesh: &Mesh,
    group: &LightmapGroup,
) {
    let resolution = group.settings.width as usize;

    let count = resolution * resolution;

    let buffer = &mut buffer[0..count];
    buffer.fill(Vec4::ZERO);

    let l0_offset = texels.texel_count();
    let l1_offset = texels.texel_count() * 2;

    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }

        let l0 = read_vec3(lightmap_texels, texel + l0_offset);
        let l1 = read_vec3(lightmap_texels, texel + l1_offset);

        if !l0.is_finite() || !l1.is_finite() {
            continue;
        }

        let index = texels.first(texel).index(resolution);
        buffer[index] = encode_combined_sh(l0, l1).extend(texels.total_coverage(texel));
    }
}

/// Finds the baked texels that the empty ones around charts are filled from
pub struct Margins<'a> {
    texels: &'a Texels,
    compaction: &'a Compaction,
    mesh: &'a Mesh,
    group: &'a LightmapGroup,
    /// Distance in texels where the filtering weights reach 0, 1 for bilinear and 2 for bicubic
    pub filter_radius: usize,
    /// Texels of collapsed charts, empty if there are none. With bilinear filtering they are right next to other charts
    /// and all texels they read are baked, so they can't be used to fill empty ones.
    collapsed: Vec<bool>,
}

impl<'a> Margins<'a> {
    pub fn new(
        texels: &'a Texels,
        compaction: &'a Compaction,
        mesh: &'a Mesh,
        group: &'a LightmapGroup,
        bicubic: bool,
    ) -> Self {
        Self {
            texels,
            compaction,
            mesh,
            group,
            filter_radius: if bicubic { 2 } else { 1 },
            collapsed: if bicubic {
                Vec::new()
            } else {
                collapsed_texels(texels, mesh, group)
            },
        }
    }

    /// Closest baked texel up to `radius` texels away from an empty one, `coverage` is 0 for texels that aren't baked.
    ///
    /// Charts next to each other can both be close enough, but the UV packer only lets one of them read the texel. The
    /// coverage is a good guess, a chart that covers more of its last texel reaches further. It can be wrong at corners,
    /// so the triangles of the texel have to be checked.
    fn find_source(
        &self,
        x: usize,
        y: usize,
        radius: usize,
        coverage: impl Fn(usize) -> f32,
    ) -> Option<usize> {
        let best = self.closest(x, y, radius, &coverage, |_, _| true)?;
        let resolution = self.group.settings.width as usize;
        if self.is_read(best % resolution, best / resolution, x, y) {
            return Some(best);
        }

        let radius = radius.min(self.filter_radius);
        self.closest(x, y, radius, &coverage, |sx, sy| self.is_read(sx, sy, x, y))
            .or(Some(best))
    }

    fn closest(
        &self,
        x: usize,
        y: usize,
        radius: usize,
        coverage: &impl Fn(usize) -> f32,
        include: impl Fn(usize, usize) -> bool,
    ) -> Option<usize> {
        let resolution = self.group.settings.width as usize;

        let mut best_index = None;
        let mut best_ring = usize::MAX;
        let mut best_cov = 0.0f32;
        let mut best_dist = usize::MAX;

        let min_x = x.saturating_sub(radius);
        let max_x = (x + radius).min(resolution - 1);
        let min_y = y.saturating_sub(radius);
        let max_y = (y + radius).min(resolution - 1);

        for sy in min_y..=max_y {
            for sx in min_x..=max_x {
                let dx = sx.abs_diff(x);
                let dy = sy.abs_diff(y);
                let ring = dx.max(dy);

                if ring > best_ring {
                    continue;
                }

                let si = sy * resolution + sx;
                let dist = dx * dx + dy * dy;

                let sample_cov = coverage(si);
                if sample_cov <= 0.0 || self.collapsed.get(si) == Some(&true) {
                    continue;
                }

                let better = ring < best_ring
                    || sample_cov > best_cov
                    || (sample_cov == best_cov && dist < best_dist);

                if better && include(sx, sy) {
                    best_index = Some(si);
                    best_ring = ring;
                    best_cov = sample_cov;
                    best_dist = dist;
                }
            }
        }
        best_index
    }

    /// True if filtering reads the texel at (x, y) somewhere on a triangle of the baked one at (sx, sy)
    fn is_read(&self, sx: usize, sy: usize, x: usize, y: usize) -> bool {
        // weights below this are only rounding error
        const EPS: f32 = 0.002;

        let offset = self.compaction.offsets[self.group.id as usize];
        let cell = morton_encode(sx as u32, sy as u32);
        let [mask, first] = self.compaction.words[(offset + (cell >> 5)) as usize];
        let bit = 1u32 << (cell & 31);
        if mask & bit == 0 {
            return false;
        }
        let texel = first + (mask & (bit - 1)).count_ones();

        let radius = self.filter_radius as f32 - EPS;
        let resolution = self.group.settings.width as f32;
        let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        for i in self.texels.triangles(texel as usize) {
            let triangle = self.texels.visibility[i].primitive_id as usize * 3;
            let [a, b, c] = [0, 1, 2].map(|i| {
                let vertex = self.mesh.indices[triangle + i] as usize;
                let uv = match self.mesh.output_uvs.get(vertex) {
                    Some(uv) => *uv,
                    None => self.mesh.vertices[vertex].uv,
                };
                uv * resolution - center
            });

            // separating axes of the triangle and the square around the texel
            let axes = [
                Vec2::X,
                Vec2::Y,
                (b - a).perp(),
                (c - b).perp(),
                (a - c).perp(),
            ];
            let separated = axes.iter().any(|axis| {
                let (pa, pb, pc) = (a.dot(*axis), b.dot(*axis), c.dot(*axis));
                let extent = (axis.x.abs() + axis.y.abs()) * radius;
                pa.min(pb).min(pc) > extent || pa.max(pb).max(pc) < -extent
            });
            if !separated {
                return true;
            }
        }
        false
    }
}

/// See `Margins::collapsed`
fn collapsed_texels(texels: &Texels, mesh: &Mesh, group: &LightmapGroup) -> Vec<bool> {
    if mesh.output_uvs.is_empty() {
        return Vec::new();
    }

    let resolution = group.settings.width as usize;
    let mut collapsed = vec![false; resolution * resolution];
    for texel in 0..texels.front_texel_count {
        if texels.group(texel, mesh) != group.id {
            continue;
        }
        let visibility = texels.first(texel);
        let first = visibility.primitive_id as usize * 3;
        for &vertex in &mesh.indices[first..first + 3] {
            if mesh.output_uvs[vertex as usize] != mesh.vertices[vertex as usize].uv {
                collapsed[visibility.index(resolution)] = true;
            }
        }
    }
    collapsed
}

pub fn dilate_texture(pixels: &mut [Vec4], mask: &mut [bool], margins: &Margins, radius: usize) {
    let resolution = margins.group.settings.width as usize;
    let mask = &mut mask[0..(resolution * resolution)];

    for y in 0..resolution {
        for x in 0..resolution {
            let index = y * resolution + x;
            if pixels[index].w > 0.0 {
                mask[index] = true;
                continue;
            }

            let source = margins.find_source(x, y, radius, |i| pixels[i].w);
            let color = match source {
                Some(source) => pixels[source].truncate(),
                None => Vec3::ZERO,
            };
            pixels[index] = color.extend(pixels[index].w);
            mask[index] = source.is_some();
        }
    }
}

pub fn dilate_shadowmask(color: &mut [Vec4], coverage: &[f32], margins: &Margins, radius: usize) {
    let resolution = margins.group.settings.width as usize;

    for y in 0..resolution {
        for x in 0..resolution {
            let index = y * resolution + x;
            if coverage[index] > 0.0 {
                continue;
            }

            color[index] = match margins.find_source(x, y, radius, |i| coverage[i]) {
                Some(source) => color[source],
                None => Vec4::ZERO,
            };
        }
    }
}

/// Each level of `block_average_fill` averages blocks of this size
const FILL_BLOCK: usize = 4;

/// Length of the copy buffer used by `block_average_fill`, a color and a weight for every level
pub fn block_average_fill_copy_len(resolution: usize) -> usize {
    let mut size = resolution;
    let mut total = 0;
    while size > 1 {
        size = (size + FILL_BLOCK - 1) / FILL_BLOCK;
        total += size * size;
    }
    total * 2
}

pub fn block_average_fill(
    pixels: &mut [Vec4],
    copy: &mut [Vec4],
    mask: &[bool],
    resolution: usize,
) {
    const BLOCK: usize = FILL_BLOCK;

    // level 0 = pixels, level l = (level l-1) reduced 4x4
    let mut sizes = [0usize; 16];
    let mut color_base = [0usize; 16]; // texel offset of each level inside copy
    sizes[0] = resolution;

    let mut levels = 0;
    let mut total = 0;
    while sizes[levels] > 1 {
        let next = levels + 1;
        sizes[next] = (sizes[levels] + BLOCK - 1) / BLOCK;
        color_base[next] = total;
        total += sizes[next] * sizes[next];
        levels = next;
    }

    // copy layout: [ color of every level (total) | weight of every level (total, stored in .x) ]
    let weight_base = total;
    assert!(copy.len() >= total * 2, "copy buffer too small");

    // Pull: average the blocks of the level below, weighted by how many real pixels they cover
    for l in 1..=levels {
        let size = sizes[l];
        let child = sizes[l - 1];

        for y in 0..size {
            for x in 0..size {
                let mut sum = Vec4::ZERO;
                let mut weight = 0.0f32;

                for cy in (y * BLOCK)..((y + 1) * BLOCK).min(child) {
                    for cx in (x * BLOCK)..((x + 1) * BLOCK).min(child) {
                        let ci = cy * child + cx;

                        if l == 1 {
                            if mask[ci] {
                                sum = sum + pixels[ci];
                                weight += 1.0;
                            }
                        } else {
                            let t = color_base[l - 1] + ci;
                            let w = copy[weight_base + t].x;
                            if w > 0.0 {
                                sum = sum + copy[t] * w;
                                weight += w;
                            }
                        }
                    }
                }

                let t = color_base[l] + y * size + x;
                let scale = if weight > 0.0 { 1.0 / weight } else { 0.0 };
                copy[t] = sum * scale;
                copy[weight_base + t] = Vec4::new(weight, 0.0, 0.0, 0.0);
            }
        }
    }

    // Fill: each empty pixel walks up until it finds a block that has coverage
    for py in 0..resolution {
        for px in 0..resolution {
            let index = py * resolution + px;
            if mask[index] {
                continue;
            }

            let (mut x, mut y) = (px, py);
            for l in 1..=levels {
                x /= BLOCK;
                y /= BLOCK;
                let t = color_base[l] + y * sizes[l] + x;

                if copy[weight_base + t].x > 0.0 {
                    pixels[index] = copy[t];
                    break;
                }
            }
        }
    }
}

/// A lightmap texel can be shared by several triangles. The lighting is accumulated for each texel,
/// its samples are split between the triangles by coverage, see SelectTriangle in core.slang.
pub struct Texels {
    // one for each triangle in a texel, vecs with equal len
    // [0, front_count) front faces, [front_count, len) back faces of double sided GI triangles
    pub visibility: Vec<VisibilityTexel>,
    // area of the lightmap texel covered by the triangle, not normalized: dilation prefers texels with more of it
    pub coverage: Vec<f32>,
    pub front_count: usize,

    // first triangle of each texel in the vecs above, with their len at the end
    // [0, front_texel_count) front faces, the rest are back faces
    pub texel_starts: Vec<u32>,
    pub front_texel_count: usize,
}

impl Texels {
    pub fn texel_count(&self) -> usize {
        self.texel_starts.len() - 1
    }

    #[inline]
    fn triangles(&self, texel: usize) -> Range<usize> {
        self.texel_starts[texel] as usize..self.texel_starts[texel + 1] as usize
    }

    /// The triangle with the most coverage
    #[inline]
    fn first(&self, texel: usize) -> &VisibilityTexel {
        &self.visibility[self.texel_starts[texel] as usize]
    }

    #[inline]
    fn group(&self, texel: usize, mesh: &Mesh) -> u32 {
        let primitive_id = self.first(texel).primitive_id as usize;
        mesh.vertices[mesh.indices[primitive_id * 3] as usize].group()
    }

    #[inline]
    fn total_coverage(&self, texel: usize) -> f32 {
        self.coverage[self.triangles(texel)].iter().sum()
    }
}

pub fn rasterize_texels(
    mesh: &Mesh,
    groups: &[LightmapGroup],
    coverage_min_threshold: f32,
    max_coverage: u32,
) -> Texels {
    // avoids too many reallocations
    let approx_texels = {
        let mut sum = 0;
        for g in groups {
            sum += g.settings.width * g.settings.width;
        }
        sum as usize
    };

    let mut visibility_and_coverage = Vec::with_capacity(approx_texels);
    let mut resolution_lookups = Vec::with_capacity(groups.len());
    for g in groups {
        let res = g.settings.width as usize;
        resolution_lookups.push(res);
    }

    let mut primitive_id: u32 = 0;

    for tri in mesh.indices.chunks_exact(3) {
        let prim = primitive_id;
        primitive_id += 1;

        let v0 = &mesh.vertices[tri[0] as usize];
        let v1 = &mesh.vertices[tri[1] as usize];
        let v2 = &mesh.vertices[tri[2] as usize];

        let group = v0.group() as usize;
        let res = resolution_lookups[group] as i64;
        let resf = res as f64;

        // UV -> texel space in f64. Pixel (x, y) covers [x, x+1] x [y, y+1].
        let a: P = (v0.uv.x as f64 * resf, v0.uv.y as f64 * resf);
        let b: P = (v1.uv.x as f64 * resf, v1.uv.y as f64 * resf);
        let c: P = (v2.uv.x as f64 * resf, v2.uv.y as f64 * resf);

        // Barycentric setup (point -> weights of v1 and v2).
        let e0 = (b.0 - a.0, b.1 - a.1);
        let e1 = (c.0 - a.0, c.1 - a.1);
        let denom = e0.0 * e1.1 - e1.0 * e0.1;
        if denom.abs() < MIN_TRI_AREA2 || !denom.is_finite() {
            continue; // degenerate in UV space: no area, no coverage
        }
        let inv_denom = 1.0 / denom;

        let min_x = a.0.min(b.0).min(c.0);
        let max_x = a.0.max(b.0).max(c.0);
        let min_y = a.1.min(b.1).min(c.1);
        let max_y = a.1.max(b.1).max(c.1);

        let y_start = (min_y.floor() as i64).max(0);
        let y_end = (max_y.ceil() as i64).min(res); // exclusive
        if y_start >= y_end {
            continue;
        }
        let x_lo = (min_x.floor() as i64).max(0);
        let x_hi = (max_x.ceil() as i64).min(res); // exclusive
        if x_lo >= x_hi {
            continue;
        }

        let mut base = [(0.0, 0.0); MAX_VERTS];
        base[0] = a;
        base[1] = b;
        base[2] = c;

        let mut s0 = [(0.0, 0.0); MAX_VERTS];
        let mut s1 = [(0.0, 0.0); MAX_VERTS];
        let mut p0 = [(0.0, 0.0); MAX_VERTS];
        let mut p1 = [(0.0, 0.0); MAX_VERTS];

        for y in y_start..y_end {
            let yf = y as f64;

            // Clip the triangle to this row strip once.
            let n = clip_half_plane(&base, 3, 1, yf, true, &mut s0);
            let n = clip_half_plane(&s0, n, 1, yf + 1.0, false, &mut s1);
            if n < 3 {
                continue;
            }

            // X extent of the strip polygon limits which pixels are tested.
            let mut sx_min = f64::INFINITY;
            let mut sx_max = f64::NEG_INFINITY;
            for p in &s1[..n] {
                sx_min = sx_min.min(p.0);
                sx_max = sx_max.max(p.0);
            }
            let x_begin = (sx_min.floor() as i64).max(0);
            let x_finish = (sx_max.ceil() as i64).min(res); // exclusive

            for x in x_begin..x_finish {
                let xf = x as f64;

                let n2 = clip_half_plane(&s1, n, 0, xf, true, &mut p0);
                let n2 = clip_half_plane(&p0, n2, 0, xf + 1.0, false, &mut p1);
                if n2 < 3 {
                    continue;
                }

                let (area, centroid) = area_centroid(&p1, n2, (xf, yf));
                if area.abs() <= MIN_COVERAGE_AREA {
                    continue; // touches pixel only along an edge/corner
                }

                // Representative sample: centroid of the covered region, which
                // lies inside both the triangle and the pixel.
                let d = (centroid.0 - a.0, centroid.1 - a.1);
                let mut u = (d.0 * e1.1 - e1.0 * d.1) * inv_denom;
                let mut v = (e0.0 * d.1 - d.0 * e0.1) * inv_denom;

                // Guard against rounding pushing us marginally outside.
                u = u.clamp(0.0, 1.0);
                v = v.clamp(0.0, 1.0);
                let sum = u + v;
                if sum > 1.0 {
                    u /= sum;
                    v /= sum;
                }

                let texel = VisibilityTexel {
                    bary: Vec2 {
                        x: u as f32,
                        y: v as f32,
                    },
                    primitive_id: prim,
                    x: x as u16,
                    y: y as u16,
                };

                let c = area.abs().clamp(0.0, 1.0) as f32;
                visibility_and_coverage.push((texel, c));
            }
        }
    }

    let key = |x: &(VisibilityTexel, f32)| -> u64 {
        let t = &x.0;
        let primitive_id = t.primitive_id;
        let vertex_index = mesh.indices[primitive_id as usize * 3];
        let group_index = mesh.vertices[vertex_index as usize].group();
        let cell = t.cell();
        ((group_index as u64) << 32) | cell as u64
    };
    visibility_and_coverage.par_sort_unstable_by(|a, b| {
        key(a)
            .cmp(&key(b))
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.0.primitive_id.cmp(&b.0.primitive_id))
    });

    let mut visibility = Vec::with_capacity(visibility_and_coverage.len());
    let mut coverage = Vec::with_capacity(visibility_and_coverage.len());

    let mut texel_starts = Vec::with_capacity(approx_texels.min(visibility_and_coverage.len()) + 1);

    // Keeps up to max_coverage triangles per (group, cell), best coverage first.
    // `include` selects which triangles take part, so the back-face pass picks
    // its texels independently of single-sided triangles sharing the cell.
    let select = |visibility: &mut Vec<VisibilityTexel>,
                  coverage: &mut Vec<f32>,
                  texel_starts: &mut Vec<u32>,
                  include: &dyn Fn(&VisibilityTexel) -> bool| {
        let mut prev_key = (u32::MAX, usize::MAX);
        let mut current_coverage = 0;
        for (texel, cov) in &visibility_and_coverage {
            if !include(texel) {
                continue;
            }
            let primitive_id = texel.primitive_id;
            let vertex_index = mesh.indices[primitive_id as usize * 3];
            let group_index = mesh.vertices[vertex_index as usize].group();
            let key = (group_index, texel.cell());

            if key != prev_key {
                current_coverage = 0;
                prev_key = key;
                texel_starts.push(visibility.len() as u32);
            }

            if (*cov >= coverage_min_threshold && current_coverage < max_coverage)
                || current_coverage == 0
            {
                visibility.push(texel.clone());
                coverage.push(*cov);
                current_coverage += 1;
            }
        }
    };

    // front faces of every triangle
    select(&mut visibility, &mut coverage, &mut texel_starts, &|_| true);
    let front_count = visibility.len();
    let front_texel_count = texel_starts.len();

    // back faces of double sided GI triangles, appended after the front texels
    // so the bounces can cache their lighting too
    select(&mut visibility, &mut coverage, &mut texel_starts, &|t| {
        let vertex_index = mesh.indices[t.primitive_id as usize * 3];
        mesh.vertices[vertex_index as usize].backface_gi()
    });
    texel_starts.push(visibility.len() as u32);

    // todo maybe trim the vecs to avoid larger peak memory

    Texels {
        visibility,
        coverage,
        front_count,
        texel_starts,
        front_texel_count,
    }
}

/// Which triangles the samples of each texel start from, two values for each texel: its first triangle and 0,
/// or the offset of a list if there is more than one triangle. The lists are stored after all texels:
/// triangle count, then for every triangle but the last where its share of the samples ends, from 0 to 1.
pub fn build_texel_triangles(texels: &Texels) -> Vec<u32> {
    let texel_count = texels.texel_count();

    let mut len = texel_count * 2;
    for texel in 0..texel_count {
        let count = texels.triangles(texel).len();
        if count > 1 {
            len += count;
        }
    }

    let mut table = Vec::with_capacity(len);
    let mut list = texel_count * 2;
    for texel in 0..texel_count {
        let count = texels.triangles(texel).len();
        table.push(texels.texel_starts[texel]);
        if count > 1 {
            table.push(list as u32);
            list += count;
        } else {
            table.push(0);
        }
    }

    for texel in 0..texel_count {
        let triangles = texels.triangles(texel);
        if triangles.len() == 1 {
            continue;
        }
        let total = texels.total_coverage(texel);
        table.push(triangles.len() as u32);
        let mut end = 0.0;
        for i in triangles.start..triangles.end - 1 {
            end += texels.coverage[i];
            table.push((end / total).min(1.0).to_bits());
        }
    }
    assert_eq!(table.len(), len);
    table
}

pub struct Compaction {
    // [bitmask of the covered cells, index of the first covered texel]
    pub words: Vec<[u32; 2]>,
    // per group: front faces first, then back faces (index + group count)
    pub offsets: Vec<u32>,
}

/// Builds the lookup from lightmap coordinates to texels. Back face entries are stored
/// after the front ones, at `group + groups.len()`.
pub fn build_compaction(texels: &Texels, mesh: &Mesh, groups: &[LightmapGroup]) -> Compaction {
    let mut compaction = Compaction {
        words: Vec::new(),
        offsets: Vec::with_capacity(groups.len() * 2),
    };

    let front_count = texels.front_texel_count;
    build_compaction_part(&mut compaction, texels, 0..front_count, mesh, groups);
    let back = front_count..texels.texel_count();
    build_compaction_part(&mut compaction, texels, back, mesh, groups);

    compaction
}

/// Groups without any texel get offset u32::MAX and no bitmask.
/// Relies on rasterize_texels output being sorted by (group, Morton cell).
fn build_compaction_part(
    compaction: &mut Compaction,
    texels: &Texels,
    range: Range<usize>,
    mesh: &Mesh,
    groups: &[LightmapGroup],
) {
    let words = &mut compaction.words;
    let mut texel = range.start;

    for (group_index, group) in groups.iter().enumerate() {
        let resolution = group.settings.width as usize;
        let offset = words.len();
        let mut rank = texel as u32;

        while texel < range.end && texels.group(texel, mesh) as usize == group_index {
            if words.len() == offset {
                words.resize(offset + morton_cell_count(resolution).div_ceil(32), [0; 2]);
            }
            let cell = texels.first(texel).cell();
            words[offset + (cell >> 5)][0] |= 1u32 << (cell & 31);
            texel += 1;
        }

        if words.len() == offset {
            compaction.offsets.push(u32::MAX);
            continue;
        }
        compaction.offsets.push(offset as u32);
        for word in &mut words[offset..] {
            word[1] = rank;
            rank += word[0].count_ones();
        }
        assert_eq!(rank as usize, texel);
    }
    assert_eq!(texel, range.end);
}
