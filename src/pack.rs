use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use core::slice;
use glam::{BVec2, DVec2, Vec2, Vec3};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

/// With fewer the scale is noticeably smaller than what would fit
const MIN_ITERATIONS: u32 = 10;

/// Charts up to this many texels wide or high are collapsed on that axis. All their values fit in
/// one texel, bilinear filtering would only blend it with the padding.
const COLLAPSE_SIZE: f32 = 1.0;

/// Space between a collapsed chart and the edges of its texel in the UVs used for baking, so rounding
/// can't move it into the next texel
const COLLAPSE_INSET: f32 = 1.0 / 16.0;

/// Charts can be larger than the texels they read by this much, it's only rounding error
const FOOTPRINT_EPS: f32 = 0.0005;

pub struct Chart {
    pub uvs: Vec<Vec2>,
    base_uvs: Vec<Vec2>,
    /// Largest base uv, the smallest is 0
    base_size: Vec2,
    /// Axes where all uvs are in the center of a single texel at the current scale. The ends of the
    /// other axis are in the center of a texel too, so only covered texels are read.
    collapsed: BVec2,
    /// Stretched so both ends of each axis are in the center of a texel
    grown: bool,
    /// Distance in texels where the filtering weights reach 0, 1 for bilinear and 2 for bicubic
    filter_radius: u32,

    pub indices: Vec<u32>,
    pub mesh_id: usize,
    /// Maps this chart's local vertex index -> vertex index in the original input mesh.
    /// Identity when `split_charts` is off.
    pub vertex_map: Vec<u32>,
    pub uv_area: f64,
    pub uv_bounds_area: f64,
    pub bitmap: Bitmap,
    /// Start and length of the longest run of covered pixels in each row of the bitmap
    row_runs: Vec<(u32, u32)>,

    pub chart_uv_min: Vec2,
    /// Scale from the source uvs to the base ones, see `calculate_aspect`
    aspect: Vec2,
    /// The axes can have different scales, false if there are more charts in it that would lose their margin
    separate_axes: bool,
    /// Largest size in texels, longer axes are squashed to it
    max_size: Vec2,

    pub placed_offset: (u32, u32),
    pub final_scale: f32,
    pub world_scale_multiplier: f32,
    user_scale_multiplier: f32,
}

impl Chart {
    fn calculate_area_multiplier(&self, positions: &[Vec3]) -> f32 {
        let mut uv_area = 0.0f64;
        let mut world_area = 0.0f64;

        for chunk in self.indices.chunks_exact(3) {
            let (ia, ib, ic) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);

            let (v1, v2, v3) = (positions[ia], positions[ib], positions[ic]);
            world_area += (v2 - v1).cross(v3 - v1).length() as f64;

            let (u1, u2, u3) = (self.uvs[ia], self.uvs[ib], self.uvs[ic]);
            uv_area += determinant(u1, u2, u3).abs() as f64;
        }

        uv_area *= 0.5;
        world_area *= 0.5;

        if uv_area == 0.0 || world_area == 0.0 {
            return 1.0;
        }

        (world_area.sqrt() / uv_area.sqrt()) as f32
    }

    /// Scale of each uv axis that makes the average world space length of a texel the same on both, without changing
    /// the area. The average is over the area in the lightmap, so every texel has the same weight.
    fn calculate_aspect(&self, positions: &[Vec3]) -> Vec2 {
        let mut length_u = 0.0f64;
        let mut length_v = 0.0f64;
        let mut size = Vec2::ZERO;

        for triangle in self.indices.chunks_exact(3) {
            let [p0, p1, p2] = [0, 1, 2].map(|i| positions[triangle[i] as usize].as_dvec3());
            let [uv0, uv1, uv2] = [0, 1, 2].map(|i| self.uvs[triangle[i] as usize]);
            size = size.max(uv0).max(uv1).max(uv2);

            // Position derivatives multiplied by the uv area, dividing by it would be unstable for thin triangles
            let (e1, e2) = (p1 - p0, p2 - p0);
            let (d1, d2) = ((uv1 - uv0).as_dvec2(), (uv2 - uv0).as_dvec2());
            length_u += (e1 * d2.y - e2 * d1.y).length();
            length_v += (e2 * d1.x - e1 * d2.x).length();
        }

        let ratio = (length_u / length_v).sqrt() as f32;
        // the uvs are only rounding error on an axis without a size
        let min_size = 1e-5 * (1.0 + self.chart_uv_min.abs());
        if !ratio.is_normal() || !ratio.recip().is_normal() || size.cmple(min_size).any() {
            return Vec2::ONE;
        }
        Vec2::new(ratio, 1.0 / ratio)
    }

    fn calculate_uv_area(&self) -> f64 {
        let mut area = 0.0f64;

        let scale = self.user_scale_multiplier * self.world_scale_multiplier;

        for chunk in self.indices.chunks_exact(3) {
            let (ia, ib, ic) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
            area += determinant(
                self.uvs[ia] * scale,
                self.uvs[ib] * scale,
                self.uvs[ic] * scale,
            )
            .abs() as f64;
        }

        area * 0.5
    }

    fn calculate_uv_bounds_area(&self) -> f64 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        let scale = self.user_scale_multiplier * self.world_scale_multiplier;

        for uv in &self.uvs {
            let uv = *uv * scale;
            if uv.x < min_x {
                min_x = uv.x;
            }
            if uv.x > max_x {
                max_x = uv.x;
            }
            if uv.y < min_y {
                min_y = uv.y;
            }
            if uv.y > max_y {
                max_y = uv.y;
            }
        }

        let width = (max_x - min_x) as f64;
        let height = (max_y - min_y) as f64;

        (width * height).abs()
    }

    /// Size at a packing scale of 1
    fn unscaled_size(&self) -> Vec2 {
        self.base_size * self.user_scale_multiplier * self.world_scale_multiplier
    }

    /// Scales the chart and draws its bitmap, the memory is reused between iterations
    fn rasterize(&mut self, scale: f32, collapse: bool, filter_radius: u32) {
        self.filter_radius = filter_radius;
        self.grown = false;
        self.scale_uvs_from_base(scale);

        self.collapsed = BVec2::FALSE;
        if collapse {
            self.collapsed = self.size().cmple(Vec2::splat(COLLAPSE_SIZE));
        }
        if self.collapsed.any() && !self.rasterize_collapsed() {
            self.collapsed = BVec2::FALSE;
        }
        if !self.collapsed.any() {
            let (width, height) = self.footprint();
            self.bitmap
                .rasterize(&self.uvs, &self.indices, width, height, filter_radius);
        }

        self.row_runs.clear();
        for y in 0..self.bitmap.height {
            self.row_runs.push(longest_run(self.bitmap.row(y), false));
        }
    }

    /// Size in texels at the current scale
    fn size(&self) -> Vec2 {
        (self.base_size * self.final_scale).min(self.max_size)
    }

    /// Texels that are read in addition to the size of a chart if both of its ends are in the center of a texel
    fn filter_texels(&self) -> u32 {
        self.filter_radius * 2 - 1
    }

    /// Texels that filtering reads on each axis if the chart is placed at `margin`
    fn footprint(&self) -> (u32, u32) {
        let texels = (self.size() - FOOTPRINT_EPS).ceil().max(Vec2::ZERO);
        let texels = texels + self.filter_texels() as f32;
        (texels.x as u32, texels.y as u32)
    }

    /// Distance of the chart from the edge of its bitmap in texels.
    ///
    /// Filtering reads the fewest texels if both ends are between the centers of the first and the last
    /// one, or of the ones next to them with bicubic filtering. The chart is in the middle of the space
    /// that is left, so it covers a part of both.
    fn margin(&self) -> Vec2 {
        let (width, height) = self.footprint();
        let texels = Vec2::new(width as f32, height as f32);
        ((texels - self.size()) * 0.5).max(Vec2::splat(self.end_margin()))
    }

    /// Smallest margin, the end of the chart is in the center of a texel
    fn end_margin(&self) -> f32 {
        self.filter_radius as f32 - 0.5
    }

    /// Scale and offset from the base uvs to pixels of the bitmap, without collapsing
    fn bitmap_transform(&self) -> (Vec2, Vec2) {
        let mut scale = Vec2::splat(self.final_scale);
        for axis in 0..2 {
            if self.base_size[axis] * self.final_scale > self.max_size[axis] {
                scale[axis] = self.max_size[axis] / self.base_size[axis];
            }
        }
        let mut offset = self.margin();
        if !self.grown {
            return (scale, offset);
        }

        let (width, height) = self.footprint();
        let texels = [width, height];
        for axis in 0..2 {
            if self.has_size(axis) && texels[axis] > self.filter_texels() {
                scale[axis] = (texels[axis] - self.filter_texels()) as f32 / self.base_size[axis];
                offset[axis] = self.end_margin();
            }
        }
        (scale, offset)
    }

    /// What is left of a smaller chart is mostly rounding error
    fn has_size(&self, axis: usize) -> bool {
        self.base_size[axis] > 1e-5 * (1.0 + self.chart_uv_min[axis].abs()) * self.aspect[axis]
    }

    /// Stretches the chart to the size of its footprint. The new bitmap has the same size, but charts
    /// that aren't rectangles can cover other pixels of it.
    fn grow(&mut self) {
        self.grown = true;
        let (scale, offset) = self.bitmap_transform();
        for (uv, &base) in self.uvs.iter_mut().zip(&self.base_uvs) {
            *uv = base * scale + offset;
        }
        let (width, height) = self.footprint();
        self.bitmap.rasterize(
            &self.uvs,
            &self.indices,
            width,
            height,
            self.filter_radius,
        );
    }

    /// Texels around a collapsed chart that are still read. In the center of a texel bilinear filtering
    /// only reads that one, bicubic filtering also the ones next to it.
    fn collapsed_margin(&self) -> u32 {
        self.filter_radius - 1
    }

    /// Draws a single pixel, row or column with `collapsed_margin`.
    /// Returns false if there are gaps. Nothing is baked there, so the chart needs its margin.
    fn rasterize_collapsed(&mut self) -> bool {
        let mut length = 1;
        let mut axis = 0;
        if !self.collapsed.all() {
            axis = self.collapsed.x as usize;
            length = self.size()[axis].ceil() as u32 + 1;
        }

        let margin = self.collapsed_margin() * 2;
        if self.collapsed.all() {
            self.bitmap.fill(1 + margin, 1 + margin);
            return true;
        }
        // only to check for gaps
        self.bitmap.resize(length, 1);

        let scale = (length - 1) as f32 / self.base_size[axis];
        for triangle in self.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| self.base_uvs[triangle[i] as usize]);
            if determinant(a, b, c) == 0.0 {
                continue;
            }
            // texels with a part of the triangle, the first one starts at its center
            const EPS: f32 = 0.01;
            let min = a[axis].min(b[axis]).min(c[axis]) * scale + 0.5 + EPS;
            let max = a[axis].max(b[axis]).max(c[axis]) * scale + 0.5 - EPS;
            let start = min.floor() as u32;
            let end = (max.ceil() as u32).min(length);
            if start < end {
                self.bitmap.fill_row(start, end, 0);
            }
        }
        if self.bitmap.count_pixels() != length as u64 {
            return false;
        }

        if axis == 1 {
            self.bitmap.fill(1 + margin, length + margin);
        } else {
            self.bitmap.fill(length + margin, 1 + margin);
        }
        true
    }

    #[cfg(test)]
    pub fn bitmap(&self) -> &Bitmap {
        &self.bitmap
    }

    fn offset_uvs(&mut self) {
        // a single invalid vertex would shrink all the other charts to nothing
        for uv in &mut self.uvs {
            if !uv.is_finite() {
                *uv = Vec2::ZERO;
            }
        }

        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;

        for uv in &self.uvs {
            min_x = min_x.min(uv.x);
            min_y = min_y.min(uv.y);
        }

        let offset = Vec2::new(min_x, min_y);
        self.chart_uv_min = offset;
        self.uvs.iter_mut().for_each(|uv| *uv -= offset);
    }

    fn scale_uvs_from_base(&mut self, scale_attempt: f32) {
        let packing_scale =
            scale_attempt * self.user_scale_multiplier * self.world_scale_multiplier;

        self.final_scale = packing_scale;
        let (scale, offset) = self.bitmap_transform();
        let source_uv = &self.base_uvs;
        let scaled_uv = &mut self.uvs;
        for i in 0..source_uv.len() {
            scaled_uv[i] = source_uv[i] * scale + offset;
        }
    }

    /// Scale and offset from the base uvs to texels of the lightmap.
    ///
    /// Collapsed axes are in the center of their texel. With `bake` they are stretched over the whole
    /// texel instead, because triangles without an area can't be baked.
    fn texel_transform(&self, bake: bool) -> (Vec2, Vec2) {
        let mut offset = Vec2::new(self.placed_offset.0 as f32, self.placed_offset.1 as f32);

        let (mut scale, bitmap_offset) = self.bitmap_transform();
        if !self.collapsed.any() {
            return (scale, offset + bitmap_offset);
        }

        for axis in 0..2 {
            let texel = offset[axis] + self.collapsed_margin() as f32;
            let size = self.base_size[axis];

            if !self.collapsed.test(axis) {
                scale[axis] = self.size()[axis].ceil() / size;
                offset[axis] = texel + 0.5;
                continue;
            }

            if bake && self.has_size(axis) {
                scale[axis] = (1.0 - 2.0 * COLLAPSE_INSET) / size;
                offset[axis] = texel + COLLAPSE_INSET;
            } else {
                scale[axis] = 0.0;
                offset[axis] = texel + 0.5;
            }
        }

        (scale, offset)
    }
}

fn determinant(c: Vec2, c2: Vec2, c3: Vec2) -> f32 {
    let num = c2.y - c3.y;
    let num2 = c.y - c3.y;
    let num3 = c.y - c2.y;
    c.x * num - c2.x * num2 + c3.x * num3
}

// ---------------------------------------------------------------------------
// UV island detection
// ---------------------------------------------------------------------------

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = parent[x as usize];
    }
    x
}

fn uf_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        // keep the smaller index as root so results are deterministic
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
    }
}

#[inline]
fn float_key(v: f32) -> u32 {
    // `+ 0.0` turns -0.0 into 0.0 so both hash identically
    (v + 0.0).to_bits()
}

/// Splits a triangle list into UV islands.
///
/// Two triangles belong to the same island if they are connected in UV space:
/// - they share a vertex index, or
/// - they use vertices that sit at the same UV coordinate AND the same 3D position
///   (these are the duplicated vertices Unity creates for hard normals / tangent splits,
///   which are still the same point on the same UV island).
///
/// Vertices that share a UV coordinate but sit at different 3D positions are NOT merged,
/// since that would glue unrelated overlapping islands together.
///
/// Returns one flat triangle-vertex-index list per island (original vertex indices),
/// in order of first appearance.
fn split_into_islands(positions: &[Vec3], uvs: &[Vec2], indices: &[u32]) -> Vec<Vec<u32>> {
    let n = positions.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();

    // weld duplicate vertices (same position + same uv)
    let mut weld: HashMap<[u32; 5], u32> = HashMap::with_capacity(n);
    for i in 0..n {
        let p = positions[i];
        let uv = uvs[i];
        let key = [
            float_key(p.x),
            float_key(p.y),
            float_key(p.z),
            float_key(uv.x),
            float_key(uv.y),
        ];
        match weld.entry(key) {
            Entry::Occupied(e) => uf_union(&mut parent, *e.get(), i as u32),
            Entry::Vacant(e) => {
                e.insert(i as u32);
            }
        }
    }

    // connect vertices through triangles
    for tri in indices.chunks_exact(3) {
        uf_union(&mut parent, tri[0], tri[1]);
        uf_union(&mut parent, tri[1], tri[2]);
    }

    // group triangles by island root
    let mut island_of_root: HashMap<u32, usize> = HashMap::new();
    let mut islands: Vec<Vec<u32>> = Vec::new();

    for tri in indices.chunks_exact(3) {
        let root = uf_find(&mut parent, tri[0]);
        let idx = match island_of_root.get(&root) {
            Some(&idx) => idx,
            None => {
                islands.push(Vec::new());
                let idx = islands.len() - 1;
                island_of_root.insert(root, idx);
                idx
            }
        };
        islands[idx].extend_from_slice(tri);
    }

    islands
}

pub struct UVPacker {
    charts: Vec<Chart>,
    /// mesh_id -> indices into `charts` (several entries when `split_charts` is on)
    pub charts_lookup: Option<HashMap<usize, Vec<usize>>>,
    /// mesh_id -> vertex count of the input mesh
    mesh_vertex_counts: HashMap<usize, usize>,
    width: u32,
    height: u32,
    area: f64,
    split_charts: bool,
    /// Charts that are smaller than a texel on an axis only use a single one, without any margin
    pub collapse_charts: bool,
    /// Leaves enough space between the charts for bicubic instead of bilinear filtering
    pub bicubic: bool,
    world_scale_exponent: f32,
    coverage: f32,
    packing_scale: f32,
    iterations: u32,
}

impl UVPacker {
    pub fn new(
        width: u32,
        height: u32,
        iterations: u32,
        split_charts: bool,
        world_scale_exponent: f32,
    ) -> Self {
        Self {
            charts: Vec::new(),
            charts_lookup: None,
            mesh_vertex_counts: HashMap::new(),
            width,
            height,
            area: width as f64 * height as f64,
            coverage: 0.0,
            packing_scale: 0.0,
            iterations: iterations.max(MIN_ITERATIONS),
            split_charts,
            collapse_charts: false,
            bicubic: false,
            world_scale_exponent,
        }
    }

    fn build_chart(
        positions: &[Vec3],
        uvs: &[Vec2],
        indices: Vec<u32>,
        vertex_map: Vec<u32>,
        user_scale_multiplier: f32,
        mesh_id: usize,
        world_scale_exponent: f32,
        separate_axes: bool,
    ) -> Chart {
        let mut chart = Chart {
            uvs: uvs.to_vec(),
            base_uvs: Vec::new(),
            base_size: Vec2::ZERO,
            collapsed: BVec2::FALSE,
            grown: false,
            filter_radius: 1,
            indices,
            mesh_id,
            vertex_map,
            uv_area: 0.0,
            uv_bounds_area: 0.0,
            bitmap: Bitmap::empty(),
            row_runs: Vec::new(),
            placed_offset: (0, 0),
            final_scale: 1.0,
            world_scale_multiplier: 1.0,
            user_scale_multiplier: 1.0,
            chart_uv_min: Vec2::ZERO,
            aspect: Vec2::ONE,
            separate_axes,
            max_size: Vec2::INFINITY,
        };

        chart.offset_uvs();
        if separate_axes {
            chart.aspect = chart.calculate_aspect(positions);
            for uv in &mut chart.uvs {
                *uv *= chart.aspect;
            }
        }

        chart.user_scale_multiplier = user_scale_multiplier;
        chart.base_uvs = chart.uvs.clone();
        for uv in &chart.base_uvs {
            chart.base_size = chart.base_size.max(*uv);
        }

        let density = chart.calculate_area_multiplier(positions);

        chart.world_scale_multiplier = density.powf(world_scale_exponent);
        chart.uv_area = chart.calculate_uv_area();
        chart.uv_bounds_area = chart.calculate_uv_bounds_area();

        chart
    }

    /// `split` overrides the packer-wide `split_charts` setting for this mesh:
    /// `Some(false)` keeps the whole mesh as one chart (required for meshes that must use
    /// scale/offset, e.g. GPU instanced materials), `Some(true)` splits it into UV islands,
    /// `None` uses the packer default. Split and non-split meshes can be mixed in one pack.
    pub fn add_mesh(
        &mut self,
        positions: &[Vec3],
        uvs: &[Vec2],
        indices: &[u32],
        user_scale_multiplier: f32,
        mesh_id: usize,
        split: Option<bool>,
    ) {
        if indices.len() % 3 != 0 {
            return;
        }

        if positions.len() != uvs.len() {
            return;
        }

        if indices.iter().any(|&i| i as usize >= positions.len()) {
            return;
        }

        self.mesh_vertex_counts.insert(mesh_id, positions.len());

        let islands = split_into_islands(positions, uvs, indices);

        if !split.unwrap_or(self.split_charts) {
            // whole mesh = one chart, vertex map is identity
            let vertex_map: Vec<u32> = (0..positions.len() as u32).collect();
            let chart = Self::build_chart(
                positions,
                uvs,
                indices.to_vec(),
                vertex_map,
                user_scale_multiplier,
                mesh_id,
                self.world_scale_exponent,
                // charts in the same mesh would get closer to each other on one of the axes
                islands.len() == 1,
            );
            self.charts.push(chart);
            return;
        }

        // scratch remap table: original vertex -> local vertex of the current island
        let mut remap = vec![u32::MAX; positions.len()];

        for tris in islands {
            let mut vertex_map: Vec<u32> = Vec::new();
            let mut local_indices: Vec<u32> = Vec::with_capacity(tris.len());

            for &v in &tris {
                let slot = &mut remap[v as usize];
                if *slot == u32::MAX {
                    *slot = vertex_map.len() as u32;
                    vertex_map.push(v);
                }
                local_indices.push(*slot);
            }

            let local_positions: Vec<Vec3> =
                vertex_map.iter().map(|&v| positions[v as usize]).collect();
            let local_uvs: Vec<Vec2> = vertex_map.iter().map(|&v| uvs[v as usize]).collect();

            // reset scratch entries for the next island
            for &v in &vertex_map {
                remap[v as usize] = u32::MAX;
            }

            let chart = Self::build_chart(
                &local_positions,
                &local_uvs,
                local_indices,
                vertex_map,
                user_scale_multiplier,
                mesh_id,
                self.world_scale_exponent,
                true,
            );
            self.charts.push(chart);
        }
    }

    pub fn pack(&mut self) -> bool {
        self.pack_with_progress(&mut |_, _| false)
    }

    /// `progress(iteration, iteration_count)` is called at the start of every iteration and
    /// returns true to cancel. Returns false if packing failed or was cancelled.
    pub fn pack_with_progress(&mut self, progress: &mut dyn FnMut(u32, u32) -> bool) -> bool {
        if self.charts.is_empty() {
            self.charts_lookup = Some(HashMap::new());
            return true;
        }

        let total_area: f64 = self.charts.iter().map(|x| x.uv_area).sum();
        if total_area == 0.0 {
            return false;
        }

        let maximum_scale = self.maximum_scale(total_area);

        // None of the orders is the best for every scene, so all of them are tried for each scale
        let mut orders = [
            self.sorted_charts(|_, size| size.y),
            self.sorted_charts(|_, size| size.x + size.y),
            self.sorted_charts(|_, size| size.x * size.y),
            self.sorted_charts(|chart, _| (chart.uv_bounds_area * chart.uv_area) as f32),
        ];

        let mut low = 0.0_f32;
        let mut high = maximum_scale;
        let mut scale_guess = maximum_scale * 0.95;

        let mut shrink = 0.9;

        let mut best_scale = 0.0_f32;
        let mut best_placements: Option<Vec<(u32, u32)>> = None;

        let iterations = self.iterations;
        for iteration in 0..iterations {
            if progress(iteration, iterations) {
                return false;
            }

            if let Some(placements) = self.try_pack_at_scale(scale_guess, &mut orders) {
                low = scale_guess;
                best_scale = scale_guess;
                best_placements = Some(placements);
            } else {
                high = scale_guess;
            }

            scale_guess = if best_placements.is_some() {
                (low + high) * 0.5
            } else {
                // still too large, take larger and larger steps until the first one fits
                shrink *= 0.95;
                high * shrink
            };

            if high - low < high * 0.001 {
                break;
            }
        }

        let Some(placements) = best_placements else {
            return false;
        };

        self.packing_scale = best_scale;

        // the last scale that was tried isn't always the best one
        self.limit_chart_sizes(best_scale);
        let collapse = self.collapse_charts;
        let filter_radius = self.filter_radius();
        self.charts
            .par_iter_mut()
            .for_each(|chart| chart.rasterize(best_scale, collapse, filter_radius));

        for (chart, &placement) in self.charts.iter_mut().zip(placements.iter()) {
            chart.placed_offset = placement;
        }
        self.grow_charts();

        let texel_size = self.texel_size();
        for chart in &mut self.charts {
            let (scale, offset) = chart.texel_transform(false);
            for (uv, &base) in chart.uvs.iter_mut().zip(chart.base_uvs.iter()) {
                *uv = (base * scale + offset) * texel_size;
            }
        }

        let mut lookup: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, chart) in self.charts.iter().enumerate() {
            lookup.entry(chart.mesh_id).or_default().push(i);
        }
        self.charts_lookup = Some(lookup);

        true
    }

    /// Charts can't use more area than there is, or be larger than the lightmap. Charts with separate axes can be longer
    /// than it on one of them, otherwise a single one would make all the others smaller. They have as many texels on the
    /// long axis as they would have at the smaller scale.
    fn maximum_scale(&mut self, total_area: f64) -> f32 {
        let resolution = Vec2::new(self.width as f32, self.height as f32);
        let filter_radius = self.filter_radius();

        let mut limit = f32::INFINITY;
        for chart in &mut self.charts {
            let scale = resolution / chart.unscaled_size();
            chart.filter_radius = filter_radius;
            if chart.separate_axes {
                chart.max_size = resolution - chart.filter_texels() as f32;
                limit = limit.min(scale.max_element());
            } else {
                limit = limit.min(scale.min_element());
            }
        }

        // squashed charts use less area, which leaves space for a larger scale
        let mut scale = (self.area / total_area).sqrt() as f32;
        for _ in 0..32 {
            if scale >= limit {
                return limit;
            }
            let mut area = 0.0f64;
            for chart in &self.charts {
                let size = chart.unscaled_size() * scale;
                let squash = (chart.max_size / size).min(Vec2::ONE);
                area += chart.uv_area * scale as f64 * scale as f64 * (squash.x * squash.y) as f64;
            }
            let step = (self.area / area).sqrt() as f32;
            if step < 1.001 {
                break;
            }
            scale *= step;
        }
        scale
    }

    /// Limits the length of the charts with separate axes at this scale, see `maximum_scale`.
    ///
    /// Charts as wide as the lightmap would always cross the ones that are as high as it, so one of both leaves enough
    /// space for the other.
    fn limit_chart_sizes(&mut self, scale: f32) {
        // more than this and the scale is too large
        const MAX_RESERVED: f32 = 0.25;

        let filter_texels = (self.filter_radius() * 2 - 1) as f32;
        let mut max_size = Vec2::new(self.width as f32, self.height as f32) - filter_texels;

        // width of all charts that are too high, and height of the ones that are too wide
        let mut reserved = Vec2::ZERO;
        for chart in &self.charts {
            let size = chart.unscaled_size() * scale;
            if !chart.separate_axes {
                continue;
            }
            if size.y > max_size.y {
                reserved.x += size.x.ceil() + filter_texels;
            }
            if size.x > max_size.x {
                reserved.y += size.y.ceil() + filter_texels;
            }
        }
        if reserved.min_element() > 0.0 {
            let ratio = reserved / max_size;
            let axis = if ratio.x < ratio.y { 0 } else { 1 };
            if ratio[axis] < MAX_RESERVED {
                max_size[axis] -= reserved[axis];
            }
        }

        for chart in &mut self.charts {
            if chart.separate_axes {
                chart.max_size = max_size;
            }
        }
    }

    /// Stretches the placed charts to the size of their footprint, by less than a texel on each axis.
    /// Only if it doesn't need any pixels of other charts, so the packing stays the same.
    fn grow_charts(&mut self) {
        let mut atlas = Bitmap::new(self.width, self.height);
        for chart in &self.charts {
            atlas.paint(&chart.bitmap, chart.placed_offset.0, chart.placed_offset.1);
        }

        let mut previous = Bitmap::empty();
        for chart in &mut self.charts {
            // the ends of these are already in the center of a texel
            if chart.collapsed.any() {
                continue;
            }

            let (x, y) = chart.placed_offset;
            atlas.paint(&chart.bitmap, x, y);

            std::mem::swap(&mut previous, &mut chart.bitmap);
            chart.grow();

            if atlas.overlaps(&chart.bitmap, x, y) {
                chart.grown = false;
                std::mem::swap(&mut previous, &mut chart.bitmap);
            }
            atlas.paint(&chart.bitmap, x, y);
        }
    }

    fn filter_radius(&self) -> u32 {
        if self.bicubic { 2 } else { 1 }
    }

    fn texel_size(&self) -> Vec2 {
        1.0 / Vec2::new(self.width as f32, self.height as f32)
    }

    /// True if any chart of the mesh is collapsed, its uvs for baking are only different then
    pub fn has_collapsed_charts(&self, mesh_id: usize) -> bool {
        let Some(chart_ids) = self.charts_lookup.as_ref().and_then(|x| x.get(&mesh_id)) else {
            return false;
        };
        chart_ids.iter().any(|&i| self.charts[i].collapsed.any())
    }

    /// Single scale/offset for a whole mesh. Only meaningful when the mesh ended up as exactly
    /// one chart (always the case when the mesh was added without splitting). With chart splitting use
    /// `get_mesh_uvs` instead; for meshes with several charts this returns identity.
    ///
    /// See `Chart::texel_transform` for `bake`.
    pub fn get_scale_offset(&self, mesh_id: usize, bake: bool) -> (Vec2, Vec2) {
        let Some(lookup) = &self.charts_lookup else {
            return (Vec2::ONE, Vec2::ZERO);
        };

        let chart = match lookup.get(&mesh_id) {
            Some(ids) if ids.len() == 1 => Some(&self.charts[ids[0]]),
            _ => None,
        };

        match chart {
            Some(chart) => {
                let (scale, offset) = chart.texel_transform(bake);
                let scale = scale * chart.aspect * self.texel_size();
                let offset = offset * self.texel_size() - chart.chart_uv_min * scale;

                (scale, offset)
            }
            None => (Vec2::ONE, Vec2::ZERO),
        }
    }

    /// Number of vertices (= number of UVs) of the mesh that was passed to `add_mesh`.
    pub fn get_mesh_vertex_count(&self, mesh_id: usize) -> Option<usize> {
        self.mesh_vertex_counts.get(&mesh_id).copied()
    }

    /// Writes the packed (atlas-space, 0..1) UVs of a mesh into `out`.
    ///
    /// `out` must have exactly as many elements as the input mesh had vertices, and the
    /// result is index-for-index compatible with the input mesh, so it can be assigned
    /// directly to `mesh.uv`. Works in both modes. Vertices not referenced by any triangle
    /// are written as (0, 0).
    ///
    /// Returns false if `pack` hasn't succeeded yet, the mesh is unknown, or the length
    /// doesn't match. See `Chart::texel_transform` for `bake`.
    pub fn get_mesh_uvs(&self, mesh_id: usize, bake: bool, out: &mut [Vec2]) -> bool {
        let Some(lookup) = &self.charts_lookup else {
            return false;
        };
        let Some(&count) = self.mesh_vertex_counts.get(&mesh_id) else {
            return false;
        };
        if out.len() != count {
            return false;
        }

        out.fill(Vec2::ZERO);

        if let Some(chart_ids) = lookup.get(&mesh_id) {
            for &ci in chart_ids {
                let chart = &self.charts[ci];
                let (scale, offset) = chart.texel_transform(bake);
                for (local, &orig) in chart.vertex_map.iter().enumerate() {
                    out[orig as usize] =
                        (chart.base_uvs[local] * scale + offset) * self.texel_size();
                }
            }
        }

        true
    }

    /// Chart indices from the largest to the smallest `key`, which gets the chart and its unscaled size
    fn sorted_charts(&self, key: impl Fn(&Chart, Vec2) -> f32) -> Vec<u32> {
        let mut keys = Vec::with_capacity(self.charts.len());
        for chart in &self.charts {
            keys.push(key(chart, chart.unscaled_size()));
        }

        let mut order: Vec<u32> = (0..self.charts.len() as u32).collect();
        order.sort_by(|&a, &b| keys[b as usize].total_cmp(&keys[a as usize]));
        order
    }

    /// Returns the offset of each chart
    fn try_pack_at_scale(
        &mut self,
        scale: f32,
        orders: &mut [Vec<u32>],
    ) -> Option<Vec<(u32, u32)>> {
        self.limit_chart_sizes(scale);
        // Moving charts only helps when there are few, with many the small ones fill the gaps anyway
        let retries = if self.charts.len() <= 1000 { 5 } else { 0 };

        let collapse = self.collapse_charts;
        let filter_radius = self.filter_radius();
        self.charts
            .par_iter_mut()
            .for_each(|chart| chart.rasterize(scale, collapse, filter_radius));

        let mut covered = 0;
        for chart in &self.charts {
            covered += chart.bitmap.count_pixels();
        }
        let total = self.width as u64 * self.height as u64;
        if covered > total {
            return None;
        }

        let results: Vec<Option<Vec<(u32, u32)>>> = orders
            .par_iter_mut()
            .map(|order| {
                let mut packing = Packing::new(self.width, self.height, self.charts.len());
                for _ in 0..=retries {
                    let Some(failed) = packing.place_charts(&self.charts, order) else {
                        return Some(packing.placements);
                    };

                    // the scale is far too large if a lot is still missing
                    let mut unplaced = 0;
                    for &chart in &order[failed..] {
                        unplaced += self.charts[chart as usize].bitmap.count_pixels();
                    }
                    if failed == 0 || (self.charts.len() > 100 && unplaced > total / 20) {
                        return None;
                    }

                    // place the chart that didn't fit earlier and try again
                    packing.remove_charts(&self.charts, order, failed / 2);
                    let chart = order.remove(failed);
                    order.insert(failed / 2, chart);
                }
                None
            })
            .collect();

        let placements = results.into_iter().flatten().next()?;
        self.coverage = covered as f32 / total as f32;
        Some(placements)
    }

    /// Part of the lightmap that is used by the charts, including their margin
    pub fn get_coverage(&self) -> f32 {
        self.coverage
    }

    /// Scale of all charts from UVs to texels, before the multipliers of each one.
    /// With a world scale exponent of 1 it's the number of texels per world space unit.
    pub fn get_packing_scale(&self) -> f32 {
        self.packing_scale
    }

    #[cfg(test)]
    pub fn charts(&self) -> &[Chart] {
        &self.charts
    }

    /// All charts drawn where they were placed
    #[cfg(test)]
    pub fn atlas_bitmap(&self) -> Bitmap {
        let mut atlas = Bitmap::new(self.width, self.height);
        for chart in &self.charts {
            atlas.paint(&chart.bitmap, chart.placed_offset.0, chart.placed_offset.1);
        }
        atlas
    }
}

/// Start and length of the longest run of set bits, or of unset ones with `unset`
fn longest_run(words: &[u64], unset: bool) -> (u32, u32) {
    let mut longest = (0, 0);
    let mut run = 0;

    for (i, &word) in words.iter().enumerate() {
        let word_end = (i as u32 + 1) * 64;
        let mut bits = if unset { !word } else { word };
        let mut remaining = 64;

        while remaining > 0 {
            let ones = bits.trailing_ones().min(remaining);
            run += ones;
            if ones == remaining {
                break; // continues in the next word
            }

            if run > longest.1 {
                longest = (word_end - remaining + ones - run, run);
            }
            run = 0;
            bits >>= ones;
            remaining -= ones;

            if bits == 0 {
                break;
            }
            let zeros = bits.trailing_zeros();
            bits >>= zeros;
            remaining -= zeros;
        }
    }

    if run > longest.1 {
        longest = (words.len() as u32 * 64 - run, run);
    }
    longest
}

/// Charts placed in one order
struct Packing {
    atlas: Atlas,
    /// Offset of each chart
    placements: Vec<(u32, u32)>,
    /// How many charts of the order are placed
    placed: usize,
}

impl Packing {
    fn new(width: u32, height: u32, charts: usize) -> Self {
        Self {
            atlas: Atlas::new(width, height),
            placements: vec![(0, 0); charts],
            placed: 0,
        }
    }

    /// Places the remaining charts at the lowest free spot. Returns the position in `order` of the
    /// first one that doesn't fit.
    fn place_charts(&mut self, charts: &[Chart], order: &[u32]) -> Option<usize> {
        // Row of the last chart with the same size, there is usually no space for another one below
        let mut start_rows: HashMap<(u32, u32), u32> = HashMap::new();
        for &index in &order[..self.placed] {
            let bitmap = &charts[index as usize].bitmap;
            let row = self.placements[index as usize].1;
            start_rows.insert((bitmap.width, bitmap.height), row);
        }

        while self.placed < order.len() {
            let index = order[self.placed] as usize;
            let chart = &charts[index];
            let size = (chart.bitmap.width, chart.bitmap.height);
            let start_row = start_rows.get(&size).copied().unwrap_or(0);

            let Some((x, y)) = self.atlas.find_placement(chart, start_row) else {
                return Some(self.placed);
            };

            self.atlas.place(&chart.bitmap, x, y);
            start_rows.insert(size, y);
            self.placements[index] = (x, y);
            self.placed += 1;
        }

        None
    }

    /// Removes the charts that were placed after the first `keep`
    fn remove_charts(&mut self, charts: &[Chart], order: &[u32], keep: usize) {
        for &index in &order[keep..self.placed] {
            let (x, y) = self.placements[index as usize];
            self.atlas.remove(&charts[index as usize].bitmap, x, y);
        }
        self.placed = keep;
    }
}

/// The lightmap while it's being filled with charts
struct Atlas {
    bitmap: Bitmap,
    /// Longest run of free pixels in each row
    free_runs: Vec<u32>,
    /// All rows before this one are full
    first_free_row: u32,
}

impl Atlas {
    fn new(width: u32, height: u32) -> Self {
        Self {
            bitmap: Bitmap::new(width, height),
            free_runs: vec![width; height as usize],
            first_free_row: 0,
        }
    }

    fn remove(&mut self, chart: &Bitmap, x: u32, y: u32) {
        self.bitmap.paint(chart, x, y);

        for row in y..y + chart.height {
            self.free_runs[row as usize] = longest_run(self.bitmap.row(row), true).1;
        }
        self.first_free_row = self.first_free_row.min(y);
    }

    fn place(&mut self, chart: &Bitmap, x: u32, y: u32) {
        self.bitmap.paint(chart, x, y);

        for row in y..y + chart.height {
            self.free_runs[row as usize] = longest_run(self.bitmap.row(row), true).1;
        }
        while self.first_free_row < self.bitmap.height
            && self.free_runs[self.first_free_row as usize] == 0
        {
            self.first_free_row += 1;
        }
    }

    /// First position where the chart doesn't overlap anything, row by row from `start_row`
    fn find_placement(&self, chart: &Chart, start_row: u32) -> Option<(u32, u32)> {
        let (width, height) = (chart.bitmap.width, chart.bitmap.height);
        if width > self.bitmap.width || height > self.bitmap.height {
            return None;
        }

        let start = start_row.max(self.first_free_row);
        let end = self.bitmap.height - height + 1;

        // Small charts are found faster than it takes to start more threads, and most of the others
        // fit close to the first row
        const BLOCK: u32 = 32;
        let first_end = if height < BLOCK {
            end
        } else {
            (start + BLOCK).min(end)
        };
        let placement = self.find_placement_in_rows(chart, start..first_end);
        if placement.is_some() || first_end >= end {
            return placement;
        }

        // the lowest position is always used, so the result doesn't depend on the threads
        let blocks = (end - first_end).div_ceil(BLOCK);
        (0..blocks).into_par_iter().find_map_first(|block| {
            let block_start = first_end + block * BLOCK;
            let block_end = (block_start + BLOCK).min(end);
            self.find_placement_in_rows(chart, block_start..block_end)
        })
    }

    fn find_placement_in_rows(&self, chart: &Chart, rows: Range<u32>) -> Option<(u32, u32)> {
        let height = chart.bitmap.height;
        let max_x = self.bitmap.width - chart.bitmap.width;

        // Chart row that didn't fit last, it's checked first because it probably won't fit again
        let mut last_row = 0;

        for y in rows {
            // Skip the whole row if any row of the chart is wider than the space that is left
            let too_wide =
                |row: u32| self.free_runs[(y + row) as usize] < chart.row_runs[row as usize].1;
            if too_wide(last_row) {
                continue;
            }
            if let Some(row) = (0..height).find(|&row| too_wide(row)) {
                last_row = row;
                continue;
            }

            let mut x = 0;
            while x <= max_x {
                let Some(skip) = self.overlap_skip(&chart.bitmap, x, y, &mut last_row) else {
                    return Some((x, y));
                };

                // move to the next gap with enough space for the row that overlaps
                let (start, length) = chart.row_runs[last_row as usize];
                let from = x + skip + start;
                match self.bitmap.next_free_run(y + last_row, from, length) {
                    Some(free) => x = free - start,
                    None => break,
                }
            }
        }

        None
    }

    /// None if the chart fits, otherwise how far it has to move to get past the overlapping pixels.
    /// `last_row` is set to the chart row that overlaps.
    fn overlap_skip(&self, chart: &Bitmap, x: u32, y: u32, last_row: &mut u32) -> Option<u32> {
        let skip = self.bitmap.row_overlap_skip(chart, *last_row, x, y);
        if skip.is_some() {
            return skip;
        }

        // rows next to each other are similar, checking distant ones first finds an overlap sooner
        const STEP: u32 = 16;
        for first in 0..STEP {
            let mut row = first;
            while row < chart.height {
                let skip = self.bitmap.row_overlap_skip(chart, row, x, y);
                if skip.is_some() {
                    *last_row = row;
                    return skip;
                }
                row += STEP;
            }
        }
        None
    }
}

pub struct Bitmap {
    pub width: u32,
    pub height: u32,
    row_stride: usize,
    pixels: Vec<u64>,
}

impl Bitmap {
    fn new(width: u32, height: u32) -> Self {
        let row_stride = (width as usize + 63) / 64;
        Self {
            width,
            height,
            row_stride,
            pixels: vec![0u64; row_stride * height as usize],
        }
    }

    fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            row_stride: 0,
            pixels: Vec::new(),
        }
    }

    /// Sets the pixels in [start, end)
    #[inline]
    fn fill_row(&mut self, start: u32, end: u32, y: u32) {
        debug_assert!(start < end && end <= self.width && y < self.height);

        let row = y as usize * self.row_stride;
        let first = start as usize / 64;
        let last = (end as usize - 1) / 64;
        let first_mask = u64::MAX << (start % 64);
        let last_mask = u64::MAX >> (63 - (end - 1) % 64);

        if first == last {
            self.pixels[row + first] |= first_mask & last_mask;
            return;
        }

        self.pixels[row + first] |= first_mask;
        self.pixels[row + first + 1..row + last].fill(u64::MAX);
        self.pixels[row + last] |= last_mask;
    }

    /// Charts never overlap, so painting one again at the same place removes it
    fn paint(&mut self, other: &Bitmap, ox: u32, oy: u32) {
        let word_off = ox as usize / 64;
        let shift = ox % 64;

        for cy in 0..other.height {
            let ty = oy + cy;
            if ty >= self.height {
                break;
            }
            let trow = ty as usize * self.row_stride;
            let crow = cy as usize * other.row_stride;

            for cw in 0..other.row_stride {
                let word = other.pixels[crow + cw];
                if word == 0 {
                    continue;
                }

                let tw = trow + word_off + cw;

                if tw < self.pixels.len() {
                    self.pixels[tw] ^= word << shift;
                }
                if shift > 0 {
                    let hi = word >> (64 - shift);
                    if hi != 0 && tw + 1 < self.pixels.len() {
                        self.pixels[tw + 1] ^= hi;
                    }
                }
            }
        }
    }

    #[inline]
    fn row(&self, y: u32) -> &[u64] {
        let start = y as usize * self.row_stride;
        &self.pixels[start..start + self.row_stride]
    }

    fn count_pixels(&self) -> u64 {
        let mut count = 0;
        for word in &self.pixels {
            count += word.count_ones() as u64;
        }
        count
    }

    /// Clears all pixels
    fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.row_stride = (width as usize + 63) / 64;
        self.pixels.clear();
        self.pixels.resize(self.row_stride * height as usize, 0);
    }

    /// Resizes it and sets all pixels
    fn fill(&mut self, width: u32, height: u32) {
        self.resize(width, height);
        for y in 0..height {
            self.fill_row(0, width, y);
        }
    }

    fn rasterize(
        &mut self,
        uvs: &[Vec2],
        indices: &[u32],
        width: u32,
        height: u32,
        filter_radius: u32,
    ) {
        self.resize(width, height);

        for chunk in indices.chunks_exact(3) {
            let a = uvs[chunk[0] as usize];
            let b = uvs[chunk[1] as usize];
            let c = uvs[chunk[2] as usize];
            rasterize_triangle(a, b, c, filter_radius, self);
        }
    }

    #[cfg(test)]
    fn get_pixel(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let wi = y as usize * self.row_stride + x as usize / 64;
        (self.pixels[wi] >> (x % 64)) & 1 != 0
    }

    #[cfg(test)]
    pub fn save_bmp(&self, path: &str) {
        use image::{GrayImage, Luma};
        let img = GrayImage::from_fn(self.width, self.height, |x, y| {
            Luma([if self.get_pixel(x, y) { 255u8 } else { 0u8 }])
        });
        img.save(path).expect("failed to save bitmap");
    }

    #[inline]
    fn next_free(&self, y: u32, from: u32) -> u32 {
        let row = y as usize * self.row_stride;
        let mut wi = from as usize / 64;
        let mut bit = from % 64;
        while wi < self.row_stride {
            let free = (!self.pixels[row + wi] >> bit) << bit;
            if free != 0 {
                return (wi * 64) as u32 + free.trailing_zeros();
            }
            wi += 1;
            bit = 0;
        }
        (self.row_stride * 64) as u32
    }

    /// First set pixel from `from`, or the end of the row
    #[inline]
    fn next_used(&self, y: u32, from: u32) -> u32 {
        let row = self.row(y);
        let mut mask = u64::MAX << (from % 64);
        for i in from as usize / 64..row.len() {
            let used = row[i] & mask;
            if used != 0 {
                return (i * 64) as u32 + used.trailing_zeros();
            }
            mask = u64::MAX;
        }
        (row.len() * 64) as u32
    }

    /// Start of the first gap from `from` with at least `length` free pixels
    fn next_free_run(&self, y: u32, from: u32, length: u32) -> Option<u32> {
        let end = (self.row_stride * 64) as u32;
        let mut start = self.next_free(y, from);
        while start < end {
            let used = self.next_used(y, start);
            if used - start >= length {
                return Some(start);
            }
            start = self.next_free(y, used);
        }
        None
    }

    fn overlaps(&self, other: &Bitmap, ox: u32, oy: u32) -> bool {
        (0..other.height).any(|row| self.row_overlap_skip(other, row, ox, oy).is_some())
    }

    /// If row `cy` of the other bitmap overlaps at this offset, returns the distance to the next free pixel
    #[inline]
    fn row_overlap_skip(&self, other: &Bitmap, cy: u32, ox: u32, oy: u32) -> Option<u32> {
        let word_off = ox as usize / 64;
        let shift = ox % 64;
        let ty = oy + cy;
        let trow = self.row(ty);

        for (cw, &word) in other.row(cy).iter().enumerate() {
            if word == 0 {
                continue;
            }
            let tw = word_off + cw;

            if tw < trow.len() {
                let hit = trow[tw] & (word << shift);
                if hit != 0 {
                    let p = (tw * 64) as u32 + hit.trailing_zeros();
                    return Some(self.next_free(ty, p) - p);
                }
            }
            if shift > 0 && tw + 1 < trow.len() {
                let hit = trow[tw + 1] & (word >> (64 - shift));
                if hit != 0 {
                    let p = (tw * 64) as u32 + 64 + hit.trailing_zeros();
                    return Some(self.next_free(ty, p) - p);
                }
            }
        }
        None
    }
}

/// Sets all pixels that filtering reads anywhere on the triangle
#[inline(always)]
fn rasterize_triangle(a: Vec2, b: Vec2, c: Vec2, filter_radius: u32, bm: &mut Bitmap) {
    let filter_radius = filter_radius as f32;
    let border = filter_radius - 0.5;
    let min_x = a.x.min(b.x).min(c.x);
    let max_x = a.x.max(b.x).max(c.x);
    let min_y = a.y.min(b.y).min(c.y);
    let max_y = a.y.max(b.y).max(c.y);

    let tri_min_x = ((min_x - border).floor() as i32).max(0) as u32;
    let tri_max_x = ((max_x + border).ceil() as i32).min(bm.width as i32).max(0) as u32;
    let tri_min_y = ((min_y - border).floor() as i32).max(0) as u32;
    let tri_max_y = ((max_y + border).ceil() as i32).min(bm.height as i32).max(0) as u32;

    let extent = (max_x - min_x).max(max_y - min_y).max(1.0);
    // More than the rounding error of the UVs, but a lot less than a visible filtering weight at 8k
    let eps = 1e-6 * extent;

    // A pixel is covered if the square around its center with the filter radius overlaps the triangle, that's 2x2 texels
    // for bilinear and 4x4 for bicubic filtering.
    // Each axis limits the centers in a row to an interval, so whole rows can be filled at once.
    // Doubles, because floats lose pixels at the edges of large charts.
    let (a, b, c, eps) = (a.as_dvec2(), b.as_dvec2(), c.as_dvec2(), eps as f64);
    let filter_radius = filter_radius as f64;
    let mut axes = [(DVec2::ZERO, 0.0, 0.0); 4];
    for (i, axis) in [DVec2::X, (b - a).perp(), (c - b).perp(), (a - c).perp()]
        .into_iter()
        .enumerate()
    {
        let (pa, pb, pc) = (a.dot(axis), b.dot(axis), c.dot(axis));
        let radius = (axis.x.abs() + axis.y.abs()) * filter_radius - eps;
        let min = pa.min(pb).min(pc) - radius;
        let max = pa.max(pb).max(pc) + radius;
        axes[i] = (axis, min, max);
    }

    for py in tri_min_y..tri_max_y {
        let center_y = py as f64 + 0.5;
        if center_y <= min_y as f64 - filter_radius + eps
            || center_y >= max_y as f64 + filter_radius - eps
        {
            continue;
        }

        let mut start = tri_min_x as f64;
        let mut end = tri_max_x as f64;
        for (axis, min, max) in &axes {
            let offset = axis.y * center_y;
            let (min, max) = (min - offset, max - offset);

            if axis.x == 0.0 {
                if min >= 0.0 || max <= 0.0 {
                    end = 0.0;
                }
                continue;
            }

            let x0 = min / axis.x;
            let x1 = max / axis.x;
            // first pixel center past the lower end, first one not before the upper end
            start = start.max((x0.min(x1) - 0.5).floor() + 1.0);
            end = end.min((x0.max(x1) - 0.5).ceil());
        }

        if start < end {
            bm.fill_row(start as u32, end as u32, py);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_create(
    width: u32,
    height: u32,
    iterations: u32,
    split_charts: bool,
    collapse_charts: bool,
    bicubic: bool,
    world_scale_exponent: f32,
) -> *mut UVPacker {
    let mut packer = UVPacker::new(
        width,
        height,
        iterations,
        split_charts,
        world_scale_exponent,
    );
    packer.collapse_charts = collapse_charts;
    packer.bicubic = bicubic;
    Box::into_raw(Box::new(packer))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_add_mesh(
    handle: *mut UVPacker,
    positions: *const Vec3,
    position_count: u32,
    uvs: *const Vec2,
    uv_count: u32,
    indices: *const u32,
    index_count: u32,
    scale_multiplier: f32,
    mesh_id: u32,
) {
    let positions =
        unsafe { slice::from_raw_parts(positions as *const Vec3, position_count as usize) };
    let uvs = unsafe { slice::from_raw_parts(uvs as *const Vec2, uv_count as usize) };
    let indices = unsafe { slice::from_raw_parts(indices, index_count as usize) };

    let packer = unsafe { &mut *handle };

    packer.add_mesh(
        positions,
        uvs,
        indices,
        scale_multiplier,
        mesh_id as usize,
        None,
    );
}

/// Same as `uvpacker_add_mesh`, with a per-mesh override of the packer's `split_charts`:
/// `split_mode` 0 = packer default, 1 = scale/offset (whole mesh is one chart), 2 = split charts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_add_mesh_ex(
    handle: *mut UVPacker,
    positions: *const Vec3,
    position_count: u32,
    uvs: *const Vec2,
    uv_count: u32,
    indices: *const u32,
    index_count: u32,
    scale_multiplier: f32,
    mesh_id: u32,
    split_mode: u32,
) {
    let positions =
        unsafe { slice::from_raw_parts(positions as *const Vec3, position_count as usize) };
    let uvs = unsafe { slice::from_raw_parts(uvs as *const Vec2, uv_count as usize) };
    let indices = unsafe { slice::from_raw_parts(indices, index_count as usize) };

    let packer = unsafe { &mut *handle };

    let split = match split_mode {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    };

    packer.add_mesh(
        positions,
        uvs,
        indices,
        scale_multiplier,
        mesh_id as usize,
        split,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_pack(handle: *mut UVPacker) -> bool {
    let packer = unsafe { &mut *handle };
    packer.pack()
}

/// Called on the calling thread at the start of every iteration. Return true to cancel.
pub type UVPackerProgressCallback = extern "C" fn(iteration: u32, iteration_count: u32) -> bool;

/// Same as `uvpacker_pack`, reporting progress through `callback` (may be null).
/// Returns false if packing failed or was cancelled by the callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_pack_progress(
    handle: *mut UVPacker,
    callback: Option<UVPackerProgressCallback>,
) -> bool {
    let packer = unsafe { &mut *handle };
    match callback {
        Some(callback) => packer.pack_with_progress(&mut |i, ic| callback(i, ic)),
        None => packer.pack(),
    }
}

#[repr(C)]
pub struct ScaleOffset {
    pub scale: Vec2,
    pub offset: Vec2,
}

/// Only valid for meshes that were packed as a single chart (added without splitting).
/// With chart splitting use `uvpacker_get_mesh_uvs`.
/// Collapsed charts have an area with `bake`, the lightmap has to be baked with those.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_scale_offset(
    handle: *mut UVPacker,
    chart: u32,
    bake: bool,
) -> ScaleOffset {
    let packer = unsafe { &mut *handle };

    let (scale, offset) = packer.get_scale_offset(chart as usize, bake);

    ScaleOffset { scale, offset }
}

/// The UVs for baking are only different if this returns true
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_has_collapsed_charts(
    handle: *mut UVPacker,
    mesh_id: u32,
) -> bool {
    if handle.is_null() {
        return false;
    }

    let packer = unsafe { &*handle };
    packer.has_collapsed_charts(mesh_id as usize)
}

/// Returns the vertex count of the mesh registered under `mesh_id` (0 if unknown).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_mesh_vertex_count(
    handle: *mut UVPacker,
    mesh_id: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }

    let packer = unsafe { &*handle };
    packer.get_mesh_vertex_count(mesh_id as usize).unwrap_or(0) as u32
}

/// Fills `out_uvs` (length `out_count`, must equal the mesh's vertex count) with the packed
/// UVs, index-compatible with the input mesh. Works in both modes.
/// Collapsed charts have an area with `bake`, the lightmap has to be baked with those.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_mesh_uvs(
    handle: *mut UVPacker,
    mesh_id: u32,
    bake: bool,
    out_uvs: *mut Vec2,
    out_count: u32,
) -> bool {
    if handle.is_null() || out_uvs.is_null() {
        return false;
    }

    let packer = unsafe { &*handle };
    let out = unsafe { slice::from_raw_parts_mut(out_uvs, out_count as usize) };

    packer.get_mesh_uvs(mesh_id as usize, bake, out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_coverage(handle: *mut UVPacker) -> f32 {
    if handle.is_null() {
        return 0.0;
    }

    let packer = unsafe { &*handle };
    packer.get_coverage()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_packing_scale(handle: *mut UVPacker) -> f32 {
    if handle.is_null() {
        return 0.0;
    }

    let packer = unsafe { &*handle };
    packer.get_packing_scale()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_destroy(handle: *mut UVPacker) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{EulerRot, Quat};

    /// Weights of the texels around `p` on one axis, the first one is at `floor(p) - filter_radius + 1`
    fn filter_weights(p: f64, bicubic: bool) -> Vec<f64> {
        let f = p - p.floor();
        if !bicubic {
            return vec![1.0 - f, f];
        }
        // cubic B-spline
        (0..4)
            .map(|i| match (i as f64 - 1.0 - f).abs() {
                d if d < 1.0 => (4.0 - 6.0 * d * d + 3.0 * d * d * d) / 6.0,
                d => (2.0 - d).max(0.0).powi(3) / 6.0,
            })
            .collect()
    }

    /// Finds the texels filtering reads for each chart from the packed UVs, no texel can be used by two charts
    #[test]
    fn packer_charts_never_share_texels() {
        const SIZE: i32 = 256;

        let mut seed = 7u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32
        };

        for (charts_count, collapse, bicubic) in [
            (1, false, false),
            (2, false, false),
            (7, false, false),
            (40, false, false),
            (300, false, false),
            (1500, false, false),
            (2, true, false),
            (40, true, false),
            (300, true, false),
            (1500, true, false),
            (1, false, true),
            (2, false, true),
            (7, false, true),
            (40, false, true),
            (300, false, true),
            (1500, false, true),
            (2, true, true),
            (40, true, true),
            (300, true, true),
            (1500, true, true),
        ] {
            let mut packer = UVPacker::new(SIZE as u32, SIZE as u32, 10, false, 0.0);
            packer.collapse_charts = collapse;
            packer.bicubic = bicubic;
            for mesh_id in 0..charts_count {
                // triangle fans, so there are concave charts with space for others inside
                let mut size = Vec2::new(0.1 + random(), 0.1 + random() * random() * 3.0);
                if collapse && mesh_id % 4 != 0 {
                    // vertical and horizontal strips, and small charts
                    let small = 0.0001 + 0.01 * random();
                    if mesh_id % 4 != 1 {
                        size.x = small;
                    }
                    if mesh_id % 4 != 2 {
                        size.y = small;
                    }
                }
                let mut uvs = vec![size * 0.5];
                let mut indices = Vec::new();
                for i in 0..9 {
                    let angle = i as f32 / 9.0 * std::f32::consts::TAU;
                    let radius = 0.1 + 0.4 * random();
                    uvs.push(size * (0.5 + Vec2::from_angle(angle) * radius));
                    indices.extend([0, 1 + i, 1 + (i + 1) % 9]);
                }
                let positions = vec![Vec3::ZERO; uvs.len()];
                packer.add_mesh(&positions, &uvs, &indices, 1.0, mesh_id, None);
            }
            assert!(packer.pack());

            if collapse {
                for collapsed in [BVec2::new(true, false), BVec2::new(false, true), BVec2::TRUE] {
                    let found = packer.charts().iter().any(|x| x.collapsed == collapsed);
                    assert!(found || charts_count < 40, "{collapsed} is not tested");
                }
            }

            let mut owners = vec![usize::MAX; (SIZE * SIZE) as usize];
            for chart in packer.charts() {
                for triangle in chart.indices.chunks_exact(3) {
                    let [a, b, c] =
                        [0, 1, 2].map(|i| chart.uvs[triangle[i] as usize].as_dvec2() * SIZE as f64);
                    assert!(a.min(b).min(c).min_element() >= 0.0);
                    assert!(a.max(b).max(c).max_element() <= SIZE as f64);

                    const STEPS: usize = 24;
                    for i in 0..=STEPS {
                        for j in 0..=STEPS - i {
                            let (u, v) = (i as f64 / STEPS as f64, j as f64 / STEPS as f64);
                            let p = a + (b - a) * u + (c - a) * v - 0.5;

                            let weights_x = filter_weights(p.x, bicubic);
                            let weights_y = filter_weights(p.y, bicubic);
                            // not read, or only by rounding error
                            let threshold = if bicubic { 1e-6 } else { 0.001 };
                            let first = p.floor() - (packer.filter_radius() - 1) as f64;
                            for k in 0..weights_x.len() * weights_y.len() {
                                let (kx, ky) = (k % weights_x.len(), k / weights_x.len());
                                if weights_x[kx] * weights_y[ky] < threshold {
                                    continue;
                                }
                                let x = (first.x as i32 + kx as i32).clamp(0, SIZE - 1);
                                let y = (first.y as i32 + ky as i32).clamp(0, SIZE - 1);
                                let owner = &mut owners[(y * SIZE + x) as usize];
                                if *owner == usize::MAX {
                                    *owner = chart.mesh_id;
                                }
                                assert_eq!(*owner, chart.mesh_id, "charts leak at {x} {y}");
                            }
                        }
                    }
                }
            }

            // Baking only writes to texels the chart owns, and to the one that is read if it's collapsed
            for chart in packer.charts() {
                let mut bake_uvs = vec![Vec2::ZERO; chart.uvs.len()];
                assert!(packer.get_mesh_uvs(chart.mesh_id, true, &mut bake_uvs));
                let (scale, offset) = packer.get_scale_offset(chart.mesh_id, true);

                for i in 0..chart.uvs.len() {
                    let uv = chart.uvs[i];
                    let bake_uv = bake_uvs[i];
                    let source = chart.base_uvs[i] + chart.chart_uv_min;
                    let error = (source * scale + offset - bake_uv).abs().max_element();
                    assert!(error * (SIZE as f32) < 0.02, "wrong scale offset, {error}");

                    for axis in 0..2 {
                        if !chart.collapsed.test(axis) {
                            assert_eq!(uv[axis], bake_uv[axis]);
                            continue;
                        }
                        let texel = uv[axis] * SIZE as f32 - 0.5;
                        assert_eq!(texel, texel.round());
                        let bake_texel = bake_uv[axis] * SIZE as f32;
                        assert!(bake_texel > texel && bake_texel < texel + 1.0);
                    }
                }

                let mut min = Vec2::MAX;
                let mut max = Vec2::MIN;
                for uv in &bake_uvs {
                    min = min.min(*uv);
                    max = max.max(*uv);
                }
                for axis in 0..2 {
                    if chart.collapsed.test(axis) {
                        let size = (max - min)[axis] * SIZE as f32;
                        assert!((size - 0.875).abs() < 0.01, "size in the bake is {size}");
                    }
                }
            }
        }
    }

    /// No other subtexel offset reads fewer texels, and the chart covers a part of all that are read
    #[test]
    fn packer_smallest_footprint() {
        let quad = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        let mut packer = UVPacker::new(64, 64, 10, false, 0.0);
        packer.add_mesh(&[Vec3::ZERO; 4], &quad, &[0, 1, 2, 0, 2, 3], 1.0, 0, None);
        let chart = &mut packer.charts[0];

        for i in 2..2000 {
            let size = (i / 2) as f32 * 0.013;
            let radius = 1 + i % 2;
            chart.rasterize(size, false, radius);

            let tolerance = FOOTPRINT_EPS * 0.5;
            let mut fewest = i32::MAX;
            for step in 0..200 {
                let start = step as f32 / 200.0;
                let border = radius as i32 - 1;
                let first = (start - 0.5 + tolerance).floor() as i32 - border;
                let last = (start + size - 0.5 - tolerance).ceil() as i32 + border;
                fewest = fewest.min(last - first + 1);
            }

            let bitmap = &chart.bitmap;
            assert_eq!(bitmap.width as i32, fewest, "size {size}");
            assert_eq!(bitmap.count_pixels(), (fewest * fewest) as u64);
            let end = radius as f32 - 0.5;
            assert!(chart.margin().x >= end && chart.margin().x < end + 0.5);

            // both ends in the center of a texel, without reading more of them
            chart.grow();
            assert_eq!(chart.bitmap.width as i32, fewest);
            assert_eq!(chart.bitmap.count_pixels(), (fewest * fewest) as u64);
            assert_eq!(chart.uvs[0], Vec2::splat(end));
            let end = chart.uvs[2] - (fewest as f32 - end);
            assert!(end.abs().max_element() < 1e-4, "ends at {}", chart.uvs[2]);
        }
    }

    /// Large charts can't read texels that aren't in their bitmap, others could be placed there
    #[test]
    fn packer_large_charts_dont_leak() {
        const SIZE: u32 = 8192;

        let mut seed = 7u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32
        };

        let mut packer = UVPacker::new(SIZE, SIZE, 10, false, 0.0);
        for mesh_id in 0..60 {
            // L shapes, the edges inside of the bounds are the difficult ones
            let size = Vec2::new(0.2 + random(), 0.2 + random());
            let corner = Vec2::new(0.2 + 0.6 * random(), 0.2 + 0.6 * random());
            let uvs = [
                Vec2::ZERO,
                Vec2::X,
                Vec2::new(1.0, corner.y),
                Vec2::new(0.0, corner.y),
                corner,
                Vec2::new(corner.x, 1.0),
                Vec2::Y,
            ]
            .map(|uv| uv * size);
            let indices = [0, 1, 2, 0, 2, 3, 3, 4, 5, 3, 5, 6];
            packer.add_mesh(&[Vec3::ZERO; 7], &uvs, &indices, 1.0, mesh_id, None);
        }
        assert!(packer.pack());

        let mut largest_leak = 0.0f64;
        for chart in packer.charts() {
            let placed = DVec2::new(chart.placed_offset.0 as f64, chart.placed_offset.1 as f64);
            for (start, end) in [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (6, 0)] {
                let a = chart.uvs[start].as_dvec2() * SIZE as f64 - placed - 0.5;
                let b = chart.uvs[end].as_dvec2() * SIZE as f64 - placed - 0.5;
                let steps = ((b - a).length() * 2.0) as usize + 1;
                for i in 0..=steps {
                    let p = a + (b - a) * (i as f64 / steps as f64);
                    for offset in [DVec2::ZERO, DVec2::X, DVec2::Y, DVec2::ONE] {
                        let texel = p.floor() + offset;
                        let weight = 1.0 - (p - texel).abs();
                        // negative ones are past the end too
                        if !chart.bitmap.get_pixel(texel.x as i32 as u32, texel.y as i32 as u32) {
                            largest_leak = largest_leak.max(weight.x * weight.y);
                        }
                    }
                }
            }
        }
        // GPUs usually have 8 bits of precision for the filtering weights
        assert!(largest_leak < 1.0 / 256.0, "leak weight {largest_leak}");
    }

    // cargo test --release bench_packer -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_packer() {
        for (name, quads, bicubic) in [
            ("quads", true, false),
            ("quads bicubic", true, true),
            ("fans", false, false),
            ("fans bicubic", false, true),
        ] {
            for (charts_count, size) in [(20, 256), (200, 512), (1500, 512), (1500, 2048), (8000, 1024)] {
                let mut seed = 7u32;
                let mut random = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed >> 8) as f32 / (1 << 24) as f32
                };
                let mut packer = UVPacker::new(size, size, 20, false, 0.0);
                packer.bicubic = bicubic;
                for mesh_id in 0..charts_count {
                    let size = Vec2::new(0.1 + random(), 0.1 + random() * random() * 3.0);
                    let mut uvs = vec![Vec2::ZERO, Vec2::X * size, size, Vec2::Y * size];
                    let mut indices = vec![0, 1, 2, 0, 2, 3];
                    if !quads {
                        uvs = vec![size * 0.5];
                        indices.clear();
                        for i in 0..9 {
                            let angle = i as f32 / 9.0 * std::f32::consts::TAU;
                            let radius = 0.1 + 0.4 * random();
                            uvs.push(size * (0.5 + Vec2::from_angle(angle) * radius));
                            indices.extend([0, 1 + i, 1 + (i + 1) % 9]);
                        }
                    }
                    let positions = vec![Vec3::ZERO; uvs.len()];
                    packer.add_mesh(&positions, &uvs, &indices, 1.0, mesh_id, None);
                }
                let start = std::time::Instant::now();
                assert!(packer.pack());
                let time = start.elapsed().as_millis();

                let mut grown = 0;
                let mut area = 0.0;
                let mut grown_area = 0.0;
                for chart in packer.charts() {
                    let (scale, _) = chart.texel_transform(false);
                    grown += chart.grown as usize;
                    area += chart.uv_area * chart.final_scale as f64 * chart.final_scale as f64;
                    grown_area += chart.uv_area * scale.x as f64 * scale.y as f64;
                }
                println!(
                    "{name} {charts_count} in {size}: scale {:.3} coverage {:.3} {time}ms, {grown} grown, area +{:.1}%",
                    packer.get_packing_scale(),
                    packer.get_coverage(),
                    (grown_area / area - 1.0) * 100.0
                );
            }
        }
    }

    /// Thin charts don't take space from the others
    #[test]
    fn packer_collapse_uses_less_space() {
        let mut scales = [0.0; 2];
        for collapse in [false, true] {
            let mut packer = UVPacker::new(256, 256, 20, false, 0.0);
            packer.collapse_charts = collapse;
            for mesh_id in 0..400 {
                let size = if mesh_id < 10 {
                    Vec2::ONE
                } else {
                    Vec2::new(1.0, 0.001)
                };
                let uvs = [Vec2::ZERO, Vec2::X * size, size, Vec2::Y * size];
                let positions = [Vec3::ZERO; 4];
                packer.add_mesh(&positions, &uvs, &[0, 1, 2, 0, 2, 3], 1.0, mesh_id, None);
            }
            assert!(packer.pack());
            assert_eq!(packer.has_collapsed_charts(0), false);
            assert_eq!(packer.has_collapsed_charts(20), collapse);
            scales[collapse as usize] = packer.get_packing_scale();
            assert_eq!(packer.get_packing_scale(), packer.charts()[0].final_scale);
        }
        println!("scale {} collapsed {}", scales[0], scales[1]);
        assert!(scales[1] > scales[0] * 1.2);
    }

    /// Texels have the same size on both axes, no matter how the uvs are stretched
    #[test]
    fn packer_fixes_stretched_uvs() {
        const SIZE: u32 = 512;

        let mut seed = 7u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32
        };

        let rotation = Quat::from_euler(EulerRot::XYZ, 0.4, 1.1, 2.3);
        let quad = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];

        for split in [false, true] {
            let mut packer = UVPacker::new(SIZE, SIZE, 20, split, 1.0);
            let mut meshes = Vec::new();
            for mesh_id in 0..60 {
                let world_size = Vec2::new(0.5 + 4.0 * random(), 0.5 + 4.0 * random());
                let uv_size = Vec2::new(0.05 + random(), 0.05 + random());
                let uv_offset = Vec2::new(random(), random()) * 3.0 - 1.0;
                let positions = quad.map(|x| rotation * (x * world_size).extend(5.0));
                let uvs = quad.map(|x| x * uv_size + uv_offset);
                packer.add_mesh(&positions, &uvs, &[0, 1, 2, 0, 2, 3], 1.0, mesh_id, None);
                meshes.push((world_size, uvs));
            }
            assert!(packer.pack());

            for (mesh_id, (world_size, source)) in meshes.iter().enumerate() {
                let mut uvs = [Vec2::ZERO; 4];
                assert!(packer.get_mesh_uvs(mesh_id, true, &mut uvs));
                let (scale, offset) = packer.get_scale_offset(mesh_id, true);
                for i in 0..4 {
                    let error = (source[i] * scale + offset - uvs[i]).abs().max_element();
                    assert!(error * (SIZE as f32) < 0.02, "wrong scale offset, {error}");
                }

                // charts grow by less than a texel
                let texels = (uvs[2] - uvs[0]) * SIZE as f32;
                let expected = *world_size * packer.get_packing_scale();
                let error = texels - expected;
                assert!(error.min_element() > -0.02 && error.max_element() < 1.02, "{error}");
            }
        }

        let aspect = |uvs: &[Vec2], positions: &[Vec3], split: bool| {
            let mut indices = Vec::new();
            for i in (0..uvs.len() as u32).step_by(4) {
                indices.extend([0, 1, 2, 0, 2, 3].map(|x| i + x));
            }
            let mut packer = UVPacker::new(SIZE, SIZE, 10, split, 1.0);
            packer.add_mesh(positions, uvs, &indices, 1.0, 0, None);
            packer.charts()[0].aspect
        };

        // not stretched, at any angle
        for i in 0..8 {
            let uvs = quad.map(|x| Vec2::from_angle(i as f32 * 0.3).rotate(x * Vec2::new(3.0, 0.2)));
            let positions = quad.map(|x| (x * Vec2::new(3.0, 0.2)).extend(0.0));
            let aspect = aspect(&uvs, &positions, true);
            assert!((aspect - 1.0).abs().max_element() < 1e-4, "{aspect}");
        }

        // two charts only keep their distance if they are packed separately
        let mut uvs = Vec::new();
        let mut positions = Vec::new();
        for i in 0..2 {
            for x in quad {
                uvs.push(x + i as f32 * 1.1);
                positions.push((x * Vec2::new(4.0, 1.0)).extend(i as f32));
            }
        }
        assert_eq!(aspect(&uvs, &positions, false), Vec2::ONE);
        let split = aspect(&uvs, &positions, true);
        assert!((split - Vec2::new(2.0, 0.5)).abs().max_element() < 1e-4, "{split}");

        // an axis without a size, or no size in the world
        let line = quad.map(|x| x * Vec2::X);
        assert_eq!(aspect(&line, &quad.map(|x| x.extend(0.0)), true), Vec2::ONE);
        assert_eq!(aspect(&quad, &[Vec3::ZERO; 4], true), Vec2::ONE);
    }

    /// A chart that is longer than the lightmap doesn't make the others smaller
    #[test]
    fn packer_squashes_long_charts() {
        const SIZE: u32 = 256;
        let quad = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        let indices = [0, 1, 2, 0, 2, 3];

        for (bicubic, collapse) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut scales = Vec::new();
            for (long, islands) in [(0, 1), (3, 1), (3, 2)] {
                let mut packer = UVPacker::new(SIZE, SIZE, 20, false, 1.0);
                packer.bicubic = bicubic;
                packer.collapse_charts = collapse;
                for mesh_id in 0..50 + long {
                    let is_long = mesh_id >= 50;
                    // on both axes
                    let size = match mesh_id {
                        51 => Vec2::new(0.1, 400.0),
                        _ if is_long => Vec2::new(400.0, 0.1),
                        _ => Vec2::ONE,
                    };
                    let mut uvs = Vec::new();
                    let mut positions = Vec::new();
                    let mut mesh_indices = Vec::new();
                    for i in 0..if is_long { islands } else { 1 } {
                        for x in quad {
                            uvs.push((x + i as f32 * 1.5) * size);
                            positions.push((x * size).extend(i as f32));
                        }
                        mesh_indices.extend(indices.map(|x| x + i * 4));
                    }
                    packer.add_mesh(&positions, &uvs, &mesh_indices, 1.0, mesh_id, None);
                }
                assert!(packer.pack());
                scales.push(packer.get_packing_scale());

                for chart in packer.charts() {
                    let (width, height) = (chart.bitmap.width, chart.bitmap.height);
                    assert!(chart.placed_offset.0 + width <= SIZE);
                    assert!(chart.placed_offset.1 + height <= SIZE);
                    for (uv, base) in chart.uvs.iter().zip(&chart.base_uvs) {
                        assert!(uv.min_element() >= 0.0 && uv.max_element() <= 1.0);
                        let (scale, offset) = packer.get_scale_offset(chart.mesh_id, false);
                        let source = (*base / chart.aspect) + chart.chart_uv_min;
                        let error = (source * scale + offset - *uv).abs().max_element();
                        assert!(error * (SIZE as f32) < 0.02, "wrong scale offset, {error}");
                    }
                    if long > 0 && islands == 1 && chart.mesh_id >= 50 {
                        // all of the lightmap except for the margin and the ones in the other direction
                        let length = (chart.uvs[2] - chart.uvs[0]).max_element() * SIZE as f32;
                        assert!(length > SIZE as f32 - 20.0, "{length}");
                    }
                }
            }
            println!("bicubic {bicubic} collapse {collapse}: scale without long charts {}, with {}, not squashed {}", scales[0], scales[1], scales[2]);
            assert!(scales[1] > scales[0] * 0.85);
            // charts inside of a mesh have to keep their margin
            assert!(scales[2] < 1.0);
        }
    }

    /// A missing pixel lets charts overlap and leak into each other
    #[test]
    fn packer_triangle_covers_every_pixel() {
        const SIZE: u32 = 40;

        let mut seed = 1u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32
        };

        for i in 0..5000 {
            let mut v = [Vec2::ZERO; 3];
            for p in &mut v {
                *p = 1.0 + Vec2::new(random(), random()) * (SIZE - 4) as f32;
                // exact edges and slivers are the difficult cases
                if i % 3 == 0 {
                    *p = p.round();
                }
                if i % 5 == 0 {
                    p.x = 7.0 + random() * 0.01;
                }
            }

            let filter_radius = 1 + i % 2;
            let mut bitmap = Bitmap::new(SIZE, SIZE);
            rasterize_triangle(v[0], v[1], v[2], filter_radius, &mut bitmap);

            let [a, b, c] = v.map(|p| p.as_dvec2());
            let axes = [
                DVec2::X,
                DVec2::Y,
                (b - a).perp(),
                (c - b).perp(),
                (a - c).perp(),
            ];

            for y in 0..SIZE {
                for x in 0..SIZE {
                    let center = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);

                    // smallest overlap of the texel square and the triangle on any axis
                    let mut overlap = f64::MAX;
                    for axis in axes {
                        let (pa, pb, pc) = (a.dot(axis), b.dot(axis), c.dot(axis));
                        let p = center.dot(axis);
                        let radius = (axis.x.abs() + axis.y.abs()) * filter_radius as f64;
                        overlap = overlap.min(p + radius - pa.min(pb).min(pc));
                        overlap = overlap.min(pa.max(pb).max(pc) - p + radius);
                    }

                    let covered = bitmap.get_pixel(x, y);
                    if overlap > 0.001 {
                        assert!(covered, "missing pixel {x} {y} of {v:?}");
                    }
                    if overlap < 0.0 {
                        assert!(!covered, "extra pixel {x} {y} of {v:?}");
                    }
                }
            }
        }
    }

    /// Meshes with overlapping, missing or invalid UVs can't break the packing of the other ones
    #[test]
    fn packer_handles_bad_meshes() {
        let quad = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        let nan = Vec2::splat(f32::NAN);
        let infinite = Vec2::new(f32::INFINITY, 0.5);
        let bad_uvs = [
            // the same quad twice, on top of each other
            vec![
                quad[0], quad[1], quad[2], quad[3], quad[0], quad[1], quad[2], quad[3],
            ],
            vec![Vec2::ZERO; 4],
            vec![Vec2::ZERO, Vec2::X, Vec2::X * 2.0, Vec2::X * 3.0],
            vec![quad[0], nan, quad[2], quad[3]],
            vec![nan; 4],
            vec![quad[0], infinite, quad[2], quad[3]],
            vec![Vec2::ZERO, Vec2::X * 1e30, Vec2::ONE * 1e30, Vec2::Y],
        ];

        for (i, uvs) in bad_uvs.iter().enumerate() {
            for (split, collapse) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut packer = UVPacker::new(128, 128, 10, split, 0.0);
                packer.collapse_charts = collapse;
                for mesh_id in 0..20 {
                    packer.add_mesh(
                        &[Vec3::ZERO; 4],
                        &quad,
                        &[0, 1, 2, 0, 2, 3],
                        1.0,
                        mesh_id,
                        None,
                    );
                }
                let mut indices = vec![0, 1, 2, 0, 2, 3];
                if uvs.len() == 8 {
                    indices.extend([4, 5, 6, 4, 6, 7]);
                }
                let positions = vec![Vec3::ZERO; uvs.len()];
                packer.add_mesh(&positions, uvs, &indices, 1.0, 20, None);

                assert!(packer.pack());

                // the last one is valid, so it's allowed to use all the space
                if i < bad_uvs.len() - 1 {
                    let scale = packer.charts()[0].final_scale;
                    assert!(scale > 10.0, "bad mesh {i} shrinks the others to {scale}");
                }

                let mut atlas = Bitmap::new(128, 128);
                let mut pixels = 0;
                for chart in packer.charts() {
                    pixels += chart.bitmap.count_pixels();
                    atlas.paint(&chart.bitmap, chart.placed_offset.0, chart.placed_offset.1);
                }
                // overlapping pixels would be cleared
                assert_eq!(atlas.count_pixels(), pixels);
            }
        }
    }
}
