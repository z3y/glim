use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

use core::slice;
use glam::{DVec2, Vec2, Vec3};
use std::collections::HashMap;
use std::collections::hash_map::Entry;

pub struct Chart {
    pub uvs: Vec<Vec2>,
    base_uvs: Vec<Vec2>,

    pub indices: Vec<u32>,
    pub mesh_id: usize,
    /// Maps this chart's local vertex index -> vertex index in the original input mesh.
    /// Identity when `split_charts` is off.
    pub vertex_map: Vec<u32>,
    pub uv_area: f64,
    pub uv_bounds_area: f64,
    pub bitmap: Bitmap,

    pub chart_uv_min: Vec2,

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

    #[cfg(test)]
    pub fn bitmap(&self) -> &Bitmap {
        &self.bitmap
    }

    fn offset_uvs(&mut self) {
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
        let source_uv = &self.base_uvs;
        let scaled_uv = &mut self.uvs;
        for i in 0..source_uv.len() {
            scaled_uv[i] = source_uv[i] * packing_scale;
        }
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
    brute_force: bool,
    hole_filling: bool,
    split_charts: bool,
    world_scale_exponent: f32,
    pub target: Option<Bitmap>,
    iterations: u32,
}

impl UVPacker {
    pub fn new(
        width: u32,
        height: u32,
        iterations: u32,
        brute_force: bool,
        hole_filling: bool,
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
            brute_force,
            target: None,
            iterations,
            hole_filling,
            split_charts,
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
    ) -> Chart {
        let mut chart = Chart {
            uvs: uvs.to_vec(),
            base_uvs: Vec::new(),
            indices,
            mesh_id,
            vertex_map,
            uv_area: 0.0,
            uv_bounds_area: 0.0,
            bitmap: Bitmap::empty(),
            placed_offset: (0, 0),
            final_scale: 1.0,
            world_scale_multiplier: 1.0,
            user_scale_multiplier: 1.0,
            chart_uv_min: Vec2::ZERO,
        };

        chart.offset_uvs();

        chart.user_scale_multiplier = user_scale_multiplier;
        chart.base_uvs = chart.uvs.clone();

        let density = chart.calculate_area_multiplier(positions);

        chart.world_scale_multiplier = density.powf(world_scale_exponent);
        chart.uv_area = chart.calculate_uv_area();
        chart.uv_bounds_area = chart.calculate_uv_bounds_area();

        chart
    }

    // todo 2D world scale for meshes where thats possibe (for example a plane)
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
            );
            self.charts.push(chart);
            return;
        }

        let islands = split_into_islands(positions, uvs, indices);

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

        // self.charts.sort_by(|a, b| {
        //     b.uv_area
        //         .partial_cmp(&a.uv_area)
        //         .unwrap_or(std::cmp::Ordering::Equal)
        // });

        // self.charts.sort_by(|a, b| {
        //     b.uv_bounds_area
        //         .partial_cmp(&a.uv_bounds_area)
        //         .unwrap_or(std::cmp::Ordering::Equal)
        // });

        self.charts.sort_by(|a, b| {
            let score_a = a.uv_bounds_area * a.uv_area;
            let score_b = b.uv_bounds_area * b.uv_area;

            score_b
                .partial_cmp(&score_a)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let total_area: f64 = self.charts.iter().map(|x| x.uv_area).sum();
        if total_area == 0.0 {
            return false;
        }

        let maximum_scale = (self.area / total_area).sqrt() as f32;

        let mut low = 0.0_f32;
        let mut high = maximum_scale;
        let mut scale_guess = maximum_scale * 0.75;

        let mut best_scale = 0.0_f32;
        let mut best_placements: Option<Vec<(u32, u32)>> = None;

        let iterations = self.iterations;
        for iteration in 0..iterations {
            if progress(iteration, iterations) {
                return false;
            }

            if let Some(placements) = self.try_pack_at_scale(scale_guess) {
                if scale_guess > best_scale {
                    best_scale = scale_guess;
                    best_placements = Some(placements);
                }
                low = scale_guess;
                scale_guess = (scale_guess + high) * 0.5;
            } else {
                high = scale_guess;
                scale_guess = (low + scale_guess) * 0.5;
            }

            if high - low < 1e-4 {
                break;
            }
        }

        let Some(placements) = best_placements else {
            return false;
        };

        let inv_w = 1.0 / self.width as f32;
        let inv_h = 1.0 / self.height as f32;

        for (chart, &(ox, oy)) in self.charts.iter_mut().zip(placements.iter()) {
            chart.placed_offset = (ox, oy);

            chart.scale_uvs_from_base(best_scale);
            let bm = Bitmap::rasterize(chart);
            chart.bitmap = bm;

            // final_scale already includes user and world scale multipliers
            let s = chart.final_scale;
            for (uv, &base) in chart.uvs.iter_mut().zip(chart.base_uvs.iter()) {
                uv.x = (base.x * s + ox as f32) * inv_w;
                uv.y = (base.y * s + oy as f32) * inv_h;
            }
        }

        let mut lookup: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, chart) in self.charts.iter().enumerate() {
            lookup.entry(chart.mesh_id).or_default().push(i);
        }
        self.charts_lookup = Some(lookup);

        true
    }

    /// Single scale/offset for a whole mesh. Only meaningful when the mesh ended up as exactly
    /// one chart (always the case when the mesh was added without splitting). With chart splitting use
    /// `get_mesh_uvs` instead; for meshes with several charts this returns identity.
    pub fn get_scale_offset(&self, mesh_id: usize) -> (Vec2, Vec2) {
        let Some(lookup) = &self.charts_lookup else {
            return (Vec2::ONE, Vec2::ZERO);
        };

        let chart = match lookup.get(&mesh_id) {
            Some(ids) if ids.len() == 1 => Some(&self.charts[ids[0]]),
            _ => None,
        };

        match chart {
            Some(chart) => {
                let scale = Vec2::new(
                    chart.final_scale / self.width as f32,
                    chart.final_scale / self.height as f32,
                );

                let atlas_offset = Vec2::new(
                    (chart.placed_offset.0 as f32) / self.width as f32,
                    (chart.placed_offset.1 as f32) / self.height as f32,
                );

                let offset = atlas_offset - chart.chart_uv_min * scale;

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
    /// doesn't match.
    pub fn get_mesh_uvs(&self, mesh_id: usize, out: &mut [Vec2]) -> bool {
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
                for (local, &orig) in chart.vertex_map.iter().enumerate() {
                    out[orig as usize] = chart.uvs[local];
                }
            }
        }

        true
    }

    fn try_pack_at_scale(&mut self, scale: f32) -> Option<Vec<(u32, u32)>> {
        let brute_force = self.brute_force;

        self.charts.par_iter_mut().for_each(|chart| {
            chart.scale_uvs_from_base(scale);
            chart.bitmap = Bitmap::rasterize(chart);
        });

        let mut target = Bitmap::new(self.width, self.height);
        let mut placements: Vec<(u32, u32)> = Vec::with_capacity(self.charts.len());

        let mut cursor = (0_u32, 0_u32);
        let mut hole_filling = false;

        for chart in &self.charts {
            let (cw, ch) = (chart.bitmap.width, chart.bitmap.height);

            if cw == 0 || ch == 0 {
                placements.push((0, 0));
                continue;
            }
            if cw > self.width || ch > self.height {
                return None;
            }

            let start = if brute_force { (0, 0) } else { cursor };

            let placed = find_placement(&target, &chart.bitmap, start.0, start.1).or_else(|| {
                if !brute_force && !hole_filling {
                    if self.hole_filling {
                        hole_filling = true;
                        cursor = (0, 0);
                        find_placement(&target, &chart.bitmap, 0, 0)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let (ox, oy) = placed?;

            target.paint(&chart.bitmap, ox, oy);
            placements.push((ox, oy));

            if !brute_force {
                cursor = (ox + cw, oy);
                if cursor.0 >= self.width {
                    cursor = (0, oy + 1);
                }
            }
        }

        self.target = Some(target);

        Some(placements)
    }

    pub fn get_coverage(&self) -> f32 {
        let Some(target) = &self.target else {
            return 0.0;
        };

        let mut occupied = 0u64;

        for word in &target.pixels {
            occupied += word.count_ones() as u64;
        }

        let total = (target.width as u64) * (target.height as u64);

        if total == 0 {
            0.0
        } else {
            occupied as f32 / total as f32
        }
    }

    #[cfg(test)]
    pub fn charts(&self) -> &[Chart] {
        &self.charts
    }
}

fn find_placement(
    target: &Bitmap,
    chart: &Bitmap,
    start_x: u32,
    start_y: u32,
) -> Option<(u32, u32)> {
    if chart.width > target.width || chart.height > target.height {
        return None;
    }

    let max_x = target.width - chart.width;
    let max_y = target.height - chart.height;

    let mut y = start_y;
    let mut x = start_x;

    if y > max_y {
        return None;
    }
    if x > max_x {
        x = 0;
        y += 1;
        if y > max_y {
            return None;
        }
    }

    loop {
        match target.overlap_skip(chart, x, y) {
            None => return Some((x, y)),
            Some(skip) => {
                x += skip;
                if x > max_x {
                    x = 0;
                    y += 1;
                    if y > max_y {
                        return None;
                    }
                }
            }
        }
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
                    self.pixels[tw] |= word << shift;
                }
                if shift > 0 {
                    let hi = word >> (64 - shift);
                    if hi != 0 && tw + 1 < self.pixels.len() {
                        self.pixels[tw + 1] |= hi;
                    }
                }
            }
        }
    }

    fn rasterize(chart: &Chart) -> Self {
        let mut max_x = 0.0_f32;
        let mut max_y = 0.0_f32;
        for uv in &chart.uvs {
            max_x = max_x.max(uv.x);
            max_y = max_y.max(uv.y);
        }

        let width = ((max_x + 1.5).floor() as i32 + 1) as u32;
        let height = ((max_y + 1.5).floor() as i32 + 1) as u32;

        let uv_offset = Vec2::new(1.0, 1.0);

        let mut bm = Self::new(width, height);

        for chunk in chart.indices.chunks_exact(3) {
            let a = chart.uvs[chunk[0] as usize] + uv_offset;
            let b = chart.uvs[chunk[1] as usize] + uv_offset;
            let c = chart.uvs[chunk[2] as usize] + uv_offset;
            rasterize_triangle_bilinear(a, b, c, &mut bm);
        }

        bm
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

    fn overlap_skip(&self, other: &Bitmap, ox: u32, oy: u32) -> Option<u32> {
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
                let col_in_row = (word_off + cw) * 64;

                if tw < self.pixels.len() {
                    let hit = self.pixels[tw] & (word << shift);
                    if hit != 0 {
                        let p = (col_in_row as u32) + hit.trailing_zeros();
                        return Some(self.next_free(ty, p) - p);
                    }
                }
                if shift > 0 {
                    let hi = word >> (64 - shift);
                    if hi != 0 && tw + 1 < self.pixels.len() {
                        let hit = self.pixels[tw + 1] & hi;
                        if hit != 0 {
                            let p = (col_in_row as u32) + 64 + hit.trailing_zeros();
                            return Some(self.next_free(ty, p) - p);
                        }
                    }
                }
            }
        }
        None
    }
}

#[inline(always)]
fn rasterize_triangle_bilinear(a: Vec2, b: Vec2, c: Vec2, bm: &mut Bitmap) {
    let min_x = a.x.min(b.x).min(c.x);
    let max_x = a.x.max(b.x).max(c.x);
    let min_y = a.y.min(b.y).min(c.y);
    let max_y = a.y.max(b.y).max(c.y);

    let tri_min_x = ((min_x - 0.5).floor() as i32).max(0) as u32;
    let tri_max_x = ((max_x + 0.5).ceil() as i32).min(bm.width as i32).max(0) as u32;
    let tri_min_y = ((min_y - 0.5).floor() as i32).max(0) as u32;
    let tri_max_y = ((max_y + 0.5).ceil() as i32).min(bm.height as i32).max(0) as u32;

    let extent = (max_x - min_x).max(max_y - min_y).max(1.0);
    let eps = 1e-5 * extent;

    // A pixel is covered if the 2x2 texel square around it (center +-1) overlaps the triangle.
    // Each axis limits the centers in a row to an interval, so whole rows can be filled at once.
    // Doubles, because floats lose pixels at the edges of large charts.
    let (a, b, c, eps) = (a.as_dvec2(), b.as_dvec2(), c.as_dvec2(), eps as f64);
    let mut axes = [(DVec2::ZERO, 0.0, 0.0); 4];
    for (i, axis) in [DVec2::X, (b - a).perp(), (c - b).perp(), (a - c).perp()]
        .into_iter()
        .enumerate()
    {
        let (pa, pb, pc) = (a.dot(axis), b.dot(axis), c.dot(axis));
        let radius = axis.x.abs() + axis.y.abs() - eps;
        let min = pa.min(pb).min(pc) - radius;
        let max = pa.max(pb).max(pc) + radius;
        axes[i] = (axis, min, max);
    }

    for py in tri_min_y..tri_max_y {
        let center_y = py as f64 + 0.5;
        if center_y <= min_y as f64 - 1.0 + eps || center_y >= max_y as f64 + 1.0 - eps {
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
    brute_force: bool,
    hole_filling: bool,
    split_charts: bool,
    world_scale_exponent: f32,
) -> *mut UVPacker {
    Box::into_raw(Box::new(UVPacker::new(
        width,
        height,
        iterations,
        brute_force,
        hole_filling,
        split_charts,
        world_scale_exponent,
    ))) as *mut UVPacker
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_scale_offset(
    handle: *mut UVPacker,
    chart: u32,
) -> ScaleOffset {
    let packer = unsafe { &mut *handle };

    let (scale, offset) = packer.get_scale_offset(chart as usize);

    ScaleOffset { scale, offset }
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_mesh_uvs(
    handle: *mut UVPacker,
    mesh_id: u32,
    out_uvs: *mut Vec2,
    out_count: u32,
) -> bool {
    if handle.is_null() || out_uvs.is_null() {
        return false;
    }

    let packer = unsafe { &*handle };
    let out = unsafe { slice::from_raw_parts_mut(out_uvs, out_count as usize) };

    packer.get_mesh_uvs(mesh_id as usize, out)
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
pub unsafe extern "C" fn uvpacker_destroy(handle: *mut UVPacker) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

            let mut bitmap = Bitmap::new(SIZE, SIZE);
            rasterize_triangle_bilinear(v[0], v[1], v[2], &mut bitmap);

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
                        let radius = axis.x.abs() + axis.y.abs();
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
}
