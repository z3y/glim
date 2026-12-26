//! CWBVH builder, based on tinybvh's `BVH8_CWBVH::BuildHQ`. Build time is traded for faster rays.
//!
//! Pipeline:
//!   1. SBVH build down to single triangles (binned SAH + spatial splits + unsplitting), parallel
//!   2. Reinsertion, moves subtrees to better places (Meister and Bittner 2018)
//!   3. Compact (depth-first node order, leaf primitive indices in traversal order)
//!   4. Optimal collapse into an 8-wide tree with up to 3 triangles in a leaf (Ylitie et al. 2017)
//!   5. Encode to the compressed wide layout of the same paper
//!
//! Input:  triangles as `[x, y, z, w]` vertices, three per triangle (w is ignored).
//! Output: `nodes` and `triangles` as raw 16-byte blocks, ready to upload.
//!
//! Node layout (5 blocks = 80 bytes per node, node index = block / 5):
//!   bytes  0..12  origin (f32 x3)       bytes 12..15  exponents ex, ey, ez (i8)
//!   byte  15      imask (bit i = child slot i is interior)
//!   bytes 16..20  child base node index (u32)
//!   bytes 20..24  triangle base block index (u32)
//!   bytes 24..32  per-slot meta: interior = (1<<5)|(24+i); leaf = (unary tri count<<5)|tri offset
//!   bytes 32..80  quantized child boxes: lo.x[8], lo.y[8], lo.z[8], hi.x[8], hi.y[8], hi.z[8]
//! Triangle layout (3 blocks per triangle reference): e2, e1, v0 (v0.w = original triangle index bits).

use rayon::prelude::*;

const BVH_FAR: f32 = 1e30;
const BINS: usize = 32;
/// Overlap of the object split relative to the scene above which spatial splits are tried
const MIN_OVERLAP: f32 = 1e-4;
const C_TRAV: f32 = 1.0;
const C_INT: f32 = 1.0;
/// Cost of a triangle test relative to a wide node, for the collapse
const C_PRIM: f32 = 0.3;
const REINSERTION_PASSES: usize = 3;
const MAX_LEAF_TRIS: u32 = 3;

type V3 = [f32; 3];

// ---------------------------------------------------------------------------
// small math helpers (mirror tinybvh's NaN behaviour: `a < b ? a : b`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline(always)]
fn vmin(a: V3, b: V3) -> V3 {
    [fmin(a[0], b[0]), fmin(a[1], b[1]), fmin(a[2], b[2])]
}
#[inline(always)]
fn vmax(a: V3, b: V3) -> V3 {
    [fmax(a[0], b[0]), fmax(a[1], b[1]), fmax(a[2], b[2])]
}
#[inline(always)]
fn vsub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn vert(verts: &[[f32; 4]], i: usize) -> V3 {
    let v = verts[i];
    [v[0], v[1], v[2]]
}
/// Half surface area of an extent. Empty boxes (extent below -BVH_FAR) give 0.
#[inline(always)]
fn halfarea(e: V3) -> f32 {
    if e[0] < -BVH_FAR {
        0.0
    } else {
        e[0] * e[1] + e[1] * e[2] + e[2] * e[0]
    }
}
#[inline(always)]
fn split_cost_sah(r_parent: f32, a_left: f32, n_left: usize, a_right: f32, n_right: usize) -> f32 {
    C_TRAV + C_INT * r_parent * (a_left * n_left as f32 + a_right * n_right as f32)
}
#[inline(always)]
fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

// ---------------------------------------------------------------------------
// data
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Fragment {
    bmin: V3,
    bmax: V3,
    prim: u32,
    clipped: bool,
}

impl Fragment {
    #[inline(always)]
    fn empty(prim: u32, clipped: bool) -> Self {
        Self {
            bmin: [BVH_FAR; 3],
            bmax: [-BVH_FAR; 3],
            prim,
            clipped,
        }
    }
    #[inline(always)]
    fn extend(&mut self, p: V3) {
        self.bmin = vmin(self.bmin, p);
        self.bmax = vmax(self.bmax, p);
    }
}

/// Binary BVH node. Leaf iff `tri_count > 0`.
#[derive(Clone, Copy, Default)]
struct Node {
    bmin: V3,
    bmax: V3,
    left_first: u32,
    tri_count: u32,
}

impl Node {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }
    #[inline(always)]
    fn sa(&self) -> f32 {
        let e = vsub(self.bmax, self.bmin);
        e[0] * e[1] + e[1] * e[2] + e[2] * e[0]
    }
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

pub struct Cwbvh {
    /// 16-byte blocks, 5 per node. Contains raw u32 words (floats stored as bits).
    pub nodes: Vec<[u32; 4]>,
    /// 16-byte blocks, 3 per triangle reference.
    pub triangles: Vec<[u32; 4]>,
    /// Entries the traversal stack needs, at least 1. The traversal pushes at most one node group
    /// per level and the deepest nodes have no interior children, so this is the depth - 1.
    pub stack_size: u32,
}

impl Cwbvh {
    /// Build over `triangles` (three `[x,y,z,w]` vertices per triangle).
    /// Empty input gives an empty BVH.
    pub fn build(triangles: &[[f32; 4]]) -> Self {
        Self::build_with_unsplittable(triangles, |_| false)
    }

    /// Like `build`, but triangles for which `unsplittable(triangle_index)` is true are never
    /// spatially split, so they are referenced by exactly one leaf. Traversal then reports each of
    /// them at most once, which any hit accumulation (transparent shadows) relies on.
    pub fn build_with_unsplittable(
        triangles: &[[f32; 4]],
        unsplittable: impl Fn(u32) -> bool + Sync,
    ) -> Self {
        assert_eq!(
            triangles.len() % 3,
            0,
            "vertex count must be a multiple of 3"
        );
        let tri_count = triangles.len() / 3;
        if tri_count == 0 {
            return Self {
                nodes: Vec::new(),
                triangles: Vec::new(),
                stack_size: 1,
            };
        }
        let mut tree = build_binary(triangles, &unsplittable);
        for _ in 0..REINSERTION_PASSES {
            reinsert(&mut tree.nodes);
        }
        let (mut nodes, prim_idx) = compact(tree.nodes, tree.prims);
        split_leafs(&mut nodes, MAX_LEAF_TRIS);
        let table = collapse(&nodes);
        let (n, t, depth) = encode_cwbvh(&nodes, &table, &prim_idx, triangles);
        Self {
            nodes: n,
            triangles: t,
            stack_size: (depth - 1).max(1),
        }
    }

    /// Number of 16-byte node blocks (what tinybvh calls `usedBlocks`).
    pub fn node_block_count(&self) -> usize {
        self.nodes.len()
    }
    /// Number of triangle references (>= input triangle count when spatial splits happened).
    pub fn triangle_ref_count(&self) -> usize {
        self.triangles.len() / 3
    }
    pub fn nodes_bytes(&self) -> &[u8] {
        blocks_as_bytes(&self.nodes)
    }
    pub fn triangles_bytes(&self) -> &[u8] {
        blocks_as_bytes(&self.triangles)
    }
}

fn blocks_as_bytes(b: &[[u32; 4]]) -> &[u8] {
    // SAFETY: [u32; 4] has no padding and u8 has alignment 1. Layout is little endian on all GPU targets.
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b)) }
}

// ---------------------------------------------------------------------------
// stage 1: SBVH
// ---------------------------------------------------------------------------

/// Cut a fragment in two at `pos` on `axis`. Returns (left, right, ok).
fn split_frag(
    verts: &[[f32; 4]],
    orig: &Fragment,
    axis: usize,
    pos: f32,
) -> (Fragment, Fragment, bool) {
    let mut left = Fragment::empty(orig.prim, true);
    let mut right = left;
    let base = orig.prim as usize * 3;
    let v = [
        vert(verts, base),
        vert(verts, base + 1),
        vert(verts, base + 2),
    ];
    let l = [v[0][axis] <= pos, v[1][axis] <= pos, v[2][axis] <= pos];
    for k in 0..3 {
        if l[k] {
            left.extend(v[k])
        } else {
            right.extend(v[k])
        }
    }
    for k in 0..3 {
        let k2 = (k + 1) % 3;
        if l[k] ^ l[k2] {
            let (a, b) = (v[k], v[k2]);
            let t = (pos - a[axis]) / (b[axis] - a[axis]);
            let mut c = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ];
            c[axis] = pos;
            left.extend(c);
            right.extend(c);
        }
    }
    if orig.clipped {
        left.bmin = vmax(orig.bmin, left.bmin);
        left.bmax = vmin(orig.bmax, left.bmax);
        right.bmin = vmax(orig.bmin, right.bmin);
        right.bmax = vmin(orig.bmax, right.bmax);
    }
    let ok =
        halfarea(vsub(left.bmax, left.bmin)) > 0.0 && halfarea(vsub(right.bmax, right.bmin)) > 0.0;
    (left, right, ok)
}

/// Clip a fragment's triangle to the slab [bmin[axis], bmax[axis]] for spatial binning.
fn clip_frag(
    verts: &[[f32; 4]],
    orig: &Fragment,
    bmin: V3,
    bmax: V3,
    axis: usize,
) -> Option<Fragment> {
    let base = orig.prim as usize * 3;
    let v = [
        vert(verts, base),
        vert(verts, base + 1),
        vert(verts, base + 2),
    ];
    let (lo, hi) = (bmin[axis], bmax[axis]);
    let mut t1 = Fragment::empty(orig.prim, true);
    let mut t2 = t1;
    let edge = |a: V3, b: V3, pos: f32| -> V3 {
        let t = (pos - a[axis]) / (b[axis] - a[axis]);
        let mut c = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ];
        c[axis] = pos;
        c
    };
    let in_lo = [v[0][axis] >= lo, v[1][axis] >= lo, v[2][axis] >= lo];
    let in_hi = [v[0][axis] <= hi, v[1][axis] <= hi, v[2][axis] <= hi];
    for k in 0..3 {
        let k2 = (k + 1) % 3;
        if in_lo[k] {
            t1.extend(v[k]);
        }
        if in_lo[k] ^ in_lo[k2] {
            t1.extend(edge(v[k], v[k2], lo));
        }
        if in_hi[k] {
            t2.extend(v[k]);
        }
        if in_hi[k] ^ in_hi[k2] {
            t2.extend(edge(v[k], v[k2], hi));
        }
    }
    let mut nmin = vmax(t1.bmin, t2.bmin);
    let mut nmax = vmin(t1.bmax, t2.bmax);
    if orig.clipped {
        nmin = vmax(nmin, orig.bmin);
        nmax = vmin(nmax, orig.bmax);
    }
    if halfarea(vsub(nmax, nmin)) > 0.0 {
        Some(Fragment {
            bmin: nmin,
            bmax: nmax,
            prim: orig.prim,
            clipped: true,
        })
    } else {
        None
    }
}

/// Same for the whole build
struct SbvhContext<'a> {
    verts: &'a [[f32; 4]],
    /// These triangles are binned and partitioned whole by their centroid in spatial splits
    unsplittable: &'a (dyn Fn(u32) -> bool + Sync),
    root_area: f32,
    min_dim: V3,
}

/// Binary tree of a part of the scene. Leaves have a single reference unless it can't be split,
/// `left_first`/`tri_count` index into `prims`, which holds *original* triangle indices (a triangle
/// may appear in several leaves when it was split). Node 1 is unused, siblings are at `i ^ 1`.
struct Subtree {
    nodes: Vec<Node>,
    prims: Vec<u32>,
}

struct SbvhBuilder {
    frags: Vec<Fragment>,
    prim_idx: Vec<u32>,
    idx_tmp: Vec<u32>,
    next_frag: usize,
}

struct Split {
    left: Node,
    right: Node,
    left_slice: std::ops::Range<usize>,
    right_slice: std::ops::Range<usize>,
}

impl SbvhBuilder {
    /// `frags` has to be the references of the node, `budget` is how many there can be after splits
    fn new(mut frags: Vec<Fragment>, budget: usize) -> Self {
        let count = frags.len();
        frags.resize(budget, Fragment::default());
        let mut prim_idx = vec![0u32; budget];
        for i in 0..count {
            prim_idx[i] = i as u32;
        }
        Self {
            frags,
            prim_idx,
            idx_tmp: vec![0u32; budget],
            next_frag: count,
        }
    }

    /// Finds the cheapest split and partitions the references in `slice`, None if they can't be split
    fn split(
        &mut self,
        ctx: &SbvhContext,
        node: Node,
        slice: std::ops::Range<usize>,
    ) -> Option<Split> {
        if node.tri_count == 1 {
            return None;
        }

        let first = node.left_first as usize;
        let count = node.tri_count as usize;
        let ext = vsub(node.bmax, node.bmin);

        // ---- object split: binning ----
        let mut bin_min = [[[BVH_FAR; 3]; BINS]; 3];
        let mut bin_max = [[[-BVH_FAR; 3]; BINS]; 3];
        let mut cnt = [[0usize; BINS]; 3];
        let rpd = [
            BINS as f32 / ext[0],
            BINS as f32 / ext[1],
            BINS as f32 / ext[2],
        ];
        for i in 0..count {
            let f = &self.frags[self.prim_idx[first + i] as usize];
            for a in 0..3 {
                let c = ((f.bmin[a] + f.bmax[a]) * 0.5 - node.bmin[a]) * rpd[a];
                let bi = (c as i32).clamp(0, BINS as i32 - 1) as usize;
                bin_min[a][bi] = vmin(bin_min[a][bi], f.bmin);
                bin_max[a][bi] = vmax(bin_max[a][bi], f.bmax);
                cnt[a][bi] += 1;
            }
        }

        // ---- object split: sweep ----
        let no_split = count as f32 * C_INT;
        let mut split_cost = f32::MAX;
        let r_sav = 1.0 / node.sa();
        let (mut best_axis, mut best_pos) = (0usize, 0usize);
        let (mut b_lmin, mut b_lmax, mut b_rmin, mut b_rmax) =
            ([0f32; 3], [0f32; 3], [0f32; 3], [0f32; 3]);
        for a in 0..3 {
            if !(ext[a] > ctx.min_dim[a]) {
                continue;
            }
            let (mut l_bmin, mut l_bmax) = ([[0f32; 3]; BINS - 1], [[0f32; 3]; BINS - 1]);
            let (mut r_bmin, mut r_bmax) = ([[0f32; 3]; BINS - 1], [[0f32; 3]; BINS - 1]);
            let (mut al, mut ar) = ([0f32; BINS - 1], [0f32; BINS - 1]);
            let (mut nl, mut nr) = ([0usize; BINS - 1], [0usize; BINS - 1]);
            let (mut l1, mut l2, mut r1, mut r2) =
                ([BVH_FAR; 3], [-BVH_FAR; 3], [BVH_FAR; 3], [-BVH_FAR; 3]);
            let (mut ln, mut rn) = (0usize, 0usize);
            for i in 0..BINS - 1 {
                l1 = vmin(l1, bin_min[a][i]);
                l_bmin[i] = l1;
                r1 = vmin(r1, bin_min[a][BINS - 1 - i]);
                r_bmin[BINS - 2 - i] = r1;
                l2 = vmax(l2, bin_max[a][i]);
                l_bmax[i] = l2;
                r2 = vmax(r2, bin_max[a][BINS - 1 - i]);
                r_bmax[BINS - 2 - i] = r2;
                ln += cnt[a][i];
                rn += cnt[a][BINS - 1 - i];
                nl[i] = ln;
                nr[BINS - 2 - i] = rn;
                al[i] = if ln == 0 {
                    BVH_FAR
                } else {
                    halfarea(vsub(l2, l1))
                };
                ar[BINS - 2 - i] = if rn == 0 {
                    BVH_FAR
                } else {
                    halfarea(vsub(r2, r1))
                };
            }
            for i in 0..BINS - 1 {
                let c = split_cost_sah(r_sav, al[i], nl[i], ar[i], nr[i]);
                // also skips NaN
                if !(c < split_cost) || nl[i] == 0 || nr[i] == 0 {
                    continue;
                }
                split_cost = c;
                best_axis = a;
                best_pos = i;
                b_lmin = l_bmin[i];
                b_rmin = r_bmin[i];
                b_lmax = l_bmax[i];
                b_rmax = r_bmax[i];
            }
        }

        // ---- spatial split candidates ----
        let mut spatial = false;
        let (mut best_nl, mut best_nr) = (0usize, 0usize);
        let budget = slice.end - slice.start;
        let spatial_overlap = halfarea(vsub(b_lmax, b_rmin)) / ctx.root_area;
        if budget > count && (spatial_overlap > MIN_OVERLAP || split_cost >= no_split) {
            let mut min_split_cost = split_cost.min(no_split); // don't accept a spatial split for minimal gain
            for a in 0..3 {
                if !(ext[a] > ctx.min_dim[a]) {
                    continue;
                }
                let mut sbin_min = [[BVH_FAR; 3]; BINS];
                let mut sbin_max = [[-BVH_FAR; 3]; BINS];
                let mut count_in = [0usize; BINS];
                let mut count_out = [0usize; BINS];
                let plane_dist = ext[a] / (BINS as f32 * 0.9999);
                let r_plane = 1.0 / plane_dist;
                let node_min = node.bmin[a];
                for i in 0..count {
                    let f = self.frags[self.prim_idx[first + i] as usize];
                    if (ctx.unsplittable)(f.prim) {
                        let center = (f.bmin[a] + f.bmax[a]) * 0.5;
                        let bin = (((center - node_min) * r_plane) as i32).clamp(0, BINS as i32 - 1)
                            as usize;
                        count_in[bin] += 1;
                        count_out[bin] += 1;
                        sbin_min[bin] = vmin(sbin_min[bin], f.bmin);
                        sbin_max[bin] = vmax(sbin_max[bin], f.bmax);
                        continue;
                    }
                    let bin1 = (((f.bmin[a] - node_min) * r_plane) as i32).clamp(0, BINS as i32 - 1)
                        as usize;
                    let bin2 = (((f.bmax[a] - node_min) * r_plane) as i32).clamp(0, BINS as i32 - 1)
                        as usize;
                    count_in[bin1] += 1;
                    count_out[bin2] += 1;
                    if bin1 == bin2 {
                        sbin_min[bin1] = vmin(sbin_min[bin1], f.bmin);
                        sbin_max[bin1] = vmax(sbin_max[bin1], f.bmax);
                    } else {
                        for j in bin1..=bin2 {
                            let (mut cmin, mut cmax) = (node.bmin, node.bmax);
                            cmin[a] = node_min + plane_dist * j as f32;
                            cmax[a] = if j == BINS - 1 {
                                node.bmax[a]
                            } else {
                                cmin[a] + plane_dist
                            };
                            if let Some(t) = clip_frag(ctx.verts, &f, cmin, cmax, a) {
                                sbin_min[j] = vmin(sbin_min[j], t.bmin);
                                sbin_max[j] = vmax(sbin_max[j], t.bmax);
                            }
                        }
                    }
                }
                let (mut l_bmin, mut l_bmax) = ([[0f32; 3]; BINS - 1], [[0f32; 3]; BINS - 1]);
                let (mut r_bmin, mut r_bmax) = ([[0f32; 3]; BINS - 1], [[0f32; 3]; BINS - 1]);
                let (mut al, mut ar) = ([0f32; BINS - 1], [0f32; BINS - 1]);
                let (mut nl, mut nr) = ([0usize; BINS - 1], [0usize; BINS - 1]);
                let (mut l1, mut l2, mut r1, mut r2) =
                    ([BVH_FAR; 3], [-BVH_FAR; 3], [BVH_FAR; 3], [-BVH_FAR; 3]);
                let (mut ln, mut rn) = (0usize, 0usize);
                for i in 0..BINS - 1 {
                    l1 = vmin(l1, sbin_min[i]);
                    l_bmin[i] = l1;
                    r1 = vmin(r1, sbin_min[BINS - 1 - i]);
                    r_bmin[BINS - 2 - i] = r1;
                    l2 = vmax(l2, sbin_max[i]);
                    l_bmax[i] = l2;
                    r2 = vmax(r2, sbin_max[BINS - 1 - i]);
                    r_bmax[BINS - 2 - i] = r2;
                    ln += count_in[i];
                    rn += count_out[BINS - 1 - i];
                    al[i] = if ln == 0 {
                        BVH_FAR
                    } else {
                        halfarea(vsub(l2, l1))
                    };
                    ar[BINS - 2 - i] = if rn == 0 {
                        BVH_FAR
                    } else {
                        halfarea(vsub(r2, r1))
                    };
                    nl[i] = ln;
                    nr[BINS - 2 - i] = rn;
                }
                for i in 0..BINS - 1 {
                    let c = split_cost_sah(r_sav, al[i], nl[i], ar[i], nr[i]);
                    if c < min_split_cost && nl[i] + nr[i] < budget && nl[i] > 0 && nr[i] > 0 {
                        spatial = true;
                        min_split_cost = c;
                        split_cost = c;
                        best_axis = a;
                        best_pos = i;
                        b_lmin = l_bmin[i];
                        b_lmax = l_bmax[i];
                        b_rmin = r_bmin[i];
                        b_rmax = r_bmax[i];
                        best_nl = nl[i];
                        best_nr = nr[i];
                        b_lmax[a] = b_rmin[a]; // accurate
                    }
                }
            }
        }

        // ---- partition (double buffered through self.idx_tmp) ----
        let mut a_ptr = slice.start;
        let mut b_ptr = slice.end;
        if spatial {
            let plane_dist = ext[best_axis] / (BINS as f32 * 0.9999);
            let r_plane = 1.0 / plane_dist;
            let node_min = node.bmin[best_axis];
            for i in 0..count {
                let frag_idx = self.prim_idx[first + i] as usize;
                let f = self.frags[frag_idx];
                if (ctx.unsplittable)(f.prim) {
                    // same side as in spatial binning
                    let center = (f.bmin[best_axis] + f.bmax[best_axis]) * 0.5;
                    let bin =
                        (((center - node_min) * r_plane) as i32).clamp(0, BINS as i32 - 1) as usize;
                    if bin <= best_pos {
                        self.idx_tmp[a_ptr] = frag_idx as u32;
                        a_ptr += 1;
                    } else {
                        b_ptr -= 1;
                        self.idx_tmp[b_ptr] = frag_idx as u32;
                    }
                    continue;
                }
                let bin1 = fmax((f.bmin[best_axis] - node_min) * r_plane, 0.0) as u32 as usize;
                let bin2 = fmax((f.bmax[best_axis] - node_min) * r_plane, 0.0) as u32 as usize;
                if bin2 <= best_pos {
                    self.idx_tmp[a_ptr] = frag_idx as u32;
                    a_ptr += 1;
                } else if bin1 > best_pos {
                    b_ptr -= 1;
                    self.idx_tmp[b_ptr] = frag_idx as u32;
                } else {
                    // unsplitting: would adding the whole primitive to one side be cheaper?
                    if best_nr > 1 {
                        let umin = vmin(b_lmin, f.bmin);
                        let umax = vmax(b_lmax, f.bmax);
                        let al = halfarea(vsub(umax, umin));
                        let ar = halfarea(vsub(b_rmax, b_rmin));
                        let c = split_cost_sah(r_sav, al, best_nl, ar, best_nr - 1);
                        if c <= split_cost {
                            best_nr -= 1;
                            split_cost = c;
                            self.idx_tmp[a_ptr] = frag_idx as u32;
                            a_ptr += 1;
                            b_lmin = umin;
                            b_lmax = umax;
                            continue;
                        }
                    }
                    if best_nl > 1 {
                        let umin = vmin(b_rmin, f.bmin);
                        let umax = vmax(b_rmax, f.bmax);
                        let al = halfarea(vsub(b_lmax, b_lmin));
                        let ar = halfarea(vsub(umax, umin));
                        let c = split_cost_sah(r_sav, al, best_nl - 1, ar, best_nr);
                        if c <= split_cost {
                            best_nl -= 1;
                            split_cost = c;
                            b_ptr -= 1;
                            self.idx_tmp[b_ptr] = frag_idx as u32;
                            b_rmin = umin;
                            b_rmax = umax;
                            continue;
                        }
                    }
                    // split the straddler
                    let split_pos = b_lmax[best_axis];
                    let (p1, p2, ok) = split_frag(ctx.verts, &f, best_axis, split_pos);
                    if ok {
                        let new_idx = self.next_frag;
                        self.next_frag += 1;
                        self.frags[frag_idx] = p1;
                        self.idx_tmp[a_ptr] = frag_idx as u32;
                        a_ptr += 1;
                        self.frags[new_idx] = p2;
                        b_ptr -= 1;
                        self.idx_tmp[b_ptr] = new_idx as u32;
                    } else if halfarea(vsub(p1.bmax, p1.bmin)) > 0.0 {
                        self.idx_tmp[a_ptr] = frag_idx as u32;
                        a_ptr += 1;
                    } else {
                        b_ptr -= 1;
                        self.idx_tmp[b_ptr] = frag_idx as u32;
                    }
                }
            }
            // clipping is never fully stable: refresh child bounds from the fragments
            b_lmin = [BVH_FAR; 3];
            b_rmin = [BVH_FAR; 3];
            b_lmax = [-BVH_FAR; 3];
            b_rmax = [-BVH_FAR; 3];
            for &fi in &self.idx_tmp[slice.start..a_ptr] {
                b_lmin = vmin(b_lmin, self.frags[fi as usize].bmin);
                b_lmax = vmax(b_lmax, self.frags[fi as usize].bmax);
            }
            for &fi in &self.idx_tmp[b_ptr..slice.end] {
                b_rmin = vmin(b_rmin, self.frags[fi as usize].bmin);
                b_rmax = vmax(b_rmax, self.frags[fi as usize].bmax);
            }
        } else if split_cost == f32::MAX {
            // all centroids are in the same place, split the list in half
            b_lmin = [BVH_FAR; 3];
            b_rmin = [BVH_FAR; 3];
            b_lmax = [-BVH_FAR; 3];
            b_rmax = [-BVH_FAR; 3];
            for i in 0..count {
                let fr = self.prim_idx[first + i];
                let f = &self.frags[fr as usize];
                if i < count / 2 {
                    self.idx_tmp[a_ptr] = fr;
                    a_ptr += 1;
                    b_lmin = vmin(b_lmin, f.bmin);
                    b_lmax = vmax(b_lmax, f.bmax);
                } else {
                    b_ptr -= 1;
                    self.idx_tmp[b_ptr] = fr;
                    b_rmin = vmin(b_rmin, f.bmin);
                    b_rmax = vmax(b_rmax, f.bmax);
                }
            }
        } else {
            let (rp, nm) = (rpd[best_axis], node.bmin[best_axis]);
            for i in 0..count {
                let fr = self.prim_idx[first + i];
                let f = &self.frags[fr as usize];
                let c = ((f.bmin[best_axis] + f.bmax[best_axis]) * 0.5 - nm) * rp;
                let bi = (c as i32).clamp(0, BINS as i32 - 1) as usize;
                if bi <= best_pos {
                    self.idx_tmp[a_ptr] = fr;
                    a_ptr += 1;
                } else {
                    b_ptr -= 1;
                    self.idx_tmp[b_ptr] = fr;
                }
            }
        }

        let left_count = a_ptr - slice.start;
        let right_count = slice.end - b_ptr;
        if left_count == 0 || right_count == 0 {
            return None;
        }

        // copy back only the two live ranges; the gap between them is dead data
        self.prim_idx[slice.start..a_ptr].copy_from_slice(&self.idx_tmp[slice.start..a_ptr]);
        self.prim_idx[b_ptr..slice.end].copy_from_slice(&self.idx_tmp[b_ptr..slice.end]);

        let mid = (a_ptr + b_ptr) >> 1;
        Some(Split {
            left: Node {
                bmin: b_lmin,
                bmax: b_lmax,
                left_first: slice.start as u32,
                tri_count: left_count as u32,
            },
            right: Node {
                bmin: b_rmin,
                bmax: b_rmax,
                left_first: b_ptr as u32,
                tri_count: right_count as u32,
            },
            left_slice: slice.start..mid,
            right_slice: mid..slice.end,
        })
    }

    fn gather(&self, node: &Node) -> Vec<Fragment> {
        let first = node.left_first as usize;
        let mut frags = Vec::with_capacity(node.tri_count as usize);
        for &i in &self.prim_idx[first..first + node.tri_count as usize] {
            frags.push(self.frags[i as usize]);
        }
        frags
    }
}

/// Large nodes build both children in parallel, the result doesn't depend on the thread count.
fn build_sbvh(ctx: &SbvhContext, frags: Vec<Fragment>, mut root: Node, budget: usize) -> Subtree {
    const PARALLEL_MIN: usize = 4096;
    let count = frags.len();
    let mut builder = SbvhBuilder::new(frags, budget);
    root.left_first = 0;
    root.tri_count = count as u32;

    if count >= PARALLEL_MIN {
        if let Some(split) = builder.split(ctx, root, 0..budget) {
            let left = builder.gather(&split.left);
            let right = builder.gather(&split.right);
            drop(builder);
            let (a, b) = rayon::join(
                || build_sbvh(ctx, left, split.left, split.left_slice.len()),
                || build_sbvh(ctx, right, split.right, split.right_slice.len()),
            );
            return merge(root, a, b);
        }
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(count * 2 + 2);
    nodes.push(root);
    nodes.push(Node::default());
    let mut prims: Vec<u32> = Vec::with_capacity(budget);
    let mut stack: Vec<(usize, std::ops::Range<usize>)> = Vec::with_capacity(128);
    stack.push((0, 0..budget));
    while let Some((node_idx, slice)) = stack.pop() {
        let node = nodes[node_idx];
        match builder.split(ctx, node, slice) {
            Some(split) => {
                let left = nodes.len();
                nodes[node_idx].left_first = left as u32;
                nodes[node_idx].tri_count = 0;
                nodes.push(split.left);
                nodes.push(split.right);
                stack.push((left + 1, split.right_slice));
                stack.push((left, split.left_slice));
            }
            None => {
                nodes[node_idx].left_first = prims.len() as u32;
                let first = node.left_first as usize;
                for &i in &builder.prim_idx[first..first + node.tri_count as usize] {
                    prims.push(builder.frags[i as usize].prim);
                }
            }
        }
    }
    Subtree { nodes, prims }
}

/// Joins two trees under `root`
fn merge(mut root: Node, left: Subtree, right: Subtree) -> Subtree {
    let mut nodes = Vec::with_capacity(left.nodes.len() + right.nodes.len());
    root.left_first = 2;
    root.tri_count = 0;
    nodes.push(root);
    nodes.push(Node::default());
    nodes.push(left.nodes[0]);
    nodes.push(right.nodes[0]);
    nodes.extend_from_slice(&left.nodes[2..]);
    nodes.extend_from_slice(&right.nodes[2..]);

    let right_start = left.nodes.len() + 2; // of its nodes after the root
    for i in 2..nodes.len() {
        let is_right = i == 3 || i >= right_start;
        let node = &mut nodes[i];
        if node.is_leaf() {
            if is_right {
                node.left_first += left.prims.len() as u32;
            }
        } else if is_right {
            node.left_first += right_start as u32 - 2;
        } else {
            node.left_first += 2;
        }
    }
    let mut prims = left.prims;
    prims.extend_from_slice(&right.prims);
    Subtree { nodes, prims }
}

fn build_binary(verts: &[[f32; 4]], unsplittable: &(dyn Fn(u32) -> bool + Sync)) -> Subtree {
    let tri_count = verts.len() / 3;
    let mut root = Node {
        bmin: [BVH_FAR; 3],
        bmax: [-BVH_FAR; 3],
        ..Default::default()
    };
    let mut frags = Vec::with_capacity(tri_count);
    for i in 0..tri_count {
        let mut frag = Fragment::empty(i as u32, false);
        for k in 0..3 {
            frag.extend(vert(verts, i * 3 + k));
        }
        root.bmin = vmin(root.bmin, frag.bmin);
        root.bmax = vmax(root.bmax, frag.bmax);
        frags.push(frag);
    }
    let ext = vsub(root.bmax, root.bmin);
    let ctx = SbvhContext {
        verts,
        unsplittable,
        root_area: halfarea(ext),
        min_dim: [ext[0] * 1e-7, ext[1] * 1e-7, ext[2] * 1e-7],
    };
    let budget = tri_count * 2; // room for split references
    build_sbvh(&ctx, frags, root, budget)
}

// ---------------------------------------------------------------------------
// stage 2: reinsertion
// ---------------------------------------------------------------------------

fn union_area(a: &Node, b: &Node) -> f32 {
    let e = vsub(vmax(a.bmax, b.bmax), vmin(a.bmin, b.bmin));
    e[0] * e[1] + e[1] * e[2] + e[2] * e[0]
}

/// Finds where the subtree `from` has to be moved to lower the area of the tree the most
fn find_target(
    nodes: &[Node],
    parents: &[u32],
    from: usize,
    stack: &mut Vec<(f32, u32)>,
) -> Option<usize> {
    let node = &nodes[from];
    let node_area = node.sa();
    let mut pivot = parents[from] as usize;
    let mut sibling = from ^ 1;
    // area saved by removing the node, so far up to the pivot
    let mut saved = nodes[pivot].sa();
    let mut bounds = nodes[sibling];
    let mut best = saved - union_area(&nodes[sibling], node);
    let mut target = None;
    let first = pivot;
    loop {
        stack.clear();
        stack.push((saved, sibling as u32));
        while let Some((saved, to)) = stack.pop() {
            if saved - node_area <= best {
                continue;
            }
            let other = &nodes[to as usize];
            let gain = saved - union_area(other, node);
            if gain > best {
                best = gain;
                target = Some(to as usize);
            }
            if !other.is_leaf() {
                let below = gain + other.sa();
                stack.push((below, other.left_first));
                stack.push((below, other.left_first + 1));
            }
        }
        if pivot == 0 {
            break;
        }
        if pivot != first {
            bounds.bmin = vmin(bounds.bmin, nodes[sibling].bmin);
            bounds.bmax = vmax(bounds.bmax, nodes[sibling].bmax);
            saved += nodes[pivot].sa() - bounds.sa();
        }
        sibling = pivot ^ 1;
        pivot = parents[pivot] as usize;
    }
    target
}

/// Moves subtrees to better places in the finished tree, which the top down build can't find.
/// Meister and Bittner 2018, but the moves are applied one after another.
fn reinsert(nodes: &mut [Node]) {
    let mut parents = vec![0u32; nodes.len()];
    let mut order: Vec<(f32, u32)> = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        if i == 1 {
            continue;
        }
        if !nodes[i].is_leaf() {
            parents[nodes[i].left_first as usize] = i as u32;
            parents[nodes[i].left_first as usize + 1] = i as u32;
        }
        if i > 1 {
            order.push((nodes[i].sa(), i as u32));
        }
    }
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    // most nodes are already in the best place, find those in parallel
    let candidates: Vec<u32> = {
        let nodes = &*nodes;
        let parents = &parents;
        order
            .par_iter()
            .with_min_len(256)
            .map_init(
                || Vec::with_capacity(256),
                |stack, &(_, from)| {
                    let can_move = parents[from as usize] != 0
                        && find_target(nodes, parents, from as usize, stack).is_some();
                    if can_move { from } else { 0 }
                },
            )
            .filter(|&from| from != 0)
            .collect()
    };

    // the tree changes with every move, so the target has to be searched again
    let mut stack = Vec::with_capacity(256);
    for from in candidates {
        let from = from as usize;
        if parents[from] == 0 {
            continue; // children of the root
        }
        let Some(to) = find_target(nodes, &parents, from, &mut stack) else {
            continue;
        };
        // the sibling replaces the parent, its slot gets the target and the target becomes the
        // new parent of both
        let sibling = from ^ 1;
        let parent = parents[from] as usize;
        let sibling_node = nodes[sibling];
        let target_node = nodes[to];
        nodes[parent] = sibling_node;
        nodes[sibling] = target_node;
        nodes[to] = Node {
            left_first: (from & !1) as u32,
            tri_count: 0,
            ..target_node
        };
        for i in [parent, sibling] {
            if !nodes[i].is_leaf() {
                parents[nodes[i].left_first as usize] = i as u32;
                parents[nodes[i].left_first as usize + 1] = i as u32;
            }
        }
        parents[from] = to as u32;
        parents[sibling] = to as u32;
        for start in [to, parent] {
            let mut i = start;
            loop {
                if !nodes[i].is_leaf() {
                    let l = nodes[i].left_first as usize;
                    let bmin = vmin(nodes[l].bmin, nodes[l + 1].bmin);
                    let bmax = vmax(nodes[l].bmax, nodes[l + 1].bmax);
                    if i != start && bmin == nodes[i].bmin && bmax == nodes[i].bmax {
                        break; // nothing changes above
                    }
                    nodes[i].bmin = bmin;
                    nodes[i].bmax = bmax;
                }
                if i == 0 {
                    break;
                }
                i = parents[i] as usize;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// stage 3: compact
// ---------------------------------------------------------------------------

/// Rebuild the node pool in depth-first order (children adjacent) and the index array in leaf order.
fn compact(old: Vec<Node>, prim_idx: Vec<u32>) -> (Vec<Node>, Vec<u32>) {
    if old[0].is_leaf() {
        let n = old[0].tri_count as usize;
        return (old, prim_idx[..n].to_vec());
    }
    let mut tmp = vec![Node::default(); old.len()];
    tmp[0] = old[0];
    tmp[1] = old[1];
    let mut idx: Vec<u32> = Vec::with_capacity(prim_idx.len());
    let mut new_ptr = 2usize;
    let mut node_idx = 0usize;
    let mut stack: Vec<usize> = Vec::with_capacity(128);
    loop {
        let node = tmp[node_idx];
        if node.is_leaf() {
            tmp[node_idx].left_first = idx.len() as u32;
            let f = node.left_first as usize;
            idx.extend_from_slice(&prim_idx[f..f + node.tri_count as usize]);
            match stack.pop() {
                None => break,
                Some(n) => node_idx = n,
            }
        } else {
            let l = node.left_first as usize;
            tmp[new_ptr] = old[l];
            tmp[new_ptr + 1] = old[l + 1];
            tmp[node_idx].left_first = new_ptr as u32;
            stack.push(new_ptr + 1);
            node_idx = new_ptr;
            new_ptr += 2;
        }
    }
    tmp.truncate(new_ptr);
    (tmp, idx)
}

// ---------------------------------------------------------------------------
// stage 3: split leaves that could not be split to single triangles
// ---------------------------------------------------------------------------

/// Split every leaf with more than `max_prims` references into a chain of smaller leaves.
/// Children inherit the parent's bounds (same as tinybvh).
fn split_leafs(nodes: &mut Vec<Node>, max_prims: u32) {
    let mut stack: Vec<u32> = Vec::with_capacity(64);
    let mut node_idx = 0usize;
    loop {
        let node = nodes[node_idx];
        if node.is_leaf() {
            if node.tri_count > max_prims {
                let n = nodes.len();
                let mut left = node;
                let mut right = node;
                right.left_first = node.left_first + max_prims;
                right.tri_count = node.tri_count - max_prims;
                left.tri_count = max_prims;
                nodes.push(left);
                nodes.push(right);
                nodes[node_idx].left_first = n as u32;
                nodes[node_idx].tri_count = 0;
            } else {
                match stack.pop() {
                    None => break,
                    Some(i) => node_idx = i as usize,
                }
            }
        } else {
            node_idx = node.left_first as usize;
            stack.push(node.left_first + 1);
        }
    }
}

// ---------------------------------------------------------------------------
// stage 4: collapse binary -> 8-wide
// ---------------------------------------------------------------------------

/// Cheapest ways to turn the subtree of a binary node into wide nodes, Ylitie et al. 2017 section 3.
#[derive(Clone, Copy, Default)]
struct Collapse {
    /// `cost[i]`: SAH cost of the subtree if it takes up to `i + 1` child slots of the wide node above
    cost: [f32; 7],
    /// `split[i]`: how many of the `i + 1` slots go to the left child. 0: it's cheaper with one slot less
    split: [u8; 7],
    /// Same for all 8 slots of the wide node made from this node
    node_split: u8,
    first_tri: u32,
    tri_count: u32,
    is_leaf: bool,
}

fn collapse(nodes: &[Node]) -> Vec<Collapse> {
    let mut table = vec![Collapse::default(); nodes.len()];
    // children always come after their parent
    for i in (0..nodes.len()).rev() {
        if i == 1 {
            continue;
        }
        let node = &nodes[i];
        let area = node.sa();
        let mut c = Collapse::default();
        if node.is_leaf() {
            c.first_tri = node.left_first;
            c.tri_count = node.tri_count;
            c.is_leaf = true;
            c.cost = [area * node.tri_count as f32 * C_PRIM; 7];
            table[i] = c;
            continue;
        }

        let left = &table[node.left_first as usize];
        let right = &table[node.left_first as usize + 1];
        c.first_tri = left.first_tri;
        c.tri_count = left.tri_count + right.tri_count;

        // cheapest way to share `slots` between both children
        let distribute = |slots: usize| {
            let mut best = (f32::MAX, 1);
            for l in 1..slots {
                let r = slots - l;
                if l > 7 || r > 7 {
                    continue;
                }
                let cost = left.cost[l - 1] + right.cost[r - 1];
                if cost < best.0 {
                    best = (cost, l as u8);
                }
            }
            best
        };

        let (cost, split) = distribute(8);
        c.node_split = split;
        c.cost[0] = cost + area;
        if c.tri_count <= MAX_LEAF_TRIS {
            let leaf_cost = area * c.tri_count as f32 * C_PRIM;
            if leaf_cost <= c.cost[0] {
                c.cost[0] = leaf_cost;
                c.is_leaf = true;
            }
        }
        for slots in 2..=7 {
            let (cost, split) = distribute(slots);
            if cost < c.cost[slots - 2] {
                c.cost[slots - 1] = cost;
                c.split[slots - 1] = split;
            } else {
                c.cost[slots - 1] = c.cost[slots - 2];
            }
        }
        table[i] = c;
    }
    table
}

/// Writes the binary nodes that become the children of the wide node made from `root` and returns
/// their count.
fn wide_children(
    nodes: &[Node],
    table: &[Collapse],
    root: usize,
    children: &mut [usize; 8],
) -> usize {
    // a root leaf needs an extra level, the encoder only handles interior nodes
    if nodes[root].is_leaf() {
        children[0] = root;
        return 1;
    }
    let mut count = 0;
    let mut stack = [(0usize, 0u8); 8];
    let left = nodes[root].left_first as usize;
    let split = table[root].node_split;
    stack[0] = (left + 1, 8 - split);
    stack[1] = (left, split);
    let mut stack_len = 2;
    while stack_len > 0 {
        stack_len -= 1;
        let (node, mut slots) = stack[stack_len];
        while slots > 1 && table[node].split[slots as usize - 1] == 0 {
            slots -= 1;
        }
        if slots == 1 {
            children[count] = node;
            count += 1;
            continue;
        }
        let left = nodes[node].left_first as usize;
        let split = table[node].split[slots as usize - 1];
        stack[stack_len] = (left + 1, slots - split);
        stack[stack_len + 1] = (left, split);
        stack_len += 2;
    }
    count
}

/// Assigns each child to a slot, lowest cost first. `result[child]` is the slot.
fn assign_slots(cost: &[[f32; 8]; 8], count: usize) -> [usize; 8] {
    let mut result = [usize::MAX; 8];
    let mut used = [false; 8];
    for _ in 0..count {
        let mut best_cost = f32::INFINITY;
        let mut best = (0, 0);
        for slot in 0..8 {
            for child in 0..count {
                if used[slot] || result[child] != usize::MAX {
                    continue;
                }
                if cost[slot][child] < best_cost {
                    best_cost = cost[slot][child];
                    best = (slot, child);
                }
            }
        }
        // no finite cost, take anything that is left
        if best_cost == f32::INFINITY {
            for i in 0..8 {
                if !used[i] {
                    best.0 = i;
                }
                if i < count && result[i] == usize::MAX {
                    best.1 = i;
                }
            }
        }
        used[best.0] = true;
        result[best.1] = best.0;
    }
    result
}

// ---------------------------------------------------------------------------
// stage 5: CWBVH encoding
// ---------------------------------------------------------------------------

/// Shared exponent such that `extent / 2^e <= 255`. tinybvh uses `ceil(log2(extent / 255))`; this
/// additionally guards rounding (which could push the top quantized value to 256 and wrap),
/// degenerate extents and the representable exponent range.
fn quant_exp(extent: f32) -> i32 {
    if !(extent > 0.0) || !extent.is_finite() {
        return 0;
    }
    let mut e = ((extent / 255.0).log2().ceil() as i32).clamp(-126, 127);
    while e < 127 && extent > 255.0 * pow2(e) {
        e += 1;
    }
    e
}

/// Returns the nodes, the triangles and the number of levels in the tree.
fn encode_cwbvh(
    binary: &[Node],
    table: &[Collapse],
    prim_idx: &[u32],
    verts: &[[f32; 4]],
) -> (Vec<[u32; 4]>, Vec<[u32; 4]>, u32) {
    let mut nodes: Vec<[u32; 4]> = vec![[0; 4]; 5];
    let mut tris: Vec<[u32; 4]> = Vec::with_capacity(prim_idx.len() * 3);
    let mut stack: Vec<(usize, usize, u32)> = Vec::with_capacity(256); // (binary node, block address, level)
    stack.push((0, 0, 1));
    let mut depth = 1;

    while let Some((wi, cur, level)) = stack.pop() {
        depth = depth.max(level);
        let (lo, hi) = (binary[wi].bmin, binary[wi].bmax);
        let mut children = [0usize; 8];
        let child_count = wide_children(binary, table, wi, &mut children);

        // child -> slot assignment: slot s prefers children in the direction of octant s
        let centroid = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        let mut cost = [[0.0f32; 8]; 8];
        for s in 0..8 {
            let ds = [
                if (s >> 2) & 1 == 1 { -1.0f32 } else { 1.0 },
                if (s >> 1) & 1 == 1 { -1.0f32 } else { 1.0 },
                if s & 1 == 1 { -1.0f32 } else { 1.0 },
            ];
            for i in 0..child_count {
                let c = &binary[children[i]];
                let cc = [
                    (c.bmin[0] + c.bmax[0]) * 0.5,
                    (c.bmin[1] + c.bmax[1]) * 0.5,
                    (c.bmin[2] + c.bmax[2]) * 0.5,
                ];
                cost[s][i] = (cc[0] - centroid[0]) * ds[0]
                    + (cc[1] - centroid[1]) * ds[1]
                    + (cc[2] - centroid[2]) * ds[2];
            }
        }
        let slots = assign_slots(&cost, child_count);
        let mut child = [usize::MAX; 8];
        for i in 0..child_count {
            child[slots[i]] = children[i];
        }

        // quantization frame
        let e = [
            quant_exp(hi[0] - lo[0]),
            quant_exp(hi[1] - lo[1]),
            quant_exp(hi[2] - lo[2]),
        ];
        let scale = [pow2(e[0]), pow2(e[1]), pow2(e[2])];

        let mut nb = [0u8; 80];
        let mut internal_count = 0u32;
        let mut leaf_tri_count = 0u32;
        let mut child_base = 0u32;
        let mut tri_base = 0u32;
        let mut imask = 0u8;

        for i in 0..8 {
            if child[i] == usize::MAX {
                continue;
            }
            let c = &binary[child[i]];
            let subtree = &table[child[i]];
            for a in 0..3 {
                let qlo = ((c.bmin[a] - lo[a]) / scale[a]).floor().clamp(0.0, 255.0) as u8;
                let qhi = ((c.bmax[a] - lo[a]) / scale[a]).ceil().clamp(0.0, 255.0) as u8;
                nb[32 + a * 8 + i] = qlo;
                nb[56 + a * 8 + i] = qhi;
            }
            if !subtree.is_leaf {
                // interior: children of one parent get consecutive node slots
                let addr = nodes.len();
                if internal_count == 0 {
                    child_base = (addr / 5) as u32;
                }
                internal_count += 1;
                nodes.extend_from_slice(&[[0u32; 4]; 5]);
                imask |= 1 << i;
                nb[24 + i] = (1 << 5) | (24 + i as u8);
                stack.push((child[i], addr, level + 1));
            } else {
                let tcount = subtree.tri_count; // <= 3
                if leaf_tri_count == 0 {
                    tri_base = tris.len() as u32;
                }
                let unary: u8 = match tcount {
                    1 => 0b001,
                    2 => 0b011,
                    _ => 0b111,
                };
                nb[24 + i] = (unary << 5) | leaf_tri_count as u8;
                leaf_tri_count += tcount;
                for j in 0..tcount {
                    let tri_idx = prim_idx[(subtree.first_tri + j) as usize];
                    let b = tri_idx as usize * 3;
                    let v0 = verts[b];
                    let (v1, v2) = (verts[b + 1], verts[b + 2]);
                    tris.push([
                        (v2[0] - v0[0]).to_bits(),
                        (v2[1] - v0[1]).to_bits(),
                        (v2[2] - v0[2]).to_bits(),
                        v2[3].to_bits(),
                    ]);
                    tris.push([
                        (v1[0] - v0[0]).to_bits(),
                        (v1[1] - v0[1]).to_bits(),
                        (v1[2] - v0[2]).to_bits(),
                        v1[3].to_bits(),
                    ]);
                    tris.push([v0[0].to_bits(), v0[1].to_bits(), v0[2].to_bits(), tri_idx]);
                }
            }
        }

        nb[0..4].copy_from_slice(&lo[0].to_le_bytes());
        nb[4..8].copy_from_slice(&lo[1].to_le_bytes());
        nb[8..12].copy_from_slice(&lo[2].to_le_bytes());
        nb[12] = e[0] as i8 as u8;
        nb[13] = e[1] as i8 as u8;
        nb[14] = e[2] as i8 as u8;
        nb[15] = imask;
        nb[16..20].copy_from_slice(&child_base.to_le_bytes());
        nb[20..24].copy_from_slice(&tri_base.to_le_bytes());

        for b in 0..5 {
            for k in 0..4 {
                let o = b * 16 + k * 4;
                nodes[cur + b][k] = u32::from_le_bytes([nb[o], nb[o + 1], nb[o + 2], nb[o + 3]]);
            }
        }
    }
    (nodes, tris, depth)
}

// ---------------------------------------------------------------------------
// tests: structural validation of the encoded layout
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    fn walk(
        b: &Cwbvh,
        node: usize,
        seen: &mut Vec<u32>,
        bounds: Option<(V3, V3)>,
        leaf_refs: &mut usize,
    ) {
        let w = |blk: usize, k: usize| b.nodes[node * 5 + blk][k];
        let lo = [
            f32::from_bits(w(0, 0)),
            f32::from_bits(w(0, 1)),
            f32::from_bits(w(0, 2)),
        ];
        let eb = w(0, 3).to_le_bytes();
        let e = [eb[0] as i8 as i32, eb[1] as i8 as i32, eb[2] as i8 as i32];
        let imask = eb[3];
        let child_base = w(1, 0) as usize;
        let tri_base = w(1, 1) as usize;
        let mut bytes = [0u8; 80];
        for blk in 0..5 {
            for k in 0..4 {
                bytes[blk * 16 + k * 4..][..4].copy_from_slice(&w(blk, k).to_le_bytes());
            }
        }
        let _ = bounds;
        for i in 0..8 {
            let meta = bytes[24 + i];
            if meta == 0 {
                continue;
            }
            let mut cmin = [0f32; 3];
            let mut cmax = [0f32; 3];
            for a in 0..3 {
                cmin[a] = lo[a] + bytes[32 + a * 8 + i] as f32 * pow2(e[a]);
                cmax[a] = lo[a] + bytes[56 + a * 8 + i] as f32 * pow2(e[a]);
            }
            if imask & (1 << i) != 0 {
                let rel = (imask & ((1u8 << i) - 1)).count_ones() as usize;
                walk(b, child_base + rel, seen, Some((cmin, cmax)), leaf_refs);
            } else {
                let n = (meta >> 5).count_ones() as usize;
                let off = (meta & 31) as usize;
                for t in 0..n {
                    let base = tri_base + (off + t) * 3;
                    let v0 = b.triangles[base + 2];
                    let p = [
                        f32::from_bits(v0[0]),
                        f32::from_bits(v0[1]),
                        f32::from_bits(v0[2]),
                    ];
                    let e1 = b.triangles[base + 1];
                    let e2 = b.triangles[base];
                    for k in 0..3 {
                        let pts = [
                            p[k],
                            p[k] + f32::from_bits(e1[k]),
                            p[k] + f32::from_bits(e2[k]),
                        ];
                        // at least the triangle's bounds must overlap the child box (clipped refs are partial)
                        let tmin = pts.iter().cloned().fold(f32::MAX, f32::min);
                        let tmax = pts.iter().cloned().fold(f32::MIN, f32::max);
                        assert!(
                            tmax >= cmin[k] - 1e-3 && tmin <= cmax[k] + 1e-3,
                            "tri outside child box"
                        );
                    }
                    seen[v0[3] as usize] += 1;
                    *leaf_refs += 1;
                }
            }
        }
    }

    fn random_triangles(n: usize) -> Vec<[f32; 4]> {
        let mut r = Lcg(12345);
        let mut verts = Vec::new();
        for _ in 0..n {
            let c = [r.next() * 100.0, r.next() * 100.0, r.next() * 100.0];
            let s = 0.2 + r.next() * 6.0; // some long thin ones to trigger spatial splits
            for _ in 0..3 {
                verts.push([
                    c[0] + r.next() * s * 4.0,
                    c[1] + r.next() * s * 0.2,
                    c[2] + r.next() * s,
                    0.0,
                ]);
            }
        }
        verts
    }

    /// Same stack use as `BVHTraceRay` for a ray that hits every box. Returns the most entries used.
    fn worst_case_stack(b: &Cwbvh) -> u32 {
        let mut stack: Vec<(usize, u32)> = Vec::new(); // (first child node, children left)
        let mut group = (0usize, 1u32);
        let mut most = 0;
        loop {
            if group.1 == 0 {
                match stack.pop() {
                    None => return most,
                    Some(g) => group = g,
                }
            }
            let node = group.0;
            if group.1 > 1 {
                stack.push((node + 1, group.1 - 1));
                most = most.max(stack.len() as u32);
            }
            let imask = b.nodes[node * 5][3] >> 24;
            group = (b.nodes[node * 5 + 1][0] as usize, imask.count_ones());
        }
    }

    /// Returns the number of references to each triangle.
    fn check(b: &Cwbvh, n: usize) -> Vec<u32> {
        assert_eq!(b.nodes.len() % 5, 0);
        assert!(b.triangle_ref_count() >= n);
        let mut seen = vec![0u32; n];
        let mut refs = 0;
        walk(b, 0, &mut seen, None, &mut refs);
        assert!(
            worst_case_stack(b) <= b.stack_size,
            "traversal stack too small"
        );
        assert_eq!(refs, b.triangle_ref_count());
        assert!(seen.iter().all(|&s| s > 0), "missing triangles");
        seen
    }

    fn run(n: usize) {
        let verts = random_triangles(n);
        let b = Cwbvh::build(&verts);
        check(&b, n);
    }

    #[test]
    fn unsplittable_single_reference() {
        let n = 20_000;
        let verts = random_triangles(n);

        // the scene must actually produce spatial splits for this test to mean anything
        let splits = Cwbvh::build(&verts);
        assert!(splits.triangle_ref_count() > n, "no spatial splits");

        let b = Cwbvh::build_with_unsplittable(&verts, |prim| prim % 2 == 0);
        let seen = check(&b, n);
        for (prim, &count) in seen.iter().enumerate() {
            if prim % 2 == 0 {
                assert_eq!(
                    count, 1,
                    "unsplittable triangle {prim} referenced {count} times"
                );
            }
        }
        assert!(
            b.triangle_ref_count() > n,
            "splittable triangles should still split"
        );
    }

    /// Same traversal as `BVHTraceRay`. Returns the distance, visited nodes and tested triangles.
    fn trace(b: &Cwbvh, o: V3, d: V3, any_hit: bool, mut tmax: f32) -> (f32, u32, u32) {
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let neg = [d[0] < 0.0, d[1] < 0.0, d[2] < 0.0];
        let octinv = 7 - ((neg[0] as u32) << 2 | (neg[1] as u32) << 1 | neg[2] as u32);
        let (mut node_steps, mut tri_steps) = (0, 0);
        let mut hit = f32::MAX;
        let mut stack: Vec<(u32, u32)> = Vec::new();
        let mut group = (0u32, 0x80000000u32);
        loop {
            if group.1 <= 0x00FFFFFF {
                match stack.pop() {
                    None => return (hit, node_steps, tri_steps),
                    Some(g) => group = g,
                }
            }
            let mask = group.1;
            let bit = 31 - mask.leading_zeros();
            group.1 &= !(1 << bit);
            if group.1 > 0x00FFFFFF {
                stack.push(group);
                assert!(stack.len() as u32 <= b.stack_size);
            }
            let slot = (bit - 24) ^ octinv;
            let node = group.0 + (mask & !(u32::MAX << slot)).count_ones();
            node_steps += 1;

            let n = &b.nodes[node as usize * 5..][..5];
            let mut bytes = [0u8; 80];
            for i in 0..20 {
                bytes[i * 4..][..4].copy_from_slice(&n[i / 4][i % 4].to_le_bytes());
            }
            let mut hits = 0u32;
            for i in 0..8 {
                let mut near = 0.0f32;
                let mut far = tmax;
                for a in 0..3 {
                    let origin = f32::from_bits(n[0][a]);
                    let scale = pow2(bytes[12 + a] as i8 as i32);
                    let lo = (origin + bytes[32 + a * 8 + i] as f32 * scale - o[a]) * inv[a];
                    let hi = (origin + bytes[56 + a * 8 + i] as f32 * scale - o[a]) * inv[a];
                    near = near.max(if neg[a] { hi } else { lo });
                    far = far.min(if neg[a] { lo } else { hi });
                }
                if near <= far {
                    let meta = bytes[24 + i] as u32;
                    let inner = (meta & (meta << 1)) & 0x10 != 0;
                    let shift = if inner {
                        (meta ^ octinv) & 31
                    } else {
                        meta & 31
                    };
                    hits |= (meta >> 5) << shift;
                }
            }
            group = (n[1][0], (hits & 0xFF000000) | bytes[15] as u32);
            let mut tris = hits & 0x00FFFFFF;
            while tris != 0 {
                let t = 31 - tris.leading_zeros();
                tris &= !(1 << t);
                tri_steps += 1;
                let base = (n[1][1] + t * 3) as usize;
                let get = |i: usize| {
                    let v = b.triangles[base + i];
                    glam::vec3(
                        f32::from_bits(v[0]),
                        f32::from_bits(v[1]),
                        f32::from_bits(v[2]),
                    )
                };
                let t = intersect(get(2), get(1), get(0), o, d);
                if t > 0.0 && t < tmax {
                    tmax = t;
                    hit = t;
                    if any_hit {
                        return (hit, node_steps, tri_steps);
                    }
                }
            }
        }
    }

    fn intersect(v0: glam::Vec3, e1: glam::Vec3, e2: glam::Vec3, o: V3, d: V3) -> f32 {
        let (o, d) = (glam::Vec3::from(o), glam::Vec3::from(d));
        let r = d.cross(e2);
        let f = 1.0 / e1.dot(r);
        let s = o - v0;
        let u = f * s.dot(r);
        let q = s.cross(e1);
        let v = f * d.dot(q);
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
            f * e2.dot(q)
        } else {
            -1.0
        }
    }

    fn random_direction(r: &mut Lcg) -> V3 {
        let z = 1.0 - 2.0 * r.next();
        let phi = std::f32::consts::TAU * r.next();
        let xy = (1.0 - z * z).max(0.0).sqrt();
        [xy * phi.cos(), xy * phi.sin(), z]
    }

    #[test]
    fn closest_hit() {
        let mut verts = random_triangles(3000);
        verts.extend(hall(0.3)); // large and small triangles together
        let b = Cwbvh::build(&verts);
        let mut r = Lcg(77);
        let mut hits = 0;
        for _ in 0..2000 {
            let o = [r.next() * 60.0, r.next() * 20.0, r.next() * 40.0];
            let d = random_direction(&mut r);
            let mut expected = f32::MAX;
            for t in verts.chunks_exact(3) {
                let v0 = glam::Vec3::from(vert(t, 0));
                let (e1, e2) = (
                    glam::Vec3::from(vert(t, 1)) - v0,
                    glam::Vec3::from(vert(t, 2)) - v0,
                );
                let t = intersect(v0, e1, e2, o, d);
                if t > 0.0 && t < expected {
                    expected = t;
                }
            }
            let (hit, _, _) = trace(&b, o, d, false, f32::MAX);
            assert_eq!(hit, expected);
            let (any, _, _) = trace(&b, o, d, true, f32::MAX);
            assert_eq!(any < f32::MAX, expected < f32::MAX);
            hits += (expected < f32::MAX) as u32;
        }
        assert!(hits > 1000);
    }

    fn quad(verts: &mut Vec<[f32; 4]>, p: V3, u: V3, v: V3) {
        let at = |a: f32, b: f32| {
            [
                p[0] + u[0] * a + v[0] * b,
                p[1] + u[1] * a + v[1] * b,
                p[2] + u[2] * a + v[2] * b,
                0.0,
            ]
        };
        verts.extend([at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0)]);
        verts.extend([at(0.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)]);
    }

    /// A 60 x 20 x 40 hall with columns, long beams that aren't axis aligned and spheres
    fn hall(detail: f32) -> Vec<[f32; 4]> {
        let mut r = Lcg(4242);
        let mut verts = Vec::new();
        for (p, u, v) in [
            ([0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [0.0, 0.0, 40.0]),
            ([0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [0.0, 20.0, 0.0]),
            ([0.0, 0.0, 40.0], [60.0, 0.0, 0.0], [0.0, 20.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 40.0]),
            ([60.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 40.0]),
            ([0.0, 20.0, 0.0], [60.0, 0.0, 0.0], [0.0, 0.0, 40.0]),
        ] {
            quad(&mut verts, p, u, v);
        }
        // columns with thin sides
        for x in 0..10 {
            for z in 0..6 {
                let c = [3.0 + x as f32 * 6.0, 0.0, 4.0 + z as f32 * 6.4];
                let sides = (48.0 * detail) as usize;
                for i in 0..sides {
                    let a0 = std::f32::consts::TAU * i as f32 / sides as f32;
                    let a1 = std::f32::consts::TAU * (i + 1) as f32 / sides as f32;
                    let p = [c[0] + 0.6 * a0.cos(), 0.0, c[2] + 0.6 * a0.sin()];
                    let u = [
                        0.6 * (a1.cos() - a0.cos()),
                        0.0,
                        0.6 * (a1.sin() - a0.sin()),
                    ];
                    quad(&mut verts, p, u, [0.0, 20.0, 0.0]);
                }
            }
        }
        // beams
        for _ in 0..(600.0 * detail) as usize {
            let p = [r.next() * 60.0, 5.0 + r.next() * 15.0, r.next() * 40.0];
            let d = random_direction(&mut r);
            let u = [d[0] * 12.0, d[1] * 3.0, d[2] * 12.0];
            quad(&mut verts, p, u, [0.0, 0.2, 0.0]);
            quad(&mut verts, p, u, [0.1 * d[2], 0.0, -0.1 * d[0]]);
        }
        // spheres
        for _ in 0..60 {
            let c = [r.next() * 60.0, r.next() * 6.0, r.next() * 40.0];
            let radius = 0.3 + r.next() * 1.5;
            let n = (48.0 * detail) as usize;
            let at = |i: usize, j: usize| {
                let (t, p) = (
                    std::f32::consts::PI * i as f32 / n as f32,
                    std::f32::consts::TAU * j as f32 / n as f32,
                );
                [
                    c[0] + radius * t.sin() * p.cos(),
                    c[1] + radius * t.cos(),
                    c[2] + radius * t.sin() * p.sin(),
                    0.0,
                ]
            };
            for i in 0..n {
                for j in 0..n {
                    verts.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                    verts.extend([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
                }
            }
        }
        verts
    }

    /// Node and triangle steps for each ray, from surfaces in random directions like a bake.
    /// cargo test --release bench_cwbvh -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_cwbvh() {
        let scenes = [("hall", hall(1.0)), ("random", random_triangles(100_000))];
        for (name, verts) in scenes {
            let start = std::time::Instant::now();
            let b = Cwbvh::build(&verts);
            let build = start.elapsed().as_secs_f32();
            let mut r = Lcg(99);
            let rays = 200_000;
            let mut steps = [0u64; 4];
            for _ in 0..rays {
                let t = (r.next() * (verts.len() / 3) as f32) as usize % (verts.len() / 3);
                let (a, c, e) = (
                    vert(&verts, t * 3),
                    vert(&verts, t * 3 + 1),
                    vert(&verts, t * 3 + 2),
                );
                let d = random_direction(&mut r);
                let mut o = [0.0; 3];
                for k in 0..3 {
                    o[k] = (a[k] + c[k] + e[k]) / 3.0 + d[k] * 1e-3;
                }
                let (_, n, t) = trace(&b, o, d, false, f32::MAX);
                steps[0] += n as u64;
                steps[1] += t as u64;
                let (_, n, t) = trace(&b, o, d, true, 10.0);
                steps[2] += n as u64;
                steps[3] += t as u64;
            }
            let per_ray = steps.map(|s| s as f32 / rays as f32);
            println!(
                "{name}: {} triangles, {} refs, {} nodes, stack {}, build {build:.3}s, closest {:.2} nodes {:.2} triangles, shadow {:.2} nodes {:.2} triangles",
                verts.len() / 3,
                b.triangle_ref_count(),
                b.node_block_count() / 5,
                b.stack_size,
                per_ray[0],
                per_ray[1],
                per_ray[2],
                per_ray[3]
            );
        }
    }

    /// Triangles that keep halving in size and distance give a much deeper tree than usual.
    #[test]
    fn deep() {
        let n = 200;
        let mut verts = Vec::new();
        let mut size = 1e18f32;
        for _ in 0..n {
            verts.push([size, 0.0, 0.0, 0.0]);
            verts.push([size * 1.2, size * 0.2, 0.0, 0.0]);
            verts.push([size * 1.2, 0.0, size * 0.2, 0.0]);
            size *= 0.6;
        }
        let b = Cwbvh::build(&verts);
        check(&b, n);
        println!(
            "deep: stack size {}, used {}",
            b.stack_size,
            worst_case_stack(&b)
        );
        assert!(b.stack_size > 6);
    }

    #[test]
    fn tiny() {
        run(1);
        run(2);
        run(3);
        run(4);
        run(9);
    }
    #[test]
    fn medium() {
        run(1000);
    }
    #[test]
    fn large() {
        run(100_000);
    }
}
