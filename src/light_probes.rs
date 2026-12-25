//! Builds the light probe data stored in Unity's LightProbes from a tetrahedralization.
//! https://gdcvault.com/play/1015312/Light-Probe-Interpolation-Using-Tetrahedral
//!
//! Inner cells are the tetrahedra between probes. The matrix gives the first 3 barycentric coordinates
//! of (position - probe 3), the last one is 1 - sum.
//!
//! Outer cells cover the space outside of the hull. Each is a hull triangle extruded along the rays of its probes.
//! A position is inside of the extruded triangle at the distance t that solves
//! det(p0 + t * r0 - P, p1 + t * r1 - P, p2 + t * r2 - P) = 0
//! and the matrix rows multiplied with the position give the coefficients of that polynomial.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

use glam::{DVec3, Vec3};
use rayon::prelude::*;

// values of the last index in the outer cells
const OUTER_CUBIC: i32 = -1; // t^3 + row0 * t^2 + row1 * t + row2
const OUTER_QUADRATIC: i32 = -2; // row0 * t^2 + row1 * t + row2, when the rays don't have a cubic term

/// 8 integers, 12 floats and a bool, without padding between the cells
const CELL_SIZE: usize = 81;
const SH_SIZE: usize = 27 * 4;

#[derive(Clone, Copy)]
struct Cell {
    indices: [i32; 4],
    /// on the other side of the face or edge opposite of the same index
    neighbors: [i32; 4],
    matrix: [[f32; 4]; 3],
    is_valid: bool,
}

/// Side of a cell, the key is the same for the two cells that share it
#[derive(Clone, Copy)]
struct Side {
    key: u128,
    cell: u32,
    side: u32,
}

fn side_key(mut vertices: [i32; 3]) -> u128 {
    vertices.sort_unstable();
    vertices
        .iter()
        .fold(0, |key, &v| (key << 32) | v as u32 as u128)
}

fn row(v: DVec3, w: f64) -> [f32; 4] {
    // adding zero removes negative zeros
    [v.x, v.y, v.z, w].map(|x| x as f32 + 0.0)
}

fn position(positions: &[Vec3], index: i32) -> DVec3 {
    positions[index as usize].as_dvec3()
}

/// Vertices of the face opposite of a tetrahedron vertex
fn face(indices: [i32; 4], side: usize) -> [i32; 3] {
    let [a, b, c, d] = indices;
    [[b, c, d], [a, c, d], [a, b, d], [a, b, c]][side]
}

fn inner_cell(positions: &[Vec3], indices: [i32; 4]) -> Cell {
    let origin = position(positions, indices[3]);
    let a = position(positions, indices[0]) - origin;
    let b = position(positions, indices[1]) - origin;
    let c = position(positions, indices[2]) - origin;

    let bc = b.cross(c);
    let det = a.dot(bc);
    let inverse = if det != 0.0 { 1.0 / det } else { 0.0 };

    Cell {
        indices,
        neighbors: [-1; 4],
        matrix: [
            row(bc * inverse, 0.0),
            row(c.cross(a) * inverse, 0.0),
            row(a.cross(b) * inverse, 0.0),
        ],
        // unity marks slivers as invalid, 0.001 separates the cells of its own bakes exactly
        is_valid: det.abs() > 0.001 * a.length() * b.length() * c.length(),
    }
}

fn set_outer_matrix(cell: &mut Cell, positions: &[Vec3], rays: &[DVec3]) {
    let [p0, p1, p2] = [0, 1, 2].map(|i| position(positions, cell.indices[i]));
    let [r0, r1, r2] = [0, 1, 2].map(|i| rays[cell.indices[i] as usize]);

    let (r01, r12, r20) = (r0.cross(r1), r1.cross(r2), r2.cross(r0));
    let (p01, p12, p20) = (p0.cross(p1), p1.cross(p2), p2.cross(p0));

    let t3 = r0.dot(r12);

    let t2 = -(r01 + r12 + r20);
    let t2w = p0.dot(r12) + p1.dot(r20) + p2.dot(r01);

    let t1 = (p0 - p1).cross(r2) + (p1 - p2).cross(r0) + (p2 - p0).cross(r1);
    let t1w = p01.dot(r2) + p12.dot(r0) + p20.dot(r1);

    let t0 = -(p01 + p12 + p20);
    let t0w = p0.dot(p12);

    let cubic = t3.abs() > 1e-5;
    let scale = if cubic { 1.0 / t3 } else { -1.0 };

    cell.indices[3] = if cubic { OUTER_CUBIC } else { OUTER_QUADRATIC };
    cell.matrix = [
        row(t2 * scale, t2w * scale),
        row(t1 * scale, t1w * scale),
        row(t0 * scale, t0w * scale),
    ];
}

/// Connects cells that have a side with the same key and returns the sides without a pair
fn connect(cells: &mut [Cell], mut sides: Vec<Side>) -> Vec<Side> {
    sides.par_sort_unstable_by_key(|s| (s.key, s.cell));

    let mut open = Vec::new();
    let mut i = 0;
    while i < sides.len() {
        let a = sides[i];
        match sides.get(i + 1) {
            Some(&b) if a.key == b.key => {
                cells[a.cell as usize].neighbors[a.side as usize] = b.cell as i32;
                cells[b.cell as usize].neighbors[b.side as usize] = a.cell as i32;
                i += 2;
            }
            _ => {
                open.push(a);
                i += 1;
            }
        }
    }
    open
}

/// Returns the cells and the hull ray of each probe
fn build_cells(positions: &[Vec3], tetrahedra: &[[i32; 4]]) -> (Vec<Cell>, Vec<DVec3>) {
    let mut rays = vec![DVec3::ZERO; positions.len()];

    let mut cells: Vec<Cell> = tetrahedra
        .par_iter()
        .map(|&indices| inner_cell(positions, indices))
        .collect();
    let inner_count = cells.len();

    let faces = cells
        .par_iter()
        .enumerate()
        .flat_map_iter(|(cell, c)| {
            let indices = c.indices;
            (0..4).map(move |side| Side {
                key: side_key(face(indices, side)),
                cell: cell as u32,
                side: side as u32,
            })
        })
        .collect();

    // faces without a pair are on the hull
    for hull in connect(&mut cells, faces) {
        let inner = cells[hull.cell as usize];
        let [a, mut b, mut c] = face(inner.indices, hull.side as usize);
        let inside = position(positions, inner.indices[hull.side as usize]);

        let pa = position(positions, a);
        let mut pb = position(positions, b);
        let mut pc = position(positions, c);
        let mut normal = (pb - pa).cross(pc - pa);

        // the winding of the outer cells has the normal pointing inside
        if normal.dot(inside - pa) < 0.0 {
            std::mem::swap(&mut b, &mut c);
            std::mem::swap(&mut pb, &mut pc);
            normal = -normal;
        }

        let angle = |a: DVec3, b: DVec3| a.cross(b).length().atan2(a.dot(b));
        let outside = -normal.normalize_or_zero();
        rays[a as usize] += outside * angle(pb - pa, pc - pa);
        rays[b as usize] += outside * angle(pc - pb, pa - pb);
        rays[c as usize] += outside * angle(pa - pc, pb - pc);

        cells[hull.cell as usize].neighbors[hull.side as usize] = cells.len() as i32;
        cells.push(Cell {
            indices: [a, b, c, OUTER_CUBIC],
            neighbors: [-1, -1, -1, hull.cell as i32],
            matrix: [[0.0; 4]; 3],
            is_valid: true,
        });
    }

    for ray in &mut rays {
        *ray = ray.normalize_or_zero();
    }

    let edges = cells[inner_count..]
        .iter()
        .enumerate()
        .flat_map(|(i, c)| {
            let [a, b, c, _] = c.indices;
            [[b, c], [a, c], [a, b]]
                .into_iter()
                .enumerate()
                .map(move |(side, [a, b])| Side {
                    key: side_key([0, a, b]),
                    cell: (inner_count + i) as u32,
                    side: side as u32,
                })
        })
        .collect();
    connect(&mut cells, edges);

    cells[inner_count..]
        .par_iter_mut()
        .for_each(|cell| set_outer_matrix(cell, positions, &rays));

    (cells, rays)
}

struct Writer(Vec<u8>);

impl Writer {
    fn int(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn vectors(&mut self, vectors: &[Vec3]) {
        self.int(vectors.len() as i32);
        for v in vectors {
            for x in v.to_array() {
                self.0.extend_from_slice(&(x + 0.0).to_le_bytes());
            }
        }
    }

    fn cells(&mut self, cells: &[Cell]) {
        self.int(cells.len() as i32);

        let start = self.0.len();
        self.0.resize(start + cells.len() * CELL_SIZE, 0);
        self.0[start..]
            .par_chunks_exact_mut(CELL_SIZE)
            .zip(cells)
            .for_each(|(out, cell)| {
                let integers = cell.indices.iter().chain(&cell.neighbors);
                let floats = cell.matrix.as_flattened();
                let values = integers
                    .map(|v| v.to_le_bytes())
                    .chain(floats.iter().map(|v| v.to_le_bytes()));
                for (out, value) in out.chunks_exact_mut(4).zip(values) {
                    out.copy_from_slice(&value);
                }
                out[CELL_SIZE - 1] = cell.is_valid as u8;
            });

        self.0.resize(self.0.len().next_multiple_of(4), 0);
    }
}

/// FNV-1a, only has to be different for different probes
fn hash_positions(positions: &[Vec3]) -> [u8; 16] {
    let mut hash = 0x6c62272e07bb014262b821756295c58d_u128;
    for v in positions {
        for x in v.to_array() {
            hash ^= (x + 0.0).to_bits() as u128;
            hash = hash.wrapping_mul(0x0000000001000000000000000000013B);
        }
    }
    hash.to_le_bytes()
}

/// Everything in LightProbes from m_Data to m_BakedLightOcclusion, the way unity serializes it.
/// Coefficients and occlusion are empty, they are filled in after the bake.
fn serialize(positions: &[Vec3], tetrahedra: &[[i32; 4]]) -> Vec<u8> {
    let (cells, rays) = build_cells(positions, tetrahedra);
    let rays: Vec<Vec3> = rays.iter().map(|r| r.as_vec3()).collect();

    let count = positions.len();
    let mut w = Writer(Vec::with_capacity(
        cells.len() * CELL_SIZE + count * 200 + 64,
    ));

    w.cells(&cells);
    w.vectors(&rays);

    // unity has a set for each light probe group, one with all of the probes works the same
    w.int((count > 0) as i32);
    if count > 0 {
        w.0.extend_from_slice(&hash_positions(positions));
        w.int(0); // offset
        w.int(count as i32);
    }

    w.vectors(positions);
    w.int(0); // m_NonTetrahedralizedProbeSetIndexMap

    w.int(count as i32);
    w.0.resize(w.0.len() + count * SH_SIZE, 0);

    w.int(count as i32);
    for _ in 0..count {
        w.int(4);
        w.0.extend_from_slice(&[0xff; 16]); // light indices
        w.int(4);
        w.0.extend_from_slice(&[0; 16]); // occlusion
        w.int(4);
        w.0.extend_from_slice(&[0xff; 4]); // mask channels
    }

    w.0
}

/// `tetrahedra` has 4 indices into `positions` for each tetrahedron.
/// Returns null if they aren't valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lightprobes_create(
    positions: *const Vec3,
    position_count: u32,
    tetrahedra: *const i32,
    index_count: u32,
) -> *mut Vec<u8> {
    // pointers to empty arrays are null in C#
    let positions = if position_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(positions, position_count as usize) }
    };
    let indices = if index_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(tetrahedra, index_count as usize) }
    };

    let (tetrahedra, remainder) = indices.as_chunks::<4>();
    let in_range = |&i: &i32| i >= 0 && (i as usize) < positions.len();
    if !remainder.is_empty() || !indices.iter().all(in_range) {
        return std::ptr::null_mut();
    }

    match catch_unwind(AssertUnwindSafe(|| serialize(positions, tetrahedra))) {
        Ok(data) => Box::into_raw(Box::new(data)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lightprobes_get_size(handle: *const Vec<u8>) -> u32 {
    unsafe { &*handle }.len() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lightprobes_get_data(handle: *const Vec<u8>) -> *const u8 {
    unsafe { &*handle }.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lightprobes_destroy(handle: *mut Vec<u8>) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32]) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{a:?} != {b:?}");
        }
    }

    /// values from a unity bake
    #[test]
    fn light_probes_single_tetrahedron() {
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let (cells, rays) = build_cells(&positions, &[[3, 1, 0, 2]]);
        assert_eq!(cells.len(), 5);

        assert_eq!(cells[0].matrix[0], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(cells[0].matrix[1], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(cells[0].matrix[2], [-1.0, -1.0, -1.0, 0.0]);

        assert_close(&rays[0].as_vec3().to_array(), &[-0.57735026; 3]);
        let expected = [0.92102444, -0.27542147, -0.27542147];
        assert_close(&rays[1].as_vec3().to_array(), &expected);

        // opposite of probe 2
        let outer = &cells[cells[0].neighbors[3] as usize];
        assert_eq!(outer.indices[3], OUTER_CUBIC);
        assert_eq!(outer.neighbors[3], 0);
        let expected = [-0.4370913, 2.6062334, -0.4370913, 1.6716178];
        assert_close(&outer.matrix[0], &expected);
        let expected = [-0.3653247, 3.6259763, -0.3653247, 0.6985764];
        assert_close(&outer.matrix[1], &expected);
        assert_close(&outer.matrix[2], &[0.0, 1.2099698, 0.0, 0.0]);

        // [3, 1, 0] in the order unity has it, any rotation is the same
        let first = outer.indices.iter().position(|&i| i == 3).unwrap();
        assert_eq!(outer.indices[(first + 1) % 3], 1);
    }

    #[test]
    fn light_probes_neighbors() {
        // cube split into 5 tetrahedra
        let positions: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32))
            .collect();
        let tetrahedra = [
            [0, 3, 5, 6],
            [1, 0, 3, 5],
            [2, 0, 3, 6],
            [4, 0, 5, 6],
            [7, 3, 5, 6],
        ];
        let (cells, _) = build_cells(&positions, &tetrahedra);
        assert_eq!(cells.len(), 5 + 12);

        for (i, cell) in cells.iter().enumerate() {
            for (side, &n) in cell.neighbors.iter().enumerate() {
                let neighbor = &cells[n as usize];
                assert!(neighbor.neighbors.contains(&(i as i32)));
                // the opposite vertex isn't shared
                assert!(!(neighbor.indices[..3].contains(&cell.indices[side])));
            }
        }
    }

    #[test]
    fn light_probes_size() {
        assert_eq!(serialize(&[], &[]).len(), 7 * 4);

        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let data = serialize(&positions, &[[0, 1, 2, 3]]);
        let cells = (5 * CELL_SIZE).next_multiple_of(4);
        let expected =
            4 + cells + (4 + 48) + (4 + 24) + (4 + 48) + 4 + (4 + 4 * 108) + (4 + 4 * 48);
        assert_eq!(data.len(), expected);
    }
}
