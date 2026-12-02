//! Canonical, deterministic, portable little-endian codec and bounds for
//! partition-local flat-CSR HNSW graphs.
//!
//! Wire layout (all integers little-endian, active edges only):
//! - Header (`COMPACT_HEADER_BYTES = 12` bytes):
//!   `[nodes: u32][m: u16][max_level: u8][reserved: u8 = 0][entry: u32]`
//!   For an empty graph (`nodes == 0`), `max_level == u8::MAX` and `entry == 0`.
//! - Levels table: `nodes` bytes (`levels[u] <= max_level <= max_level_for_m(m)`).
//! - Adjacency lists for each node `u` in `0..nodes` and each `layer` in
//!   `0..=levels[u]`:
//!   `[degree: u8][neighbors: [u16; degree]]`
//!   where `degree <= cap.min(nodes - 1)` (`cap = 2 * m` at layer 0, `m` at
//!   upper layers) and neighbors are strictly ascending (`prev < target`),
//!   in-bounds (`target < nodes`), loop-free (`target != u`), and present at
//!   `layer` (`levels[target] >= layer`).
//!
//! All structural checks and base-layer reachability from `entry` run in pure
//! safe Rust without allocating a graph instance so offline verification and
//! graph-removal transitions validate zero-copy streams directly.

use std::mem::size_of;

use crate::api::{Error, ErrorKind, Result};

use super::graph::{Graph, MAX_CONNECTIVITY, MAX_ENGINE_NODES, MIN_CONNECTIVITY, max_level_for_m};

/// Portable little-endian compact flat-CSR graph encoding identifier persisted
/// in `GraphDescriptor` (Format v2).
pub(crate) const COMPACT_LE_ENCODING: u8 = 3;

/// Fixed little-endian topology header length in bytes.
pub(crate) const COMPACT_HEADER_BYTES: usize = 12;

/// Validated structural metadata returned by the shared pure-slice validator so
/// [`Graph::decode`] can allocate exact flat-CSR buffers in one pass without
/// duplicating validation rules.
pub(super) struct ValidatedLayout {
    pub(super) max_level: u8,
    pub(super) entry: u16,
    pub(super) total_l0_edges: usize,
    pub(super) total_upper_lists: usize,
    pub(super) total_upper_edges: usize,
}

/// Validates node count and upper-layer connectivity bounds for the CSR engine.
pub(crate) fn validate_shape(n: usize, m: usize) -> Result<()> {
    if n > MAX_ENGINE_NODES || !(MIN_CONNECTIVITY..=MAX_CONNECTIVITY).contains(&m) {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Maximum compact little-endian encoded stream size for `(n, m)`, storing
/// active edges only.
pub(crate) fn encoded_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    if n == 0 {
        return Ok(COMPACT_HEADER_BYTES);
    }
    let max_level = max_level_for_m(m) as usize;
    let max_neighbors = n - 1;
    let l0_cap = (2 * m).min(max_neighbors);
    let upper_cap = m.min(max_neighbors);
    let edge_bytes = max_level
        .checked_mul(upper_cap)
        .and_then(|upper| upper.checked_add(l0_cap))
        .and_then(|edges| edges.checked_mul(size_of::<u16>()))
        .ok_or_else(limit)?;
    // Per node: 1 level byte + (max_level + 1) degree bytes + active u16 edges.
    let per_node = 1_usize
        .checked_add(max_level + 1)
        .and_then(|meta| meta.checked_add(edge_bytes))
        .ok_or_else(limit)?;
    n.checked_mul(per_node)
        .and_then(|body| body.checked_add(COMPACT_HEADER_BYTES))
        .ok_or_else(limit)
}

/// Scratch bytes required by pure-slice structural and reachability validation
/// (excluding the borrowed encoded buffer itself).
pub(crate) fn validate_scratch_bytes(n: usize) -> Result<usize> {
    let offsets = n.checked_mul(size_of::<usize>()).ok_or_else(limit)?;
    let stack = n.checked_mul(size_of::<u16>()).ok_or_else(limit)?;
    let visited = n
        .div_ceil(64)
        .checked_mul(size_of::<u64>())
        .ok_or_else(limit)?;
    offsets
        .checked_add(stack)
        .and_then(|v| v.checked_add(visited))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
}

/// Pure-Rust validation admission bound: encoded bytes plus traversal scratch.
pub(crate) fn validate_bound(n: usize, m: usize, encoded_bytes: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let scratch = validate_scratch_bytes(n)?;
    encoded_bytes.checked_add(scratch).ok_or_else(limit)
}

/// Conservative upper bound on resident flat-CSR bytes for a valid `(n, m)`
/// graph, including all boxed slices and `Graph` struct metadata.
pub(crate) fn csr_resident_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    if n == 0 {
        return Ok(size_of::<Graph>() + 256);
    }
    let max_level = max_level_for_m(m) as usize;
    let max_neighbors = n - 1;
    let l0_edges = n
        .checked_mul((2 * m).min(max_neighbors))
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(limit)?;
    let upper_lists = n.checked_mul(max_level).ok_or_else(limit)?;
    let upper_edges = upper_lists
        .checked_mul(m.min(max_neighbors))
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(limit)?;
    let l0_offsets = (n + 1).checked_mul(size_of::<u32>()).ok_or_else(limit)?;
    let upper_base = n.checked_mul(size_of::<u32>()).ok_or_else(limit)?;
    let upper_offsets = upper_lists
        .checked_add(1)
        .and_then(|c| c.checked_mul(size_of::<u32>()))
        .ok_or_else(limit)?;
    size_of::<Graph>()
        .checked_add(n)
        .and_then(|v| v.checked_add(l0_offsets))
        .and_then(|v| v.checked_add(l0_edges))
        .and_then(|v| v.checked_add(upper_base))
        .and_then(|v| v.checked_add(upper_offsets))
        .and_then(|v| v.checked_add(upper_edges))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
}

/// Admission bound for decoding an encoded stream into a resident flat-CSR
/// `Graph`: covers the borrowed encoded bytes plus the peak of validation
/// scratch and final CSR allocation (which do not coexist).
pub(crate) fn decode_bound(n: usize, m: usize, encoded_bytes: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let scratch = validate_scratch_bytes(n)?;
    let csr = csr_resident_bound(n, m)?;
    encoded_bytes
        .checked_add(scratch.max(csr))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
}

/// Checked little-endian slice cursor with zero unchecked indexing.
struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(len).ok_or_else(corrupt)?;
        if end > self.bytes.len() {
            return Err(corrupt());
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let raw: [u8; 2] = self.take(2)?.try_into().map_err(|_| corrupt())?;
        Ok(u16::from_le_bytes(raw))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let raw: [u8; 4] = self.take(4)?.try_into().map_err(|_| corrupt())?;
        Ok(u32::from_le_bytes(raw))
    }
}

fn reserved_vec<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| limit())?;
    Ok(values)
}

/// Validates an encoded compact flat-CSR topology stream in pure safe Rust
/// without allocating a graph instance.
///
/// Rejects truncated/trailing streams, header mismatches, non-zero reserved
/// bytes, out-of-range levels/entries, degree overflows, out-of-bounds or self
/// edges, missing target layers, duplicate or unsorted edges, non-maximal entry
/// points, and unreachable layer-0 nodes.
pub(crate) fn validate_encoded(
    bytes: &[u8],
    n: usize,
    m: usize,
    budget: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let _ = validate_encoded_layout(bytes, n, m, false, budget, check)?;
    Ok(())
}

/// Shared validator used by both [`validate_encoded`] and [`Graph::decode`].
pub(super) fn validate_encoded_layout(
    bytes: &[u8],
    n: usize,
    m: usize,
    include_decode: bool,
    budget: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<ValidatedLayout> {
    check()?;
    if bytes.len() > encoded_bound(n, m)? {
        return Err(corrupt());
    }
    let mut cursor = Cursor::new(bytes);
    let encoded_nodes = cursor.read_u32()? as usize;
    let encoded_m = usize::from(cursor.read_u16()?);
    let max_level = cursor.read_u8()?;
    let reserved = cursor.read_u8()?;
    let entry_u32 = cursor.read_u32()?;
    let max_allowed_level = max_level_for_m(m) as u8;
    if encoded_nodes != n || encoded_m != m || reserved != 0 {
        return Err(corrupt());
    }
    if n == 0 {
        if max_level != u8::MAX || entry_u32 != 0 || cursor.position != bytes.len() {
            return Err(corrupt());
        }
        let required = if include_decode {
            decode_bound(n, m, bytes.len())?
        } else {
            validate_bound(n, m, bytes.len())?
        };
        if required > budget {
            return Err(limit());
        }
        return Ok(ValidatedLayout {
            max_level: 0,
            entry: 0,
            total_l0_edges: 0,
            total_upper_lists: 0,
            total_upper_edges: 0,
        });
    }
    if max_level > max_allowed_level || (entry_u32 as usize) >= n {
        return Err(corrupt());
    }
    let required = if include_decode {
        decode_bound(n, m, bytes.len())?
    } else {
        validate_bound(n, m, bytes.len())?
    };
    if required > budget {
        return Err(limit());
    }
    let entry = u16::try_from(entry_u32).map_err(|_| corrupt())?;

    // Borrow the levels table zero-copy directly from the encoded slice.
    let levels = cursor.take(n)?;
    let mut observed_max = 0_u8;
    let mut total_upper_lists = 0_usize;
    for (idx, &level) in levels.iter().enumerate() {
        if idx % 256 == 0 {
            check()?;
        }
        if level > max_level {
            return Err(corrupt());
        }
        if level > observed_max {
            observed_max = level;
        }
        total_upper_lists = total_upper_lists
            .checked_add(usize::from(level))
            .ok_or_else(corrupt)?;
    }
    if observed_max != max_level || levels[usize::from(entry)] != max_level {
        return Err(corrupt());
    }

    let max_neighbors = n - 1;
    let l0_cap = (2 * m).min(max_neighbors);
    let upper_cap = m.min(max_neighbors);
    let mut l0_byte_offsets = reserved_vec::<usize>(n)?;
    let mut total_l0_edges = 0_usize;
    let mut total_upper_edges = 0_usize;

    for (node, &node_level) in levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        l0_byte_offsets.push(cursor.position);
        for layer in 0..=node_level {
            let cap = if layer == 0 { l0_cap } else { upper_cap };
            let degree = usize::from(cursor.read_u8()?);
            if degree > cap {
                return Err(corrupt());
            }
            let edge_bytes = cursor.take(degree * size_of::<u16>())?;
            let mut prev: Option<u16> = None;
            for &raw in edge_bytes.as_chunks::<2>().0 {
                let target = u16::from_le_bytes(raw);
                let target_idx = usize::from(target);
                // Strictly increasing order proves both canonicality and uniqueness.
                if target_idx >= n
                    || target_idx == node
                    || levels[target_idx] < layer
                    || prev.is_some_and(|p| target <= p)
                {
                    return Err(corrupt());
                }
                prev = Some(target);
            }
            if layer == 0 {
                total_l0_edges = total_l0_edges.checked_add(degree).ok_or_else(corrupt)?;
            } else {
                total_upper_edges = total_upper_edges.checked_add(degree).ok_or_else(corrupt)?;
            }
        }
    }
    if cursor.position != bytes.len() {
        return Err(corrupt());
    }

    // Verify directed layer-0 reachability from `entry` directly over the
    // validated encoded stream without allocating adjacency arrays.
    let word_count = n.div_ceil(64);
    let mut visited = reserved_vec::<u64>(word_count)?;
    visited.resize(word_count, 0);
    let mut stack = reserved_vec::<u16>(n)?;
    let entry_idx = usize::from(entry);
    visited[entry_idx / 64] |= 1_u64 << (entry_idx % 64);
    stack.push(entry);
    let mut reached = 0_usize;
    while let Some(node) = stack.pop() {
        if reached.is_multiple_of(64) {
            check()?;
        }
        reached += 1;
        let offset = l0_byte_offsets[usize::from(node)];
        let degree = usize::from(bytes[offset]);
        let start = offset + 1;
        let end = start + degree * size_of::<u16>();
        for &raw in bytes[start..end].as_chunks::<2>().0 {
            let target = u16::from_le_bytes(raw);
            let idx = usize::from(target);
            let mask = 1_u64 << (idx % 64);
            if visited[idx / 64] & mask == 0 {
                visited[idx / 64] |= mask;
                stack.push(target);
            }
        }
    }
    if reached != n {
        return Err(corrupt());
    }
    check()?;
    Ok(ValidatedLayout {
        max_level,
        entry,
        total_l0_edges,
        total_upper_lists,
        total_upper_edges,
    })
}

/// Encodes an already-canonical flat-CSR [`Graph`] into its exact compact
/// little-endian wire representation.
pub(super) fn encode_graph(
    graph: &Graph,
    budget: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    check()?;
    let length = graph.encoded_len();
    let required = graph
        .resident_bytes()
        .checked_add(length)
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)?;
    if required > budget {
        return Err(limit());
    }
    let mut out = reserved_vec::<u8>(length)?;
    out.extend_from_slice(&(graph.node_count() as u32).to_le_bytes());
    out.extend_from_slice(&(graph.connectivity() as u16).to_le_bytes());
    if graph.node_count() == 0 {
        out.push(u8::MAX);
        out.push(0);
        out.extend_from_slice(&0_u32.to_le_bytes());
        debug_assert_eq!(out.len(), length);
        return Ok(out);
    }
    out.push(graph.max_level());
    out.push(0);
    out.extend_from_slice(&u32::from(graph.entry()).to_le_bytes());
    out.extend_from_slice(graph.levels());
    for node in 0..graph.node_count() {
        if node % 64 == 0 {
            check()?;
        }
        let l0 = graph.neighbors_l0(node);
        out.push(u8::try_from(l0.len()).map_err(|_| corrupt())?);
        for &target in l0 {
            out.extend_from_slice(&target.to_le_bytes());
        }
        let node_level = usize::from(graph.levels()[node]);
        for layer in 1..=node_level {
            let neighbors = graph.neighbors_upper(node, layer);
            out.push(u8::try_from(neighbors.len()).map_err(|_| corrupt())?);
            for &target in neighbors {
                out.extend_from_slice(&target.to_le_bytes());
            }
        }
    }
    debug_assert_eq!(out.len(), length);
    check()?;
    Ok(out)
}

/// Decodes and validates a compact little-endian stream directly into exact
/// flat-CSR arrays without reallocation or unused-slot slack.
pub(super) fn decode_graph(
    bytes: &[u8],
    n: usize,
    m: usize,
    budget: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    let layout = validate_encoded_layout(bytes, n, m, true, budget, check)?;
    if n == 0 {
        return Ok(Graph::empty(m));
    }

    let levels_slice = &bytes[COMPACT_HEADER_BYTES..COMPACT_HEADER_BYTES + n];
    let mut levels = reserved_vec::<u8>(n)?;
    levels.extend_from_slice(levels_slice);

    let mut l0_offsets = reserved_vec::<u32>(n + 1)?;
    let mut l0_edges = reserved_vec::<u16>(layout.total_l0_edges)?;

    let (mut upper_node_base, mut upper_offsets, mut upper_edges) = if layout.max_level > 0 {
        (
            reserved_vec::<u32>(n)?,
            reserved_vec::<u32>(layout.total_upper_lists + 1)?,
            reserved_vec::<u16>(layout.total_upper_edges)?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let mut pos = COMPACT_HEADER_BYTES + n;
    for (node, &node_level) in levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        l0_offsets.push(u32::try_from(l0_edges.len()).map_err(|_| corrupt())?);
        let l0_deg = usize::from(bytes[pos]);
        pos += 1;
        let l0_end = pos + l0_deg * size_of::<u16>();
        for &raw in bytes[pos..l0_end].as_chunks::<2>().0 {
            l0_edges.push(u16::from_le_bytes(raw));
        }
        pos = l0_end;

        if layout.max_level > 0 {
            if node_level == 0 {
                upper_node_base.push(u32::MAX);
            } else {
                upper_node_base.push(u32::try_from(upper_offsets.len()).map_err(|_| corrupt())?);
                for _ in 1..=node_level {
                    upper_offsets.push(u32::try_from(upper_edges.len()).map_err(|_| corrupt())?);
                    let deg = usize::from(bytes[pos]);
                    pos += 1;
                    let end = pos + deg * size_of::<u16>();
                    for &raw in bytes[pos..end].as_chunks::<2>().0 {
                        upper_edges.push(u16::from_le_bytes(raw));
                    }
                    pos = end;
                }
            }
        }
    }
    l0_offsets.push(u32::try_from(l0_edges.len()).map_err(|_| corrupt())?);
    if layout.max_level > 0 {
        upper_offsets.push(u32::try_from(upper_edges.len()).map_err(|_| corrupt())?);
    }
    debug_assert_eq!(pos, bytes.len());
    check()?;

    let mut graph = Graph::from_csr_parts(
        n,
        m,
        layout.max_level,
        layout.entry,
        levels.into_boxed_slice(),
        l0_offsets.into_boxed_slice(),
        l0_edges.into_boxed_slice(),
        upper_node_base.into_boxed_slice(),
        upper_offsets.into_boxed_slice(),
        upper_edges.into_boxed_slice(),
        0,
    );
    let peak = bytes
        .len()
        .saturating_add(validate_scratch_bytes(n)?.max(graph.resident_bytes()));
    graph.set_peak_bytes(peak);
    Ok(graph)
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}
