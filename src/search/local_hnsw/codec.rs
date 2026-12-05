//! Canonical, deterministic, portable little-endian codec and bounds for
//! partition-local flat-CSR HNSW graphs.
//!
//! Wire layout (all integers little-endian, active edges only):
//! - Header (`COMPACT_HEADER_BYTES = 16` bytes):
//!   `[nodes: u16][m: u8][max_level: u8][entry: u16][reserved: u16 = 0][total_l0_edges: u32][total_upper_edges: u32]`
//!   where `1 <= nodes <= MAX_ENGINE_NODES` (`64..=MAX_GRAPH_NODES` for persisted graphs).
//! - Levels table: `nodes` bytes (`levels[u] <= max_level <= max_level_for_m(m)`).
//! - Adjacency lists for each node `u` in `0..nodes` and each `layer` in
//!   `0..=levels[u]`:
//!   `[degree: u8][neighbors: [u16; degree]]`
//!   where `degree <= cap.min(nodes - 1)` (`cap = 2 * m` at layer 0, `m` at
//!   upper layers) and neighbors are strictly ascending (`prev < target`),
//!   in-bounds (`target < nodes`), loop-free (`target != u`), and present at
//!   `layer` (`levels[target] >= layer`).
//!
//! Header edge counts let [`decode_graph`] validate and populate exact flat-CSR
//! slices in a single pass over the adjacency payload, while [`validate_encoded`]
//! runs all structural checks and base-layer reachability in pure safe Rust
//! without allocating a graph instance.

use std::mem::size_of;

use crate::api::{Error, ErrorKind, Result};

use super::graph::{Graph, MAX_CONNECTIVITY, MAX_ENGINE_NODES, MIN_CONNECTIVITY, max_level_for_m};

/// Fixed little-endian topology header length in bytes.
pub(crate) const COMPACT_HEADER_BYTES: usize = 16;

/// Validated header and levels metadata parsed before the adjacency pass so
/// both [`validate_encoded`] and single-pass [`decode_graph`] share exact
/// structural and byte-length checks.
struct ParsedHeader<'a> {
    max_level: u8,
    entry: u16,
    l0_cap: usize,
    upper_cap: usize,
    total_l0_edges: usize,
    total_upper_lists: usize,
    total_upper_edges: usize,
    levels: &'a [u8],
    cursor: Cursor<'a>,
}

impl ParsedHeader<'_> {
    /// Reads and validates one canonical `[degree: u8][neighbors: [u16; degree]]`
    /// list, forwarding each validated target ordinal to `on_target`.
    #[inline]
    fn read_edge_list(
        &mut self,
        node: usize,
        layer: u8,
        remaining_edges: usize,
        mut on_target: impl FnMut(u16),
    ) -> Result<usize> {
        let cap = if layer == 0 {
            self.l0_cap
        } else {
            self.upper_cap
        };
        let n = self.levels.len();
        let degree = usize::from(self.cursor.read_u8()?);
        if degree > cap || degree > remaining_edges {
            return Err(corrupt());
        }
        let edge_bytes = self.cursor.take(degree * size_of::<u16>())?;
        let mut prev: Option<u16> = None;
        for &raw in edge_bytes.as_chunks::<2>().0 {
            let target = u16::from_le_bytes(raw);
            let target_idx = usize::from(target);
            // Strictly increasing order proves both canonicality and uniqueness.
            if target_idx >= n
                || target_idx == node
                || self.levels[target_idx] < layer
                || prev.is_some_and(|p| target <= p)
            {
                return Err(corrupt());
            }
            prev = Some(target);
            on_target(target);
        }
        Ok(degree)
    }
}

/// Validates node count (`1..=MAX_ENGINE_NODES`) and upper-layer connectivity
/// bounds for the CSR engine.
pub(crate) fn validate_shape(n: usize, m: usize) -> Result<()> {
    if n == 0 || n > MAX_ENGINE_NODES || !(MIN_CONNECTIVITY..=MAX_CONNECTIVITY).contains(&m) {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Maximum compact little-endian encoded stream size for `(n, m)`, storing
/// active edges only.
pub(crate) fn encoded_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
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

/// Conservative upper bound on resident flat-CSR bytes for a valid `(n, m)`
/// graph, including all boxed slices and `Graph` struct metadata.
pub(crate) fn csr_resident_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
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

use super::{limit, reserved_vec};

/// Parses and validates the 16-byte wire header, `levels` table, header edge
/// bounds, and exact stream byte length before touching the adjacency payload.
fn parse_header_and_levels<'a>(
    bytes: &'a [u8],
    n: usize,
    m: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<ParsedHeader<'a>> {
    check()?;
    if n == 0 {
        return Err(corrupt());
    }
    if bytes.len() > encoded_bound(n, m)? {
        return Err(corrupt());
    }
    let mut cursor = Cursor::new(bytes);
    let encoded_nodes = usize::from(cursor.read_u16()?);
    let encoded_m = usize::from(cursor.read_u8()?);
    let max_level = cursor.read_u8()?;
    let entry = cursor.read_u16()?;
    let reserved = cursor.read_u16()?;
    let total_l0_edges = cursor.read_u32()? as usize;
    let total_upper_edges = cursor.read_u32()? as usize;
    let max_allowed_level = max_level_for_m(m) as u8;
    if encoded_nodes != n
        || encoded_m != m
        || reserved != 0
        || max_level > max_allowed_level
        || usize::from(entry) >= n
    {
        return Err(corrupt());
    }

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
    let max_l0_edges = n.checked_mul(l0_cap).ok_or_else(corrupt)?;
    let max_upper_edges = total_upper_lists
        .checked_mul(upper_cap)
        .ok_or_else(corrupt)?;
    if total_l0_edges > max_l0_edges || total_upper_edges > max_upper_edges {
        return Err(corrupt());
    }
    let expected_len = total_l0_edges
        .checked_add(total_upper_edges)
        .and_then(|edges| edges.checked_mul(size_of::<u16>()))
        .and_then(|edge_bytes| edge_bytes.checked_add(total_upper_lists))
        .and_then(|v| v.checked_add(n.checked_mul(2)?))
        .and_then(|v| v.checked_add(COMPACT_HEADER_BYTES))
        .ok_or_else(corrupt)?;
    if bytes.len() != expected_len {
        return Err(corrupt());
    }

    Ok(ParsedHeader {
        max_level,
        entry,
        l0_cap,
        upper_cap,
        total_l0_edges,
        total_upper_lists,
        total_upper_edges,
        levels,
        cursor,
    })
}

/// Validates an encoded compact flat-CSR topology stream in pure safe Rust
/// without allocating a graph instance.
///
/// Rejects empty (`n == 0`), truncated/trailing streams, header mismatches,
/// non-zero reserved bytes, mismatched header edge counts, out-of-range
/// levels/entries, degree overflows, out-of-bounds or self edges, missing
/// target layers, duplicate or unsorted edges, non-maximal entry points, and
/// unreachable layer-0 nodes. Callers admit working memory via
/// [`super::GraphMemoryModel::validate_only`].
pub(crate) fn validate_encoded(
    bytes: &[u8],
    n: usize,
    m: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let mut header = parse_header_and_levels(bytes, n, m, check)?;
    let mut l0_byte_offsets = reserved_vec::<usize>(n)?;
    let mut observed_l0_edges = 0_usize;
    let mut observed_upper_edges = 0_usize;

    for (node, &node_level) in header.levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        l0_byte_offsets.push(header.cursor.position);
        observed_l0_edges +=
            header.read_edge_list(node, 0, header.total_l0_edges - observed_l0_edges, |_| {})?;
        for layer in 1..=node_level {
            observed_upper_edges += header.read_edge_list(
                node,
                layer,
                header.total_upper_edges - observed_upper_edges,
                |_| {},
            )?;
        }
    }
    if header.cursor.position != bytes.len()
        || observed_l0_edges != header.total_l0_edges
        || observed_upper_edges != header.total_upper_edges
    {
        return Err(corrupt());
    }

    // Verify directed layer-0 reachability from `entry` directly over the
    // validated encoded stream without allocating adjacency arrays.
    let word_count = n.div_ceil(64);
    let mut visited = reserved_vec::<u64>(word_count)?;
    visited.resize(word_count, 0);
    let mut stack = reserved_vec::<u16>(n)?;
    let entry_idx = usize::from(header.entry);
    visited[entry_idx / 64] |= 1_u64 << (entry_idx % 64);
    stack.push(header.entry);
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
    Ok(())
}

/// Encodes an already-canonical flat-CSR [`Graph`] into its exact compact
/// little-endian wire representation.
///
/// Callers admit working memory via [`super::GraphMemoryModel`].
pub(super) fn encode_graph(graph: &Graph, check: &dyn Fn() -> Result<()>) -> Result<Vec<u8>> {
    check()?;
    let length = graph.encoded_len();
    let mut out = reserved_vec::<u8>(length)?;
    let nodes = u16::try_from(graph.node_count()).map_err(|_| corrupt())?;
    let m = u8::try_from(graph.connectivity()).map_err(|_| corrupt())?;
    let l0_edges = u32::try_from(graph.l0_edge_count()).map_err(|_| corrupt())?;
    let upper_edges = u32::try_from(graph.upper_edge_count()).map_err(|_| corrupt())?;
    out.extend_from_slice(&nodes.to_le_bytes());
    out.push(m);
    out.push(graph.max_level());
    out.extend_from_slice(&graph.entry().to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&l0_edges.to_le_bytes());
    out.extend_from_slice(&upper_edges.to_le_bytes());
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

/// Validates and decodes a compact little-endian stream directly into exact
/// flat-CSR arrays in a single pass over the adjacency payload.
///
/// Always enforces every structural CSR invariant and exact header edge counts
/// fail-closed so decoded graphs are panic-free. Directed layer-0 reachability
/// DFS runs when `verify_reachability` is `true` (`Index::verify` and
/// maintenance updates); cold search restores defer reachability auditing to
/// `Index::verify` (ADR 0019).
pub(super) fn decode_graph(
    bytes: &[u8],
    n: usize,
    m: usize,
    verify_reachability: bool,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    let mut header = parse_header_and_levels(bytes, n, m, check)?;
    let mut levels = reserved_vec::<u8>(n)?;
    levels.extend_from_slice(header.levels);

    let mut l0_offsets = reserved_vec::<u32>(n + 1)?;
    let mut l0_edges = reserved_vec::<u16>(header.total_l0_edges)?;

    let (mut upper_node_base, mut upper_offsets, mut upper_edges) = if header.max_level > 0 {
        (
            reserved_vec::<u32>(n)?,
            reserved_vec::<u32>(header.total_upper_lists + 1)?,
            reserved_vec::<u16>(header.total_upper_edges)?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    for (node, &node_level) in header.levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        l0_offsets.push(u32::try_from(l0_edges.len()).map_err(|_| corrupt())?);
        let _ =
            header.read_edge_list(node, 0, header.total_l0_edges - l0_edges.len(), |target| {
                l0_edges.push(target);
            })?;

        if header.max_level > 0 {
            if node_level == 0 {
                upper_node_base.push(u32::MAX);
            } else {
                upper_node_base.push(u32::try_from(upper_offsets.len()).map_err(|_| corrupt())?);
                for layer in 1..=node_level {
                    upper_offsets.push(u32::try_from(upper_edges.len()).map_err(|_| corrupt())?);
                    let _ = header.read_edge_list(
                        node,
                        layer,
                        header.total_upper_edges - upper_edges.len(),
                        |target| upper_edges.push(target),
                    )?;
                }
            }
        }
    }
    if header.cursor.position != bytes.len()
        || l0_edges.len() != header.total_l0_edges
        || upper_edges.len() != header.total_upper_edges
    {
        return Err(corrupt());
    }
    l0_offsets.push(u32::try_from(l0_edges.len()).map_err(|_| corrupt())?);
    if header.max_level > 0 {
        upper_offsets.push(u32::try_from(upper_edges.len()).map_err(|_| corrupt())?);
    }
    check()?;

    let graph = Graph::from_csr_parts(
        n,
        m,
        header.max_level,
        header.entry,
        levels.into_boxed_slice(),
        l0_offsets.into_boxed_slice(),
        l0_edges.into_boxed_slice(),
        upper_node_base.into_boxed_slice(),
        upper_offsets.into_boxed_slice(),
        upper_edges.into_boxed_slice(),
    );
    if verify_reachability && !graph.is_fully_reachable(check)? {
        return Err(corrupt());
    }
    Ok(graph)
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
