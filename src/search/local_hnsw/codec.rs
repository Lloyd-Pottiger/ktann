//! Canonical, deterministic, portable little-endian codec and bounds for
//! partition-local flat-CSR HNSW graphs.
//!
//! Wire layout (all integers little-endian, active edges only):
//! - Header (`COMPACT_HEADER_BYTES = 16` bytes):
//!   `[nodes: u16][m: u8][max_level: u8][entry: u16][reserved: u16 = 0][total_l0_edges: u32][total_upper_edges: u32]`
//!   where `1 <= nodes <= MAX_ENGINE_NODES` (`GRAPH_MIN_NODES..=MAX_GRAPH_NODES`
//!   for persisted graphs).
//! - Base keys table: `nodes * 8` bytes (`[u64 LE; nodes]`, strictly ascending
//!   nonzero `PartitionKey`s bound to this graph snapshot).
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
//! runs all structural checks, base-key parsing, and base-layer reachability in
//! pure safe Rust without allocating a graph instance.

use std::mem::size_of;

use crate::api::{Error, ErrorKind, PartitionKey, Result};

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
    remaining_l0: usize,
    remaining_upper: usize,
    base_keys_bytes: &'a [u8],
    levels: &'a [u8],
    rest: &'a [u8],
}

impl ParsedHeader<'_> {
    /// Reads and validates one canonical `[degree: u8][neighbors: [u16; degree]]`
    /// list, forwarding each validated target ordinal to `on_target`.
    #[inline]
    fn read_edge_list(
        &mut self,
        node: usize,
        layer: u8,
        mut on_target: impl FnMut(u16),
    ) -> Result<()> {
        let (cap, remaining) = if layer == 0 {
            (self.l0_cap, &mut self.remaining_l0)
        } else {
            (self.upper_cap, &mut self.remaining_upper)
        };
        let n = self.levels.len();
        let (&deg_byte, after_deg) = self.rest.split_first().ok_or_else(corrupt)?;
        let degree = usize::from(deg_byte);
        if degree > cap || degree > *remaining {
            return Err(corrupt());
        }
        *remaining -= degree;
        let (edge_bytes, tail) = after_deg
            .split_at_checked(degree * size_of::<u16>())
            .ok_or_else(corrupt)?;
        self.rest = tail;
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
        Ok(())
    }

    /// Enforces exact EOF and header edge-count agreement after the adjacency pass.
    fn finish(self) -> Result<()> {
        if !self.rest.is_empty() || self.remaining_l0 != 0 || self.remaining_upper != 0 {
            return Err(corrupt());
        }
        Ok(())
    }
}

/// Exact compact little-endian wire length for a topology with the given counts.
#[must_use]
pub(super) fn encoded_len(
    n: usize,
    upper_list_count: usize,
    l0_edges: usize,
    upper_edges: usize,
) -> usize {
    COMPACT_HEADER_BYTES
        + n * size_of::<u64>() // base_keys
        + n // levels
        + n // l0 degrees
        + upper_list_count // upper degrees
        + (l0_edges + upper_edges) * size_of::<u16>()
}

/// Returns whether every node in `0..n` is reachable from `entry` via directed
/// layer-0 edges yielded by `neighbors_fn`.
pub(super) fn is_l0_reachable<I: Iterator<Item = u16>>(
    n: usize,
    entry: u16,
    check: &dyn Fn() -> Result<()>,
    mut neighbors_fn: impl FnMut(usize) -> I,
) -> Result<bool> {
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
        for target in neighbors_fn(usize::from(node)) {
            let idx = usize::from(target);
            let mask = 1_u64 << (idx % 64);
            if visited[idx / 64] & mask == 0 {
                visited[idx / 64] |= mask;
                stack.push(target);
            }
        }
    }
    Ok(reached == n)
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
    // Per node: 8 base-key bytes + 1 level byte + (max_level + 1) degree bytes + active u16 edges.
    let per_node = size_of::<u64>()
        .checked_add(1)
        .and_then(|meta| meta.checked_add(max_level + 1))
        .and_then(|meta| meta.checked_add(edge_bytes))
        .ok_or_else(limit)?;
    n.checked_mul(per_node)
        .and_then(|body| body.checked_add(COMPACT_HEADER_BYTES))
        .ok_or_else(limit)
}

/// Scratch bytes required by pure-slice structural and reachability validation
/// (excluding the borrowed encoded buffer itself), including returned `base_keys`.
pub(crate) fn validate_scratch_bytes(n: usize) -> Result<usize> {
    let base_keys = n.checked_mul(size_of::<PartitionKey>()).ok_or_else(limit)?;
    let offsets = n.checked_mul(size_of::<usize>()).ok_or_else(limit)?;
    let stack = n.checked_mul(size_of::<u16>()).ok_or_else(limit)?;
    let visited = n
        .div_ceil(64)
        .checked_mul(size_of::<u64>())
        .ok_or_else(limit)?;
    base_keys
        .checked_add(offsets)
        .and_then(|v| v.checked_add(stack))
        .and_then(|v| v.checked_add(visited))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
}

/// Conservative upper bound on resident flat-CSR bytes for a valid `(n, m)`
/// graph, including `base_keys`, boxed adjacency slices, and `Graph` metadata.
pub(crate) fn csr_resident_bound(n: usize, m: usize) -> Result<usize> {
    validate_shape(n, m)?;
    let max_level = max_level_for_m(m) as usize;
    let max_neighbors = n - 1;
    let base_keys = n.checked_mul(size_of::<PartitionKey>()).ok_or_else(limit)?;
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
        .checked_add(base_keys)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_add(l0_offsets))
        .and_then(|v| v.checked_add(l0_edges))
        .and_then(|v| v.checked_add(upper_base))
        .and_then(|v| v.checked_add(upper_offsets))
        .and_then(|v| v.checked_add(upper_edges))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(limit)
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
    if n == 0 || bytes.len() > encoded_bound(n, m)? {
        return Err(corrupt());
    }
    let Some((hdr, after_hdr)) = bytes.split_first_chunk::<COMPACT_HEADER_BYTES>() else {
        return Err(corrupt());
    };
    let encoded_nodes = usize::from(u16::from_le_bytes([hdr[0], hdr[1]]));
    let encoded_m = usize::from(hdr[2]);
    let max_level = hdr[3];
    let entry = u16::from_le_bytes([hdr[4], hdr[5]]);
    let reserved = u16::from_le_bytes([hdr[6], hdr[7]]);
    let total_l0_edges = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let total_upper_edges = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if encoded_nodes != n
        || encoded_m != m
        || reserved != 0
        || max_level > max_level_for_m(m) as u8
        || usize::from(entry) >= n
    {
        return Err(corrupt());
    }

    // Validate strictly ascending nonzero `base_keys` zero-copy directly from the slice.
    let base_keys_len = n.checked_mul(size_of::<u64>()).ok_or_else(corrupt)?;
    let (base_keys_bytes, after_keys) = after_hdr
        .split_at_checked(base_keys_len)
        .ok_or_else(corrupt)?;
    let mut prev_key = 0_u64;
    for (idx, &raw) in base_keys_bytes.as_chunks::<8>().0.iter().enumerate() {
        if idx % 256 == 0 {
            check()?;
        }
        let key = u64::from_le_bytes(raw);
        if key <= prev_key {
            return Err(corrupt());
        }
        prev_key = key;
    }

    // Borrow the levels table zero-copy directly from the encoded slice.
    let (levels, rest) = after_keys.split_at_checked(n).ok_or_else(corrupt)?;
    let mut observed_max = 0_u8;
    let mut total_upper_lists = 0_usize;
    for (idx, &level) in levels.iter().enumerate() {
        if idx % 256 == 0 {
            check()?;
        }
        if level > max_level {
            return Err(corrupt());
        }
        observed_max = observed_max.max(level);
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
    let expected_len = total_l0_edges
        .checked_add(total_upper_edges)
        .and_then(|edges| edges.checked_mul(size_of::<u16>()))
        .and_then(|edge_bytes| edge_bytes.checked_add(total_upper_lists))
        .and_then(|v| v.checked_add(n.checked_mul(2)?))
        .and_then(|v| v.checked_add(base_keys_len))
        .and_then(|v| v.checked_add(COMPACT_HEADER_BYTES))
        .ok_or_else(corrupt)?;
    if total_l0_edges > max_l0_edges
        || total_upper_edges > max_upper_edges
        || bytes.len() != expected_len
    {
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
        remaining_l0: total_l0_edges,
        remaining_upper: total_upper_edges,
        base_keys_bytes,
        levels,
        rest,
    })
}

/// Materializes already-validated strictly ascending nonzero `base_keys` bytes.
fn materialize_base_keys(base_keys_bytes: &[u8], n: usize) -> Result<Box<[PartitionKey]>> {
    let mut keys = reserved_vec::<PartitionKey>(n)?;
    for &raw in base_keys_bytes.as_chunks::<8>().0 {
        let key = PartitionKey::new(u64::from_le_bytes(raw)).map_err(|_| corrupt())?;
        keys.push(key);
    }
    Ok(keys.into_boxed_slice())
}

/// Validates an encoded compact flat-CSR topology stream in pure safe Rust
/// without allocating a graph instance, returning its validated strictly
/// ascending `base_keys`.
///
/// Rejects empty (`n == 0`), truncated/trailing streams, header mismatches,
/// non-zero reserved bytes, non-ascending or zero `base_keys`, mismatched
/// header edge counts, out-of-range levels/entries, degree overflows,
/// out-of-bounds or self edges, missing target layers, duplicate or unsorted
/// edges, non-maximal entry points, and unreachable layer-0 nodes. Callers
/// admit working memory via [`super::GraphMemoryModel::validate_only`].
pub(crate) fn validate_encoded(
    bytes: &[u8],
    n: usize,
    m: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Box<[PartitionKey]>> {
    let mut header = parse_header_and_levels(bytes, n, m, check)?;
    let base_keys_bytes = header.base_keys_bytes;
    let mut l0_byte_offsets = reserved_vec::<usize>(n)?;
    let entry = header.entry;

    for (node, &node_level) in header.levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        l0_byte_offsets.push(bytes.len() - header.rest.len());
        header.read_edge_list(node, 0, |_| {})?;
        for layer in 1..=node_level {
            header.read_edge_list(node, layer, |_| {})?;
        }
    }
    header.finish()?;

    // Verify directed layer-0 reachability from `entry` directly over the
    // validated encoded stream without allocating adjacency arrays.
    let reachable = is_l0_reachable(n, entry, check, |node| {
        let offset = l0_byte_offsets[node];
        let degree = usize::from(bytes[offset]);
        let start = offset + 1;
        let end = start + degree * size_of::<u16>();
        bytes[start..end]
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
    })?;
    if !reachable {
        return Err(corrupt());
    }
    check()?;
    materialize_base_keys(base_keys_bytes, n)
}

/// Encodes any canonical topology (flat-CSR [`Graph`] or canonically sorted
/// [`super::graph::MutableGraph`]) into its exact compact little-endian wire
/// representation.
///
/// Callers must supply strictly ascending `base_keys` (`len == n`) and strictly
/// ascending neighbor lists for every `(node, layer)` in `0..=levels[node]`,
/// and admit working memory via [`super::GraphMemoryModel`].
#[expect(
    clippy::too_many_arguments,
    reason = "shared compact little-endian topology encoder for CSR Graph and sorted MutableGraph"
)]
pub(super) fn encode_topology<'a>(
    n: usize,
    m: usize,
    max_level: u8,
    entry: u16,
    base_keys: &[PartitionKey],
    levels: &[u8],
    l0_edge_count: usize,
    upper_list_count: usize,
    upper_edge_count: usize,
    neighbors: impl Fn(usize, usize) -> &'a [u16],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    check()?;
    let length = encoded_len(n, upper_list_count, l0_edge_count, upper_edge_count);
    let mut out = reserved_vec::<u8>(length)?;
    let nodes = u16::try_from(n).map_err(|_| corrupt())?;
    let m = u8::try_from(m).map_err(|_| corrupt())?;
    let l0_edges = u32::try_from(l0_edge_count).map_err(|_| corrupt())?;
    let upper_edges = u32::try_from(upper_edge_count).map_err(|_| corrupt())?;
    out.extend_from_slice(&nodes.to_le_bytes());
    out.push(m);
    out.push(max_level);
    out.extend_from_slice(&entry.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&l0_edges.to_le_bytes());
    out.extend_from_slice(&upper_edges.to_le_bytes());
    for (idx, &key) in base_keys.iter().enumerate() {
        if idx % 256 == 0 {
            check()?;
        }
        out.extend_from_slice(&key.get().to_le_bytes());
    }
    out.extend_from_slice(levels);
    for (node, &node_level) in levels.iter().enumerate() {
        if node % 64 == 0 {
            check()?;
        }
        for layer in 0..=usize::from(node_level) {
            let list = neighbors(node, layer);
            out.push(u8::try_from(list.len()).map_err(|_| corrupt())?);
            for &target in list {
                out.extend_from_slice(&target.to_le_bytes());
            }
        }
    }
    debug_assert_eq!(out.len(), length);
    check()?;
    Ok(out)
}

/// Encodes an already-canonical flat-CSR [`Graph`] into its exact compact
/// little-endian wire representation.
///
/// Callers admit working memory via [`super::GraphMemoryModel`].
pub(super) fn encode_graph(graph: &Graph, check: &dyn Fn() -> Result<()>) -> Result<Vec<u8>> {
    encode_topology(
        graph.node_count(),
        graph.connectivity(),
        graph.max_level(),
        graph.entry(),
        graph.base_keys(),
        graph.levels(),
        graph.l0_edge_count(),
        graph.upper_list_count(),
        graph.upper_edge_count(),
        |node, layer| graph.neighbors(node, layer),
        check,
    )
}

/// Validates and decodes a compact little-endian stream directly into exact
/// flat-CSR arrays in a single pass over the adjacency payload.
///
/// Always enforces every structural CSR invariant, strictly ascending nonzero
/// `base_keys`, and exact header edge counts fail-closed so decoded graphs are
/// panic-free. Directed layer-0 reachability is audited by `Index::verify`
/// through [`validate_encoded`] rather than on cold search restores (ADR 0019).
pub(super) fn decode_graph(
    bytes: &[u8],
    n: usize,
    m: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<Graph> {
    let mut header = parse_header_and_levels(bytes, n, m, check)?;
    let (max_level, entry) = (header.max_level, header.entry);
    let base_keys = materialize_base_keys(header.base_keys_bytes, n)?;
    let mut levels = reserved_vec::<u8>(n)?;
    levels.extend_from_slice(header.levels);

    let mut l0_offsets = reserved_vec::<u32>(n + 1)?;
    let mut l0_edges = reserved_vec::<u16>(header.total_l0_edges)?;
    let (mut upper_node_base, mut upper_offsets, mut upper_edges) = if max_level > 0 {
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
        l0_offsets.push(l0_edges.len() as u32);
        header.read_edge_list(node, 0, |target| l0_edges.push(target))?;

        if max_level > 0 {
            if node_level == 0 {
                upper_node_base.push(u32::MAX);
            } else {
                upper_node_base.push(upper_offsets.len() as u32);
                for layer in 1..=node_level {
                    upper_offsets.push(upper_edges.len() as u32);
                    header.read_edge_list(node, layer, |target| upper_edges.push(target))?;
                }
            }
        }
    }
    header.finish()?;
    l0_offsets.push(l0_edges.len() as u32);
    if max_level > 0 {
        upper_offsets.push(upper_edges.len() as u32);
    }
    check()?;

    Ok(Graph::from_csr_parts(
        n,
        m,
        max_level,
        entry,
        base_keys,
        levels.into_boxed_slice(),
        l0_offsets.into_boxed_slice(),
        l0_edges.into_boxed_slice(),
        upper_node_base.into_boxed_slice(),
        upper_offsets.into_boxed_slice(),
        upper_edges.into_boxed_slice(),
    ))
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}
