//! Byte accounting and bounded growth of the buffers a partition body decoder
//! fills page by page.

use std::ops::Add;

use crate::api::{Error, ErrorKind, Result};

/// The bytes growable buffers hold (`held`, by allocated capacity) and fill
/// (`used`, by length).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Footprint {
    pub(crate) held: usize,
    pub(crate) used: usize,
}

impl Footprint {
    /// A fixed allocation of `bytes`, all of them used.
    pub(crate) const fn fixed(bytes: usize) -> Self {
        Self {
            held: bytes,
            used: bytes,
        }
    }

    /// The footprint of `vec`'s heap buffer.
    pub(crate) fn of<T>(vec: &Vec<T>) -> Self {
        Self {
            held: vec.capacity().saturating_mul(size_of::<T>()),
            used: vec.len().saturating_mul(size_of::<T>()),
        }
    }
}

impl Add for Footprint {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            held: self.held.saturating_add(other.held),
            used: self.used.saturating_add(other.used),
        }
    }
}

/// Makes room in `vec` for `additional` more items, growing it at least
/// geometrically but never past `limit` items unless those items need more.
///
/// A buffer filled over many pages is thus copied O(1) times per item, a
/// buffer `limit` bounds (a Header entry count) never holds slack past it, and
/// an empty buffer filled by one page is allocated exactly. Allocation failure
/// is `LimitExceeded`.
pub(crate) fn grow_within<T>(vec: &mut Vec<T>, additional: usize, limit: usize) -> Result<()> {
    let needed = vec
        .len()
        .checked_add(additional)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    if needed <= vec.capacity() {
        return Ok(());
    }
    let target = vec.capacity().saturating_mul(2).min(limit).max(needed);
    vec.try_reserve_exact(target - vec.len())
        .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))
}

#[cfg(test)]
mod tests {
    use super::grow_within;

    #[test]
    fn growth_is_exact_for_one_page_geometric_after_and_bounded_by_the_limit() {
        let mut vec: Vec<u64> = Vec::new();
        grow_within(&mut vec, 100, 1_000).unwrap();
        assert_eq!(vec.capacity(), 100);
        vec.resize(100, 0);
        grow_within(&mut vec, 10, 1_000).unwrap();
        assert_eq!(vec.capacity(), 200);
        vec.resize(200, 0);
        grow_within(&mut vec, 10, 250).unwrap();
        assert_eq!(vec.capacity(), 250);
        vec.resize(250, 0);
        grow_within(&mut vec, 5, 250).unwrap();
        assert_eq!(vec.capacity(), 255);
    }
}
