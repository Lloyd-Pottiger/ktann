//! Numeric semantics, exact predicates, bounded traversal, and reranking.
//!
//! Search stages share one snapshot. The Partition Cache validates bodies
//! against snapshot Headers; traversal accounts for budgets and topology;
//! RaBitQ selects approximate candidates before exact Vector Record reranking.

pub(crate) mod cache;
pub(crate) mod candidates;
pub(crate) mod numeric;
pub(crate) mod plan;
pub(crate) mod predicate;
pub(crate) mod rabitq;
pub(crate) mod rerank;
pub(crate) mod rotation;
pub(crate) mod traverse;

#[cfg(test)]
pub(crate) mod test_support;

use std::time::{Duration, Instant};

use crate::api::{Error, ErrorKind, Result};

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

/// Target wall-clock slice between cooperative async yields in CPU-bound loops.
const COOP_YIELD_INTERVAL: Duration = Duration::from_micros(350);

/// Deterministic dimension-weighted work ceiling before forcing a cooperative yield.
const COOP_WORK_BUDGET: usize = 1_000_000;

/// Minimum accumulated work between clock polls, avoiding per-item clock overhead.
const COOP_TIME_CHECK_THRESHOLD: usize = 65_536;

/// Returns the fanout-aware level-scaled beam width for search traversal.
///
/// Level 1 returns `leaf_beam` (at least 1). Level 2 balances sublinear
/// boundary probing (`isqrt(3 * leaf_beam / 2)`) against narrow-partition
/// capacity need (`ceil(leaf_beam / max(2, max_internal / 32))`), capped at
/// `leaf_beam / 2`. Levels `>= 3` halve gently from level 2 so deep trees
/// retain upper-level boundary coverage without over-expanding wide internal
/// partitions. Never drops below one.
pub(crate) const fn beam_width(leaf_beam: u32, level: u32, max_internal: u32) -> u32 {
    let base = if leaf_beam == 0 { 1 } else { leaf_beam };
    if level <= 1 {
        return base;
    }
    let half = base >> 1;
    let half = if half == 0 { 1 } else { half };
    let boundary = ((base as u64 * 3) / 2).isqrt() as u32;
    let capacity_div = max_internal / 32;
    let capacity_div = if capacity_div < 2 { 2 } else { capacity_div };
    let capacity_need = (base as u64).div_ceil(capacity_div as u64) as u32;
    let needed = if boundary > capacity_need {
        boundary
    } else {
        capacity_need
    };
    let l2 = if needed < half { needed } else { half };
    let width = if level == 2 {
        l2
    } else {
        match l2.checked_shr(level - 2) {
            Some(v) => v,
            None => 0,
        }
    };
    if width == 0 { 1 } else { width }
}

/// Gives ready-only backends and cached CPU loops an explicit scheduling boundary.
/// This is execution fairness, not a search budget: callers still process every
/// admitted entry in order. Check both sides so cancellation cannot start a new
/// batch after another task runs.
pub(crate) async fn cooperate(
    check: &(impl Fn() -> crate::api::Result<()> + Sync + ?Sized),
) -> crate::api::Result<()> {
    check()?;
    tokio::task::yield_now().await;
    check()
}

/// Work-budgeted cooperative yielder shared across search stages.
///
/// Checks cancellation and deadlines cheaply at every caller checkpoint, while
/// deferring `Instant::now()` until enough work has accumulated and yielding
/// to the async executor only after enough dimension-weighted work or
/// wall-clock time (~350 µs) has elapsed.
pub(crate) struct CoopBudget {
    work: usize,
    next_clock_check: usize,
    last_yield: Option<Instant>,
}

impl CoopBudget {
    /// Creates a fresh cooperative budget without eagerly reading the clock.
    pub(crate) const fn new() -> Self {
        Self {
            work: 0,
            next_clock_check: COOP_TIME_CHECK_THRESHOLD,
            last_yield: None,
        }
    }

    /// Charges `units` of CPU work, checks operation control, and yields when
    /// either the work budget or wall-clock time slice is exhausted.
    pub(crate) async fn consume(
        &mut self,
        units: usize,
        check: &(impl Fn() -> crate::api::Result<()> + Sync),
    ) -> crate::api::Result<()> {
        check()?;
        self.work = self.work.saturating_add(units);
        if self.work >= COOP_WORK_BUDGET {
            self.yield_now(check).await?;
        } else if self.work >= self.next_clock_check {
            self.next_clock_check = self.work.saturating_add(COOP_TIME_CHECK_THRESHOLD);
            let now = Instant::now();
            match self.last_yield {
                None => self.last_yield = Some(now),
                Some(last) if now.saturating_duration_since(last) >= COOP_YIELD_INTERVAL => {
                    self.yield_now(check).await?;
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Explicitly yields to the async executor and resets the budget window.
    pub(crate) async fn yield_now(
        &mut self,
        check: &(impl Fn() -> crate::api::Result<()> + Sync),
    ) -> crate::api::Result<()> {
        cooperate(check).await?;
        self.work = 0;
        self.next_clock_check = COOP_TIME_CHECK_THRESHOLD;
        self.last_yield = Some(Instant::now());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{beam_width, grow_within};

    #[test]
    fn grow_within_is_exact_for_one_page_geometric_after_and_bounded_by_limit() {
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

    #[test]
    fn fanout_aware_beam_width_scales_across_fanout_beam_and_depth() {
        // Level 1 always preserves `leaf_beam` (floored at 1).
        for max_internal in [2_u32, 64, 512, 4_096, 8_192, 16_384] {
            assert_eq!(beam_width(0, 1, max_internal), 1);
            assert_eq!(beam_width(192, 1, max_internal), 192);
        }

        // Narrow internal partitions (<= 64) retain halving across all levels.
        for max_internal in [2_u32, 4, 64] {
            assert_eq!(beam_width(192, 2, max_internal), 96);
            assert_eq!(beam_width(192, 3, max_internal), 48);
            assert_eq!(beam_width(4, 2, max_internal), 2);
            assert_eq!(beam_width(4, 3, max_internal), 1);
        }

        // Wide internal partitions scale sublinearly at L2 across small and large
        // leaf beams, then halve gently across deeper levels.
        assert_eq!(beam_width(4, 2, 16_384), 2);
        assert_eq!(beam_width(16, 2, 16_384), 4);
        assert_eq!(beam_width(64, 2, 16_384), 9);
        assert_eq!(beam_width(64, 3, 16_384), 4);
        assert_eq!(beam_width(192, 2, 16_384), 16);
        assert_eq!(beam_width(192, 3, 16_384), 8);
        assert_eq!(beam_width(192, 4, 16_384), 4);
        assert_eq!(beam_width(384, 2, 16_384), 24);
        assert_eq!(beam_width(1_024, 2, 16_384), 39);
        assert_eq!(beam_width(1_024, 2, 256), 128);

        // Extreme levels and maximum u32 beams never overflow.
        assert_eq!(beam_width(16_384, u32::MAX, 16_384), 1);
        assert!(beam_width(u32::MAX, 2, 16_384) >= 1);

        // Monotonic: non-decreasing in `leaf_beam`, non-increasing in `max_internal`.
        let widths = [1_u32, 4, 16, 64, 192, 384, 1_024, 4_096];
        let fanouts = [2_u32, 64, 256, 512, 1_024, 4_096, 8_192, 16_384];
        for level in 1..=5 {
            for &m in &fanouts {
                for pair in widths.windows(2) {
                    assert!(beam_width(pair[0], level, m) <= beam_width(pair[1], level, m));
                }
            }
            for &lb in &widths {
                for pair in fanouts.windows(2) {
                    assert!(beam_width(lb, level, pair[0]) >= beam_width(lb, level, pair[1]));
                }
            }
        }
    }
}
