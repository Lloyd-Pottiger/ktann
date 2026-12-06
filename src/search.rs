//! Numeric semantics, exact predicates, bounded traversal, and reranking.
//!
//! Search stages share one snapshot. The Partition Cache validates bodies
//! against snapshot Headers; traversal accounts for budgets and topology;
//! RaBitQ selects approximate candidates before exact Vector Record reranking.

pub(crate) mod cache;
pub(crate) mod candidates;
pub(crate) mod local_hnsw;
pub(crate) mod numeric;
pub(crate) mod plan;
pub(crate) mod predicate;
pub(crate) mod rabitq;
pub(crate) mod rerank;
pub(crate) mod rotation;
pub(crate) mod traverse;

#[cfg(test)]
mod test_support;

use std::time::{Duration, Instant};

/// Target wall-clock slice between cooperative async yields in CPU-bound loops.
const COOP_YIELD_INTERVAL: Duration = Duration::from_micros(350);

/// Deterministic dimension-weighted work ceiling before forcing a cooperative yield.
const COOP_WORK_BUDGET: usize = 1_000_000;

/// Minimum accumulated work between clock polls, avoiding per-item clock overhead.
const COOP_TIME_CHECK_THRESHOLD: usize = 65_536;

/// Returns the level-scaled beam width shared by search and foreground writes.
/// The configured leaf-level width halves toward the root and never drops
/// below one.
pub(crate) fn beam_width(leaf_beam: u32, level: u32) -> u32 {
    leaf_beam
        .checked_shr(level.saturating_sub(1))
        .unwrap_or(0)
        .max(1)
}

/// Gives ready-only backends and cached CPU loops an explicit scheduling boundary.
/// This is execution fairness, not a search budget: callers still process every
/// admitted entry in order. Check both sides so cancellation cannot start a new
/// batch after another task runs.
pub(crate) async fn cooperate(
    check: &(impl Fn() -> crate::api::Result<()> + Sync),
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
    #[cfg(test)]
    clock_checks: usize,
}

impl CoopBudget {
    /// Creates a fresh cooperative budget without eagerly reading the clock.
    pub(crate) const fn new() -> Self {
        Self {
            work: 0,
            next_clock_check: COOP_TIME_CHECK_THRESHOLD,
            last_yield: None,
            #[cfg(test)]
            clock_checks: 0,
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
            #[cfg(test)]
            {
                self.clock_checks += 1;
            }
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

    /// Returns accumulated unyielded work units for unit tests.
    #[cfg(test)]
    pub(crate) const fn work(&self) -> usize {
        self.work
    }

    /// Returns how many times `consume` polled the monotonic clock in unit tests.
    #[cfg(test)]
    pub(crate) const fn clock_checks(&self) -> usize {
        self.clock_checks
    }
}

#[cfg(test)]
mod tests {
    use super::{COOP_TIME_CHECK_THRESHOLD, COOP_WORK_BUDGET, CoopBudget, beam_width};

    #[test]
    fn beam_width_halves_toward_the_root_with_minimum_one() {
        assert_eq!(beam_width(32, 1), 32);
        assert_eq!(beam_width(32, 2), 16);
        assert_eq!(beam_width(32, 3), 8);
        assert_eq!(beam_width(32, 4), 4);
        assert_eq!(beam_width(32, 5), 2);
        assert_eq!(beam_width(32, 6), 1);
        assert_eq!(beam_width(32, 40), 1);
        assert_eq!(beam_width(1, 1), 1);
        assert_eq!(beam_width(3, 2), 1);
    }

    #[tokio::test]
    async fn coop_budget_polls_clock_at_threshold_cadence() {
        let mut budget = CoopBudget::new();
        let ok = || Ok(());

        // Below the threshold, the monotonic clock is never polled.
        budget
            .consume(COOP_TIME_CHECK_THRESHOLD - 1, &ok)
            .await
            .unwrap();
        assert_eq!(budget.clock_checks(), 0);
        assert_eq!(budget.work(), COOP_TIME_CHECK_THRESHOLD - 1);

        // Crossing the threshold polls once and seeds `last_yield` without yielding.
        budget.consume(1, &ok).await.unwrap();
        assert_eq!(budget.clock_checks(), 1);
        assert_eq!(budget.work(), COOP_TIME_CHECK_THRESHOLD);

        // Another 65,535 units spread across many small `consume` calls must NOT
        // poll the clock again until the next threshold interval is reached.
        let mut remaining = COOP_TIME_CHECK_THRESHOLD - 1;
        while remaining > 0 {
            let step = remaining.min(1_024);
            budget.consume(step, &ok).await.unwrap();
            remaining -= step;
        }
        assert_eq!(
            budget.clock_checks(),
            1,
            "small consumes within one threshold window must not re-poll Instant::now()"
        );

        // Crossing the second threshold triggers exactly the second poll.
        budget.consume(1, &ok).await.unwrap();
        assert_eq!(budget.clock_checks(), 2);

        // Explicit yield resets both work and the next-clock-check watermark.
        budget.yield_now(&ok).await.unwrap();
        assert_eq!(budget.work(), 0);
        budget
            .consume(COOP_TIME_CHECK_THRESHOLD - 1, &ok)
            .await
            .unwrap();
        assert_eq!(budget.clock_checks(), 2);
        budget.consume(1, &ok).await.unwrap();
        assert_eq!(budget.clock_checks(), 3);

        // A multi-threshold burst polls once and advances the watermark past the
        // burst by a full threshold rather than back-logging extra polls.
        budget
            .consume(COOP_TIME_CHECK_THRESHOLD * 3, &ok)
            .await
            .unwrap();
        assert_eq!(budget.clock_checks(), 4);
        budget
            .consume(COOP_TIME_CHECK_THRESHOLD - 1, &ok)
            .await
            .unwrap();
        assert_eq!(budget.clock_checks(), 4);

        // Hitting the hard work ceiling yields and resets the window cleanly.
        budget.consume(COOP_WORK_BUDGET, &ok).await.unwrap();
        assert_eq!(budget.work(), 0);
        budget
            .consume(COOP_TIME_CHECK_THRESHOLD - 1, &ok)
            .await
            .unwrap();
        assert_eq!(budget.clock_checks(), 4);
    }
}
