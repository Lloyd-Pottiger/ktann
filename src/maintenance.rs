//! Foreground routing and searchable split/merge state machines.
//!
//! This module owns record routing, exact foreground membership changes,
//! binary K-means tree shape, and the unified persistent split/merge state
//! machines (design `maintenance.md`). `routing` implements state-aware
//! descent from a tree's root (a cached root hint, or the authoritative root
//! named by `TreeManifest`) to one write-accepting Leaf Partition whose
//! `Header` alone is write-protected, plus lazy empty-root tree creation.
//! `mutation` orchestrates public insert, replacement upsert, delete,
//! and atomic batches over the storage module's typed membership operations
//! with whole-operation retries. `training` implements the deterministic binary
//! K-means split training (ADR 0015) whose target centroids the split state
//! machine publishes. `drain` holds the two-phase bounded drain batch machinery
//! for splits. `split` drives the atomic leaf split and expose-then-drain split
//! state machine (ADR 0014) that `routing` routes through; `merge` drives
//! single-transaction atomic merges and single-child root collapses (ADR 0008).

pub(crate) mod drain;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod fixup;
#[cfg(not(feature = "test-support"))]
pub(crate) mod fixup;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod merge;
#[cfg(not(feature = "test-support"))]
pub(crate) mod merge;
pub(crate) mod mutation;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod routing;
#[cfg(not(feature = "test-support"))]
pub(crate) mod routing;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod split;
#[cfg(not(feature = "test-support"))]
pub(crate) mod split;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod training;
#[cfg(not(feature = "test-support"))]
pub(crate) mod training;

/// Awaits `future`, returning [`crate::api::ErrorKind::Cancelled`] immediately
/// if `cancel` is already or becomes triggered.
async fn cancellable<T>(
    cancel: Option<&tokio_util::sync::CancellationToken>,
    future: impl std::future::Future<Output = crate::api::Result<T>>,
) -> crate::api::Result<T> {
    let Some(token) = cancel else {
        return future.await;
    };
    if token.is_cancelled() {
        return Err(crate::api::Error::new(crate::api::ErrorKind::Cancelled));
    }
    tokio::select! {
        biased;
        () = token.cancelled() => Err(crate::api::Error::new(crate::api::ErrorKind::Cancelled)),
        result = future => result,
    }
}
