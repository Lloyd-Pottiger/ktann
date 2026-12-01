//! Cancellation and admission ownership for bounded foreground CPU tasks.

use tokio_util::sync::DropGuard;

use super::{CancellationToken, check_control};
use crate::api::{Error, ErrorKind, OperationOptions, Result};

/// Binds a drop-triggered child cancellation token to `base` so dropping the
/// owning async future immediately cancels synchronous CPU/disk loops.
pub(crate) fn drop_guarded_options(base: &OperationOptions) -> (OperationOptions, DropGuard) {
    let token = match base.cancellation() {
        Some(parent) => parent.child_token(),
        None => CancellationToken::new(),
    };
    let guard = token.clone().drop_guard();
    (base.clone().with_cancellation(token), guard)
}

/// Keeps heavy CPU work off Tokio and cancels it when its owning future drops.
/// Existing foreground admission bounds the number of these owned tasks.
pub(super) async fn controlled_compute<T: Send + 'static>(
    options: OperationOptions,
    keep_alive: impl Send + 'static,
    work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
) -> Result<T> {
    let (options, _guard) = drop_guarded_options(&options);
    tokio::task::spawn_blocking(move || {
        // Retain admission even after the owning async future is cancelled.
        let _keep_alive = keep_alive;
        check_control(&options)?;
        work(&options)
    })
    .await
    .map_err(|error| Error::with_source(ErrorKind::Other, error))?
}
