//! Cancellation and admission ownership for bounded foreground CPU tasks.
//!
//! Heavy CPU and blocking disk tasks offload via [`controlled_compute`],
//! binding a drop-triggered child `CancellationToken` (`drop_guarded_options`)
//! and moving the caller's admission token into the blocking closure so runtime
//! capacity remains accounted until the synchronous task actually exits.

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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_planning_cancels_only_its_child_and_retains_admission() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        };

        struct Held(Arc<AtomicBool>);

        impl Drop for Held {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let released = Arc::new(AtomicBool::new(false));
        let held = Held(released.clone());
        let caller = CancellationToken::new();
        let options = OperationOptions::default().with_cancellation(caller.clone());
        let (started_send, started) = tokio::sync::oneshot::channel();
        let (resume, wait) = mpsc::channel();
        let (finished_send, finished) = tokio::sync::oneshot::channel();
        let owner = tokio::spawn(async move {
            controlled_compute(options, held, move |control| {
                started_send.send(()).unwrap();
                wait.recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
                finished_send
                    .send(check_control(control).unwrap_err().kind())
                    .unwrap();
                Ok(())
            })
            .await
        });
        started.await.unwrap();
        owner.abort();
        assert!(owner.await.unwrap_err().is_cancelled());
        assert!(!released.load(Ordering::SeqCst));
        resume.send(()).unwrap();
        assert_eq!(finished.await.unwrap(), ErrorKind::Cancelled);
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while !released.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!caller.is_cancelled());
    }
}
