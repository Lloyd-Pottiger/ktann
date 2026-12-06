//! White-box storage, routing, and topology state-machine tests.
//!
//! These suites exercise internal `ktann` modules gated behind `test-support`
//! against `ktann_memory::MemoryBackend` (which lives in a separate crate and
//! therefore cannot be linked directly from `src/` library unit tests).

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod graph_split_interleaving;
mod membership;
mod merge_state_machine;
mod split_state_machine;
mod split_training;
mod storage_operations;
mod tree_manifest;
mod tree_routing;
