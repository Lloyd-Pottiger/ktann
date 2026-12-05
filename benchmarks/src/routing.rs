//! Frozen-dataset experiment settings shared by CLI workers and reports.
use ktann::api::{LocalGraphConfig, RoutingMode, SearchOptions};
use serde::{Deserialize, Serialize};

/// Production routing policies compared over the same frozen dataset.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Production exact tree routing.
    #[default]
    Exact,
    /// Production partition-local graph routing.
    PartitionLocalHnsw,
}

/// Fully resolved experiment inputs. Unknown fields are rejected, including typos.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Experiment {
    /// Routing policy; all policies use the same graph-index serving format.
    pub mode: Mode,
    /// Graph maximum upper-layer degree.
    pub m: u32,
    /// Graph construction expansion.
    pub ef_construction: u32,
    /// Little-endian u64 in the first eight bytes of the existing 32-byte graph seed.
    pub graph_seed: u64,
    /// Requested query expansion (effective expansion is also bounded by beam/n).
    pub ef_search: u32,
    /// Per-operation production routing working memory.
    pub routing_working_bytes: usize,
    /// Existing construction sampling control.
    pub sample_items: usize,
    /// Per-worker construction/serving/refinement memory ceiling.
    pub build_memory_bytes: usize,
    /// Per-worker scratch and artifact byte ceiling.
    pub build_scratch_bytes: u64,
    /// Optional Bulk Build pre-activation validation toggle (defaults to `false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validate_before_activate: Option<bool>,
}

impl Default for Experiment {
    fn default() -> Self {
        Self {
            mode: Mode::Exact,
            m: 16,
            ef_construction: 200,
            graph_seed: 0,
            ef_search: 200,
            routing_working_bytes: 256 << 20,
            sample_items: 1024,
            build_memory_bytes: 1 << 30,
            build_scratch_bytes: 64 << 30,
            validate_before_activate: None,
        }
    }
}

impl Experiment {
    /// Validates semantic and resource inputs before a worker creates an index.
    pub fn validate(&self) -> Result<(), String> {
        self.graph().map_err(|e| e.to_string())?;
        if self.sample_items < 2 {
            return Err("routing experiment sample_items must be at least 2".into());
        }
        if self.ef_search == 0
            || self.routing_working_bytes == 0
            || self.build_memory_bytes == 0
            || self.build_scratch_bytes == 0
        {
            return Err("routing experiment controls must be positive".into());
        }
        Ok(())
    }

    /// Resolves semantic Bulk Build options for the native runner and bridge.
    pub fn bulk_options(&self, refinement_rounds: Option<u8>) -> ktann::api::BulkBuildOptions {
        let mut opts = ktann::api::BulkBuildOptions::new()
            .with_sample_items(self.sample_items)
            .expect("validated routing experiment sample_items");
        if let Some(rounds) = refinement_rounds {
            opts = opts
                .with_refinement_rounds(rounds)
                .expect("validated routing experiment refinement_rounds");
        }
        opts
    }

    /// Applies explicit memory/scratch ceilings and validation toggle at their Bulk Build owner.
    pub fn worker(&self, workspace: std::path::PathBuf) -> ktann::api::BulkWorkerOptions {
        ktann::api::BulkWorkerOptions::new()
            .with_workspace(workspace)
            .and_then(|w| w.with_memory_bytes(self.build_memory_bytes))
            .and_then(|w| w.with_graph_memory_bytes(self.build_memory_bytes))
            .and_then(|w| w.with_scratch_bytes(self.build_scratch_bytes))
            .expect("validated routing experiment worker options")
            .with_validate_before_activate(self.validate_before_activate.unwrap_or(false))
    }

    /// Persistent graph parameters, identical across routing policies.
    pub fn graph(&self) -> ktann::api::Result<LocalGraphConfig> {
        let mut seed = [0; 32];
        seed[..8].copy_from_slice(&self.graph_seed.to_le_bytes());
        LocalGraphConfig::new(self.m, self.ef_construction, seed)
    }

    /// Production routing selection for the frozen fixture.
    pub fn production_mode(&self) -> RoutingMode {
        match self.mode {
            Mode::PartitionLocalHnsw => RoutingMode::PartitionLocalHnsw,
            Mode::Exact => RoutingMode::Exact,
        }
    }

    /// Applies the experiment's routing mode and, for HNSW, its `ef_search`.
    pub fn apply_search_options(
        &self,
        options: SearchOptions,
    ) -> ktann::api::Result<SearchOptions> {
        let options = options.with_routing_mode(self.production_mode());
        match self.mode {
            Mode::PartitionLocalHnsw => options.with_ef_search(self.ef_search as usize),
            Mode::Exact => Ok(options),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_before_activate_defaults_false_and_forwards_override() {
        let default_exp: Experiment = serde_json::from_str("{}").unwrap();
        assert_eq!(default_exp.validate_before_activate, None);
        assert!(
            !default_exp
                .worker(std::path::PathBuf::from("/tmp/ws"))
                .validate_before_activate()
        );

        let enabled: Experiment =
            serde_json::from_str(r#"{"validate_before_activate": true}"#).unwrap();
        assert_eq!(enabled.validate_before_activate, Some(true));
        assert!(
            enabled
                .worker(std::path::PathBuf::from("/tmp/ws"))
                .validate_before_activate()
        );

        let disabled: Experiment =
            serde_json::from_str(r#"{"validate_before_activate": false}"#).unwrap();
        assert_eq!(disabled.validate_before_activate, Some(false));
        assert!(
            !disabled
                .worker(std::path::PathBuf::from("/tmp/ws"))
                .validate_before_activate()
        );
    }
}
