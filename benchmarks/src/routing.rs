//! Frozen-dataset experiment settings shared by CLI workers and reports.
use serde::{Deserialize, Serialize};

/// Fully resolved experiment inputs. Unknown fields are rejected, including typos.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Experiment {
    /// Per-operation production routing working memory.
    pub routing_working_bytes: usize,
    /// Existing construction sampling control.
    pub sample_items: usize,
    /// Per-worker construction/serving/refinement memory ceiling.
    pub build_memory_bytes: usize,
    /// Per-worker Bulk Build disk-scratch byte ceiling.
    pub build_scratch_bytes: u64,
}

impl Default for Experiment {
    fn default() -> Self {
        Self {
            routing_working_bytes: 512 << 20,
            sample_items: 1024,
            build_memory_bytes: 1 << 30,
            build_scratch_bytes: 64 << 30,
        }
    }
}

#[cfg(feature = "backend")]
impl Experiment {
    /// Decodes a command-line experiment and validates its semantic and
    /// resource inputs before a worker creates an index.
    pub fn parse(json: &str) -> Result<Self, String> {
        let experiment: Self = serde_json::from_str(json)
            .map_err(|e| format!("invalid routing experiment JSON: {e}"))?;
        if experiment.sample_items < 2 {
            return Err("routing experiment sample_items must be at least 2".into());
        }
        if experiment.routing_working_bytes == 0
            || experiment.build_memory_bytes == 0
            || experiment.build_scratch_bytes == 0
        {
            return Err("routing experiment controls must be positive".into());
        }
        Ok(experiment)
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

    /// Applies explicit memory/scratch ceilings at their Bulk Build owner.
    pub fn worker(&self, workspace: std::path::PathBuf) -> ktann::api::BulkWorkerOptions {
        ktann::api::BulkWorkerOptions::new()
            .with_workspace(workspace)
            .and_then(|w| w.with_memory_bytes(self.build_memory_bytes))
            .and_then(|w| w.with_scratch_bytes(self.build_scratch_bytes))
            .expect("validated routing experiment worker options")
    }
}
