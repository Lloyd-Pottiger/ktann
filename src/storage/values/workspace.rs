//! Namespace-owned disk scratch workspace ledger.

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use crate::api::{BulkLoadOptions, BulkWorkerOptions, Error, Result};

use super::corrupt;
use super::wire::{Decoder, Encoder};

/// Namespace-scoped disk workspace ownership surviving abort and ordinary index drop.
/// Only persisted when a build spills to disk or collaborates across multiple workers.
/// The random token identifies one owned child directory of the configured workspace.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildWorkspace {
    pub(crate) options: BulkWorkerOptions,
    pub(crate) token: [u8; 32],
}

impl BuildWorkspace {
    pub(crate) fn directory(&self) -> PathBuf {
        self.options.workspace.join(
            self.token
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        )
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.options.validate()?;
        if self.token == [0; 32] {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

impl fmt::Debug for BuildWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildWorkspace").finish_non_exhaustive()
    }
}

pub(super) fn encode(e: &mut Encoder, w: &BuildWorkspace) -> Result<()> {
    w.validate()?;
    encode_options(e, &w.options)?;
    e.bytes(&w.token);
    Ok(())
}

pub(super) fn decode(d: &mut Decoder) -> Result<BuildWorkspace> {
    let options = decode_options(d)?;
    let token = d.array()?;
    let value = BuildWorkspace { options, token };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}

pub(super) fn encode_options(e: &mut Encoder, o: &BulkWorkerOptions) -> Result<()> {
    o.validate()?;
    e.sized_bytes(
        o.workspace
            .to_str()
            .ok_or_else(Error::invalid_argument)?
            .as_bytes(),
        3900,
    )?;
    e.u64(o.parallelism as u64);
    e.u64(o.distributed_workers as u64);
    e.u64(o.unit_lease.as_secs());
    e.u32(o.unit_lease.subsec_nanos());
    for n in [
        o.memory_bytes as u64,
        o.graph_memory_bytes as u64,
        o.scratch_bytes,
        o.load.max_mutations as u64,
        o.load.max_bytes as u64,
    ] {
        e.u64(n);
    }
    Ok(())
}

pub(super) fn decode_options(d: &mut Decoder) -> Result<BulkWorkerOptions> {
    let path = d.sized_bytes(3900)?;
    let workspace = PathBuf::from(std::str::from_utf8(&path).map_err(|_| corrupt())?);
    let parallelism = usize::try_from(d.u64()?).map_err(|_| corrupt())?;
    let distributed_workers = usize::try_from(d.u64()?).map_err(|_| corrupt())?;
    let lease_secs = d.u64()?;
    let lease_nanos = d.u32()?;
    if lease_nanos >= 1_000_000_000 {
        return Err(corrupt());
    }
    let options = BulkWorkerOptions {
        workspace,
        parallelism,
        distributed_workers,
        unit_lease: Duration::new(lease_secs, lease_nanos),
        memory_bytes: usize::try_from(d.u64()?).map_err(|_| corrupt())?,
        graph_memory_bytes: usize::try_from(d.u64()?).map_err(|_| corrupt())?,
        scratch_bytes: d.u64()?,
        load: BulkLoadOptions {
            max_mutations: usize::try_from(d.u64()?).map_err(|_| corrupt())?,
            max_bytes: usize::try_from(d.u64()?).map_err(|_| corrupt())?,
        },
    };
    options.validate().map_err(|_| corrupt())?;
    Ok(options)
}
