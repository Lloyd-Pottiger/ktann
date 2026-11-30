//! Minimal namespace-owned disk scratch workspace ledger.

use std::fmt;
use std::path::PathBuf;

use crate::api::{Error, Result};

use super::corrupt;
use super::wire::{Decoder, Encoder};

const MAX_WORKSPACE_ROOT_BYTES: usize = 3900;

/// Namespace-scoped disk workspace ownership surviving abort and ordinary index drop.
///
/// Only persisted when a build spills to disk or collaborates across multiple workers
/// (`!in_memory`). The random token identifies one owned child directory of `root`.
/// `memory_bytes` is retained for resume safety until `max_halo_leaves` is bound in `plan.bin`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildWorkspace {
    pub(crate) root: PathBuf,
    pub(crate) token: [u8; 32],
    pub(crate) collaborative: bool,
    pub(crate) memory_bytes: usize,
}

impl BuildWorkspace {
    pub(crate) fn directory(&self) -> PathBuf {
        self.root.join(
            self.token
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        )
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !self.root.is_absolute()
            || self
                .root
                .to_str()
                .is_none_or(|p| p.len() > MAX_WORKSPACE_ROOT_BYTES || p.contains('\0'))
            || self.token == [0; 32]
            || self.memory_bytes == 0
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

impl fmt::Debug for BuildWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildWorkspace")
            .field("collaborative", &self.collaborative)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(e: &mut Encoder, w: &BuildWorkspace) -> Result<()> {
    w.validate()?;
    e.sized_bytes(
        w.root
            .to_str()
            .ok_or_else(Error::invalid_argument)?
            .as_bytes(),
        MAX_WORKSPACE_ROOT_BYTES,
    )?;
    e.bytes(&w.token);
    e.u8(u8::from(w.collaborative));
    e.u64(w.memory_bytes as u64);
    Ok(())
}

pub(super) fn decode(d: &mut Decoder) -> Result<BuildWorkspace> {
    let path = d.sized_bytes(MAX_WORKSPACE_ROOT_BYTES)?;
    let root = PathBuf::from(std::str::from_utf8(&path).map_err(|_| corrupt())?);
    let token = d.array()?;
    let collaborative = match d.u8()? {
        0 => false,
        1 => true,
        _ => return Err(corrupt()),
    };
    let memory_bytes = usize::try_from(d.u64()?).map_err(|_| corrupt())?;
    let value = BuildWorkspace {
        root,
        token,
        collaborative,
        memory_bytes,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
