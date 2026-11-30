//! Compact tagged per-unit worker lease and homomorphic multiset digest record.

use std::fmt;

use crate::api::{Error, Result};
use crate::bulk::LtHash;

use super::corrupt;
use super::wire::{Decoder, Encoder};

const STATE_LEASED: u8 = 0;
const STATE_COMPLETE: u8 = 1;

/// Persistent lease or completion digest for one `BuildUnit`.
///
/// Absent keys in `[0..unit_count)` are implicitly unclaimed. A leased unit
/// encodes only its epoch, non-zero owner token, and positive expiry (~50 bytes
/// on the wire); a completed unit appends the item counts and 512-bit `LtHash`
/// conservation digests (~266 bytes).
#[derive(Clone, Eq, PartialEq)]
// Avoid heap allocation per decoded BuildUnit; wire encoding omits digests on Leased.
#[allow(clippy::large_enum_variant)]
pub enum BuildUnit {
    /// Unit currently leased by an active worker; absent digests keep lease rows compact.
    Leased {
        /// Build attempt epoch bound to this lease.
        epoch: u64,
        /// Non-zero worker owner token holding the lease.
        owner: [u8; 32],
        /// Lease expiration timestamp in Unix milliseconds.
        expires_ms: u64,
    },
    /// Completed unit carrying immutable item counts and homomorphic multiset digests.
    Complete {
        /// Build attempt epoch bound to this completed unit.
        epoch: u64,
        /// Worker owner token that completed the unit.
        owner: [u8; 32],
        /// Last lease expiration timestamp in Unix milliseconds (or zero if unleased).
        expires_ms: u64,
        /// Primary item count (records or trees) accounted for by this unit.
        records: u64,
        /// Number of serving key-value pairs emitted or validated by this unit.
        kv_count: u64,
        /// Auxiliary count (e.g. internal partitions or refinement proposals).
        aux_count: u64,
        /// 512-bit homomorphic multiset digest of emitted or validated serving KVs.
        kv_lthash: LtHash,
        /// Auxiliary 512-bit homomorphic digest (e.g. membership or edge definitions).
        aux_lthash: LtHash,
        /// Secondary auxiliary 512-bit homomorphic digest (e.g. parent-child edges).
        aux2_lthash: LtHash,
    },
}

impl BuildUnit {
    /// Returns the build attempt epoch bound to this unit.
    #[must_use]
    pub(crate) const fn epoch(&self) -> u64 {
        match *self {
            Self::Leased { epoch, .. } | Self::Complete { epoch, .. } => epoch,
        }
    }

    /// Returns whether this unit has completed.
    #[must_use]
    pub(crate) const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete { .. })
    }

    /// Returns whether this unit currently holds an unexpired lease at `now_ms`.
    #[must_use]
    pub(crate) const fn is_active_lease(&self, now_ms: u64) -> bool {
        matches!(*self, Self::Leased { expires_ms, .. } if expires_ms > now_ms)
    }

    /// Returns whether this unit is actively leased by `(epoch, owner)`.
    #[must_use]
    pub(crate) fn is_leased_by(&self, expected_epoch: u64, expected_owner: [u8; 32]) -> bool {
        matches!(
            *self,
            Self::Leased { epoch, owner, .. }
                if epoch == expected_epoch && owner == expected_owner
        )
    }

    pub(crate) fn validate(&self) -> Result<()> {
        match *self {
            Self::Leased {
                epoch,
                owner,
                expires_ms,
            } => {
                if epoch == 0 || owner == [0; 32] || expires_ms == 0 {
                    return Err(Error::invalid_argument());
                }
            }
            Self::Complete { epoch, .. } => {
                if epoch == 0 {
                    return Err(Error::invalid_argument());
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for BuildUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leased {
                epoch, expires_ms, ..
            } => f
                .debug_struct("BuildUnit::Leased")
                .field("epoch", epoch)
                .field("expires_ms", expires_ms)
                .finish_non_exhaustive(),
            Self::Complete {
                epoch, kv_count, ..
            } => f
                .debug_struct("BuildUnit::Complete")
                .field("epoch", epoch)
                .field("kv_count", kv_count)
                .finish_non_exhaustive(),
        }
    }
}

pub(super) fn encode(e: &mut Encoder, u: &BuildUnit) -> Result<()> {
    u.validate()?;
    match u {
        BuildUnit::Leased {
            epoch,
            owner,
            expires_ms,
        } => {
            e.u8(STATE_LEASED);
            e.u64(*epoch);
            e.bytes(owner);
            e.u64(*expires_ms);
        }
        BuildUnit::Complete {
            epoch,
            owner,
            expires_ms,
            records,
            kv_count,
            aux_count,
            kv_lthash,
            aux_lthash,
            aux2_lthash,
        } => {
            e.u8(STATE_COMPLETE);
            e.u64(*epoch);
            e.bytes(owner);
            e.u64(*expires_ms);
            e.u64(*records);
            e.u64(*kv_count);
            e.u64(*aux_count);
            e.bytes(&kv_lthash.encode());
            e.bytes(&aux_lthash.encode());
            e.bytes(&aux2_lthash.encode());
        }
    }
    Ok(())
}

pub(super) fn decode(d: &mut Decoder) -> Result<BuildUnit> {
    let state = d.u8()?;
    let epoch = d.u64()?;
    let owner = d.array()?;
    let expires_ms = d.u64()?;
    let u = match state {
        STATE_LEASED => BuildUnit::Leased {
            epoch,
            owner,
            expires_ms,
        },
        STATE_COMPLETE => {
            let records = d.u64()?;
            let kv_count = d.u64()?;
            let aux_count = d.u64()?;
            let kv_lthash = LtHash::decode(&d.array()?);
            let aux_lthash = LtHash::decode(&d.array()?);
            let aux2_lthash = LtHash::decode(&d.array()?);
            BuildUnit::Complete {
                epoch,
                owner,
                expires_ms,
                records,
                kv_count,
                aux_count,
                kv_lthash,
                aux_lthash,
                aux2_lthash,
            }
        }
        _ => return Err(corrupt()),
    };
    u.validate().map_err(|_| corrupt())?;
    Ok(u)
}
