//! Derives `KTANN_BUILD_ID`, a fingerprint of the library source and lockfile.
//!
//! Bulk Build Stage Artifacts, Unit Plans, Writer Grants, and Unit Receipts carry it so a
//! fleet mixing builds whose algorithms may write different bytes fails instead of breaking
//! the byte-determinism of Build Units. FNV-1a keeps the hash stable across toolchains.

use std::fs;
use std::path::{Path, PathBuf};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn fnv1a(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn main() {
    let mut files = Vec::new();
    collect(Path::new("src"), &mut files);
    files.push(PathBuf::from("Cargo.lock"));
    files.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for file in &files {
        if let Ok(bytes) = fs::read(file) {
            fnv1a(&mut hash, file.to_string_lossy().as_bytes());
            fnv1a(&mut hash, &(bytes.len() as u64).to_le_bytes());
            fnv1a(&mut hash, &bytes);
        }
    }
    println!("cargo:rustc-env=KTANN_BUILD_ID={hash:016x}");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.lock");
}
