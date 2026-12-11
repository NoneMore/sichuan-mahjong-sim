//! Frozen train/validation/test split, based on the deal seed alone.

use sha2::{Digest, Sha256};

/// Fixed split algorithm identifier.
pub const SPLIT_ALGORITHM: &str = "seed-sha256-80-10-10-v1";

/// Dataset split assigned to one seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Split {
    /// Training bucket, 0 through 79.
    Train,
    /// Validation bucket, 80 through 89.
    Validation,
    /// Test bucket, 90 through 99.
    Test,
}

impl Split {
    /// Stable lowercase report name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Validation => "validation",
            Split::Test => "test",
        }
    }
}

/// Computes the frozen split bucket in `0..100`.
///
/// ```text
/// digest = SHA256(ASCII("bc-split-v1") || byte(0) || u64_big_endian(seed))
/// bucket = unsigned_big_endian(digest[0:8]) % 100
/// ```
pub fn split_bucket(seed: u64) -> u8 {
    let mut hasher = Sha256::new();
    hasher.update(b"bc-split-v1");
    hasher.update([0u8]);
    hasher.update(seed.to_be_bytes());
    let digest = hasher.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    (u64::from_be_bytes(head) % 100) as u8
}

/// Assigns the frozen split: `0..=79` train, `80..=89` validation, `90..=99`
/// test.
pub fn seed_split(seed: u64) -> Split {
    match split_bucket(seed) {
        0..=79 => Split::Train,
        80..=89 => Split::Validation,
        _ => Split::Test,
    }
}
