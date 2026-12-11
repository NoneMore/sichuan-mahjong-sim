//! Versioned neural-policy decision encoding for the Sichuan mahjong simulator.
//!
//! The crate is an optional layer over the simulator core: it observes only
//! the public [`sichuan_mahjong_sim::Decision`] boundary and produces numeric
//! state and candidate features for learning and inference.
//! [`encoding`] provides the v1 feature encoder; [`collection`] holds the
//! shared seed-split, wire-action, and build-info helpers used by the Python
//! environment binding. The core has no dependency on this crate.

#![forbid(unsafe_code)]

pub mod collection;
pub mod encoding;
