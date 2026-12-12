//! Versioned neural-policy decision encoding for the Sichuan mahjong simulator.
//!
//! The crate is an optional layer over the simulator core: it observes only
//! the public player-visible observation boundaries
//! ([`sichuan_mahjong_sim::Decision`], [`sichuan_mahjong_sim::PlayerObservation`],
//! and [`sichuan_mahjong_sim::DecisionObservation`]) and produces state and
//! candidate features for learning and inference.
//! [`encoding`] provides the frozen v1 flat `f32` encoder; [`encoding_v2`]
//! provides the structured v2 integer-ID encoder; [`collection`] holds the
//! shared seed-split and wire-action helpers used by the Python environment
//! binding. The core has no dependency on this crate.

#![forbid(unsafe_code)]

pub mod collection;
pub mod encoding;
pub mod encoding_v2;
