//! The instrument: strings, hammers and soundboard.
//!
//! [`build`] turns the configuration into a [`crate::stage::PianoModel`]
//! (static physics: scale design, tuning, modes, radiation weights).
//! [`solver`] steps that model through time under the hammer strikes and
//! damper movements of an [`crate::stage::ActionOutput`].

pub mod build;
pub mod solver;
