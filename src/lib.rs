//! Physics-based piano synthesis: forces on keys and pedals in, sound out.
//!
//! The pipeline, described in `DESIGN.md`:
//!
//! ```text
//! MIDI ──touch──► Performance ──action──► ActionOutput ──solver──► InstrumentOutput ──room──► Sound
//!                 (key forces)            (hammer strikes,          (source signals)
//!                                          damper lifts)
//! ```
//!
//! The quickest way in:
//!
//! ```no_run
//! use sound_tracing::{Config, midi_to_sound};
//!
//! let config = Config::from_toml_file("piano.toml")?;
//! let midi = std::fs::read("piece.mid")?;
//! midi_to_sound(&midi, &config)?.to_wav("piece.wav")?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

// Validation code writes `!(x > 0.0)` on purpose: unlike `x <= 0.0` it also
// rejects NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod action;
pub mod audio;
pub mod config;
pub mod curve;
pub mod error;
pub mod harness;
pub mod input;
pub mod instrument;
pub mod metrics;
pub mod midi;
pub mod room;
pub mod stage;
mod synth;
pub mod touch;

pub use audio::{Sound, WavFormat};
pub use config::Config;
pub use error::{Error, Result};
pub use input::{Channel, ForceSample, Pedal, Performance, PressWindow};
pub use midi::MidiPerformance;
pub use synth::{Synthesizer, midi_to_sound, render};
