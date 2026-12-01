//! Note-level metrics: what each note sounds like, measured at the partial
//! frequencies the MIDI predicts.
//!
//! Signal-level distances say that two sounds differ; these say how, in
//! terms that map onto parameters of a piano model:
//!
//! | Measured per note | Model parameters it reflects |
//! |---|---|
//! | Frequency of the first partial | Tuning and stretch |
//! | Inharmonicity `B` fitted to the partial frequencies | String stiffness (core diameter, length, tension) |
//! | Levels of the partials just after the onset | Hammer felt, strike position, soundboard response |
//! | Decay rate of each partial | String losses, bridge coupling |
//! | Attack time | Hammer contact, soundboard and room build-up |
//! | Spectral centroid just after the onset | Overall brightness of the note |
//! | Gain of the partial levels with velocity | Velocity-to-hammer-speed curve |
//! | How much more the upper partials gain with velocity than the lower | Felt nonlinearity ("louder is brighter") |
//!
//! The analysis runs in three steps:
//!
//! 1. [`plan_notes`] reads the MIDI. For every note it lists the partials to
//!    expect, `fₙ = n·f₀·√(1 + B·n²)`, and marks each one that another
//!    sounding note (including notes held by a pedal) could contaminate: a
//!    partial is only trusted when no other note has a partial within a guard
//!    band of it.
//! 2. [`measure_notes`] measures the trusted partials in one signal.
//! 3. [`compare_notes`] pairs the measurements of reference and candidate
//!    note by note and summarizes the differences per register.

mod compare;
mod measure;
mod plan;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

pub use compare::{NoteMetrics, RegisterStats, compare_notes};
pub use measure::{NoteMeasurement, PartialMeasurement, estimate_midi_offset, measure_notes};
pub use plan::{NotePlan, PlannedNote, PlannedPartial, plan_notes};

/// Settings of the note-level analysis.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct NotesConfig {
    /// Whether the note-level metrics are computed when MIDI is available.
    pub enabled: bool,
    /// Frequency of A4 that tuning deviations are measured against, Hz.
    pub a4_hz: f64,
    /// Largest number of partials analysed per note.
    pub max_partials: usize,
    /// Partials above this frequency are not analysed, Hz.
    pub max_frequency_hz: f64,
    /// Width of the guard band, cents: a partial is not trusted when another
    /// sounding note has a partial closer than this (widened by what the
    /// inharmonicity of both notes leaves uncertain, and never narrower than
    /// the analysis can resolve).
    pub guard_cents: f64,
    /// A partial has to stand this far above the surrounding spectrum to be
    /// used, dB.
    pub min_snr_db: f64,
    /// Partials further than this below the strongest partial of their note
    /// are not used, dB.
    pub partial_range_db: f64,
    /// Time after the onset at which the analysis of a note starts, seconds.
    /// It skips the hammer noise.
    pub onset_skip_s: f64,
    /// Longest window used to measure partial frequencies, seconds.
    pub frequency_window_s: f64,
    /// Longest stretch of a note over which decay rates are fitted, seconds.
    pub decay_window_s: f64,
    /// How far from equal temperament the first partial is searched, cents.
    pub tuning_search_cents: f64,
    /// Largest offset between MIDI onsets and the audio that is searched for
    /// and removed, seconds. Zero takes the MIDI times as they are.
    pub midi_search_s: f64,
    /// Controller value from which a pedal counts as down.
    pub pedal_threshold: u8,
    /// Highest key that has a damper.
    pub last_damped_key: u8,
    /// Lowest keys of the second and later registers. The default splits the
    /// keyboard at every C from C2 to C7.
    pub register_edges: Vec<u8>,
}

impl Default for NotesConfig {
    fn default() -> Self {
        NotesConfig {
            enabled: true,
            a4_hz: 440.0,
            max_partials: 30,
            max_frequency_hz: 12_000.0,
            guard_cents: 25.0,
            min_snr_db: 15.0,
            partial_range_db: 60.0,
            onset_skip_s: 0.01,
            frequency_window_s: 0.25,
            decay_window_s: 2.0,
            tuning_search_cents: 40.0,
            midi_search_s: 0.05,
            pedal_threshold: 64,
            last_damped_key: 90,
            register_edges: vec![36, 48, 60, 72, 84, 96],
        }
    }
}

impl NotesConfig {
    pub fn validate(&self) -> Result<()> {
        let fail = |message: &str| Err(Error::Config(format!("metrics.notes: {message}")));
        if !(self.a4_hz > 300.0 && self.a4_hz < 600.0) {
            return fail("a4_hz is outside 300..600");
        }
        if !(1..=200).contains(&self.max_partials) {
            return fail("max_partials must be between 1 and 200");
        }
        if !(self.max_frequency_hz > 100.0 && self.max_frequency_hz.is_finite()) {
            return fail("max_frequency_hz must exceed 100");
        }
        if !(self.guard_cents > 0.0 && self.guard_cents <= 100.0) {
            return fail("guard_cents must lie in (0, 100]");
        }
        if !(self.min_snr_db >= 0.0 && self.partial_range_db > 0.0) {
            return fail("min_snr_db must not be negative and partial_range_db must be positive");
        }
        if !(0.0..=0.1).contains(&self.onset_skip_s) {
            return fail("onset_skip_s is outside 0..=0.1");
        }
        if !(self.frequency_window_s >= 0.05 && self.frequency_window_s <= 2.0) {
            return fail("frequency_window_s is outside 0.05..=2");
        }
        if !(self.decay_window_s >= 0.2 && self.decay_window_s <= 30.0) {
            return fail("decay_window_s is outside 0.2..=30");
        }
        if !(self.tuning_search_cents > 0.0 && self.tuning_search_cents <= 100.0) {
            return fail("tuning_search_cents must lie in (0, 100]");
        }
        if !(0.0..=1.0).contains(&self.midi_search_s) {
            return fail("midi_search_s is outside 0..=1");
        }
        if !self.register_edges.windows(2).all(|pair| pair[0] < pair[1]) {
            return fail("register_edges must be strictly increasing");
        }
        Ok(())
    }
}
