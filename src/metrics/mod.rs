//! Measures of how close a synthesized sound is to a recording.
//!
//! See DESIGN.md, "Evaluation". [`compare`] takes two sounds that are
//! already aligned in time and level ([`align::align`] does that) and returns
//! a [`MetricsReport`] with one section per group of metrics:
//!
//! | Section | What it shows |
//! |---|---|
//! | `waveform` | Sample differences. Near chance for anything that is not sample-accurate. |
//! | `spectrum` | Overall timbre and its change over time. |
//! | `bands` | Which third-octave bands are too loud, too quiet or evolve wrongly. |
//! | `dynamics` | Whether the level follows the playing. |
//! | `pitch` | That the right notes sound at the right times. |
//! | `notes` | Per register: tuning, inharmonicity, partial levels and decays, attack, brightness and level against velocity. Needs the MIDI. |
//! | `release` | Decay of the sound in the silences of the MIDI: the reverberation. Needs the MIDI. |
//! | `stereo` | Correlation and width of the stereo image. Needs two channels. |
//!
//! Every field of the report documents what it measures, its unit and which
//! direction is better; [`catalog`] carries the same in a form reports can
//! print.

pub mod align;
pub mod bands;
pub mod catalog;
pub mod dynamics;
pub mod notes;
pub mod pitch;
pub mod release;
pub mod score;
pub mod spectral;
pub mod spectrum;
pub mod stats;
pub mod stereo;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod testutil;
pub mod waveform;

use serde::{Deserialize, Serialize};

use crate::audio::Sound;
use crate::error::{Error, Result};
use crate::midi::MidiPerformance;

pub use align::{AlignConfig, Alignment};
pub use bands::{BandMetrics, BandRow, BandsConfig};
pub use dynamics::{DynamicsConfig, DynamicsMetrics};
pub use notes::{NoteMetrics, NotesConfig, RegisterStats};
pub use pitch::{PitchConfig, PitchMetrics};
pub use release::{ReleaseConfig, ReleaseMetrics};
pub use spectrum::{SpectrumConfig, SpectrumMetrics};
pub use stereo::StereoMetrics;
pub use waveform::WaveformMetrics;

/// Settings of the comparison.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct MetricsConfig {
    /// Also compute the signal-level groups for each channel separately.
    /// Only meaningful when candidate and reference have the same channel
    /// layout (the same microphones).
    pub per_channel: bool,
    /// Distances between short-time spectra.
    pub spectrum: SpectrumConfig,
    /// Third-octave band levels and envelopes.
    pub bands: BandsConfig,
    /// Level over time and onsets.
    pub dynamics: DynamicsConfig,
    /// Chroma and semitone-band similarity.
    pub pitch: PitchConfig,
    /// Note-level analysis guided by the MIDI.
    pub notes: NotesConfig,
    /// Decay of the sound in the silences of the MIDI.
    pub release: ReleaseConfig,
}

impl MetricsConfig {
    /// Check every section.
    pub fn validate(&self) -> Result<()> {
        self.spectrum.validate()?;
        self.bands.validate()?;
        self.dynamics.validate()?;
        self.pitch.validate()?;
        self.notes.validate()?;
        self.release.validate()?;
        Ok(())
    }
}

/// The metric groups that only need two signals.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct ChannelMetrics {
    /// Name of the channel, such as `ch1`.
    pub label: String,
    /// Sample-by-sample differences.
    pub waveform: WaveformMetrics,
    /// Distances between short-time spectra.
    pub spectrum: SpectrumMetrics,
    /// Third-octave band comparison.
    pub bands: BandMetrics,
    /// Level over time.
    pub dynamics: DynamicsMetrics,
    /// Pitch content.
    pub pitch: PitchMetrics,
}

/// The result of comparing two sounds.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct MetricsReport {
    /// Sample rate at which the sounds were compared, Hz.
    pub sample_rate: u32,
    /// Length of the comparison, seconds.
    pub duration_s: f64,
    /// Sample-by-sample differences of the mono mixes.
    pub waveform: WaveformMetrics,
    /// Distances between the short-time spectra of the mono mixes.
    pub spectrum: SpectrumMetrics,
    /// Third-octave band comparison of the mono mixes.
    pub bands: BandMetrics,
    /// Level over time of the mono mixes.
    pub dynamics: DynamicsMetrics,
    /// Pitch content of the mono mixes.
    pub pitch: PitchMetrics,
    /// Note-level metrics; present when MIDI was given.
    pub notes: Option<NoteMetrics>,
    /// The sound in the silences of the MIDI; present when MIDI was given.
    pub release: Option<ReleaseMetrics>,
    /// Stereo image; present when either sound has two channels.
    pub stereo: Option<StereoMetrics>,
    /// Signal-level groups per channel; filled when `per_channel` is set and
    /// the channel counts match.
    pub channels: Vec<ChannelMetrics>,
}

fn signal_metrics(
    label: String,
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    config: &MetricsConfig,
) -> ChannelMetrics {
    ChannelMetrics {
        label,
        waveform: waveform::waveform_metrics(reference, candidate),
        spectrum: spectrum::spectrum_metrics(reference, candidate, sample_rate, &config.spectrum),
        bands: bands::band_metrics(reference, candidate, sample_rate, &config.bands),
        dynamics: dynamics::dynamics_metrics(reference, candidate, sample_rate, &config.dynamics),
        pitch: pitch::pitch_metrics(reference, candidate, sample_rate, &config.pitch),
    }
}

/// Compare `candidate` against `reference`. The MIDI the sounds were made
/// from, when given, enables the note-level metrics.
///
/// The reference defines the time axis: the candidate is resampled to the
/// reference's rate if needed and cut or zero-padded to its length. The two
/// should already be aligned in time and, for the metrics that depend on
/// gain, in level; see [`align::align`]. MIDI times are seconds from the
/// first sample. Notes that start before zero are not analysed but count as
/// sounding, so pass them when comparing an excerpt.
///
/// All groups except `stereo` and `channels` work on the mono mix.
pub fn compare(
    reference: &Sound,
    candidate: &Sound,
    midi: Option<&MidiPerformance>,
    config: &MetricsConfig,
) -> Result<MetricsReport> {
    config.validate()?;
    if reference.num_channels() == 0 || reference.frames() == 0 {
        return Err(Error::Audio("the reference is empty".into()));
    }
    let sample_rate = reference.sample_rate as f64;
    let resampled;
    let candidate = if candidate.sample_rate != reference.sample_rate {
        resampled = candidate.resampled(reference.sample_rate);
        &resampled
    } else {
        candidate
    };
    let mut candidate = align::shifted(candidate, 0, reference.frames());
    if candidate.channels.is_empty() {
        candidate = Sound::silence(reference.sample_rate, 1, reference.frames());
    }
    let reference_mono = align::mono(reference);
    let candidate_mono = align::mono(&candidate);
    if reference_mono.iter().all(|&v| v == 0.0) {
        return Err(Error::Audio("the reference is silent".into()));
    }
    if candidate_mono.iter().any(|v| !v.is_finite()) {
        return Err(Error::Audio(
            "the candidate has samples that are not finite".into(),
        ));
    }

    let signal = signal_metrics(
        String::new(),
        &reference_mono,
        &candidate_mono,
        sample_rate,
        config,
    );

    let (mut note_metrics, mut release_metrics) = (None, None);
    if let Some(midi) = midi.filter(|_| config.notes.enabled || config.release.enabled) {
        let options = score::ScoreOptions {
            pedal_threshold: config.notes.pedal_threshold,
            last_damped_key: config.notes.last_damped_key,
            ..Default::default()
        };
        let score = score::score_notes(midi, &options);
        let duration_s = reference_mono.len() as f64 / sample_rate;
        let plan = notes::plan_notes(&score, duration_s, sample_rate, &config.notes);
        // Each signal gets its own offset from the MIDI, so that "shortly
        // after the onset" means the same in both.
        let reference_offset =
            notes::estimate_midi_offset(&reference_mono, sample_rate, &plan, &config.notes);
        let candidate_offset =
            notes::estimate_midi_offset(&candidate_mono, sample_rate, &plan, &config.notes);
        if config.notes.enabled {
            let measure = |x: &[f64], offset: f64| {
                notes::measure_notes(x, sample_rate, &plan, offset, &config.notes)
            };
            note_metrics = Some(notes::compare_notes(
                &plan,
                &measure(&reference_mono, reference_offset),
                &measure(&candidate_mono, candidate_offset),
                reference_offset,
                candidate_offset,
                &config.notes,
            ));
        }
        if config.release.enabled {
            release_metrics = Some(release::release_metrics(
                &reference_mono,
                &candidate_mono,
                sample_rate,
                &score,
                reference_offset,
                candidate_offset,
                &config.release,
            ));
        }
    }

    let mut channels = Vec::new();
    if config.per_channel
        && reference.num_channels() > 1
        && reference.num_channels() == candidate.num_channels()
    {
        let to_f64 = |channel: &[f32]| -> Vec<f64> { channel.iter().map(|&v| v as f64).collect() };
        for (index, (r, c)) in reference
            .channels
            .iter()
            .zip(&candidate.channels)
            .enumerate()
        {
            channels.push(signal_metrics(
                format!("ch{}", index + 1),
                &to_f64(r),
                &to_f64(c),
                sample_rate,
                config,
            ));
        }
    }

    Ok(MetricsReport {
        sample_rate: reference.sample_rate,
        duration_s: reference.duration_s(),
        waveform: signal.waveform,
        spectrum: signal.spectrum,
        bands: signal.bands,
        dynamics: signal.dynamics,
        pitch: signal.pitch,
        notes: note_metrics,
        release: release_metrics,
        stereo: stereo::stereo_metrics(reference, &candidate),
        channels,
    })
}
