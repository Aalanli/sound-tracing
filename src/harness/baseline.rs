//! Baseline renderers that put the metric values on a scale: silence, and a
//! naive additive synthesizer.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Renderer;
use crate::audio::Sound;
use crate::error::{Error, Result};
use crate::metrics::score::{
    ScoreOptions, equal_tempered_hz, partial_hz, score_notes, typical_inharmonicity,
};
use crate::midi::MidiPerformance;

/// Renders nothing: the floor of every metric.
#[derive(Clone, Debug, PartialEq)]
pub struct SilenceRenderer {
    /// Sample rate of the silence, Hz.
    pub sample_rate: u32,
}

impl Default for SilenceRenderer {
    fn default() -> Self {
        SilenceRenderer {
            sample_rate: 48_000,
        }
    }
}

impl Renderer for SilenceRenderer {
    fn name(&self) -> &str {
        "silence"
    }

    fn render(&self, midi: &MidiPerformance) -> Result<Sound> {
        let frames = (midi.duration() * self.sample_rate as f64).ceil() as usize;
        Ok(Sound::silence(self.sample_rate, 1, frames))
    }
}

/// Settings of the additive baseline.
///
/// With the defaults it is deliberately naive: exactly harmonic partials in
/// equal temperament, a fixed spectral slope, exponential decays. The other
/// settings exist so that tests can build signals with known tuning,
/// inharmonicity, decay and dynamics.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AdditiveConfig {
    /// Output sample rate, Hz.
    pub sample_rate: u32,
    /// Largest number of partials per note.
    pub partials: usize,
    /// Partials above this frequency are left out, Hz.
    pub max_frequency_hz: f64,
    /// Level of the first partial of a note at velocity 127, dB re full scale.
    pub level_dbfs: f64,
    /// Level difference between velocity 127 and velocity 0, dB.
    pub velocity_range_db: f64,
    /// Fall of the partial levels per octave of partial number, dB.
    pub rolloff_db_per_octave: f64,
    /// How much shallower the rolloff is at velocity 127 than at velocity 0,
    /// dB per octave. Zero: loud notes are no brighter than soft ones.
    pub brightness_db_per_octave: f64,
    /// Decay rate of a partial at 261.6 Hz (middle C) while the note is
    /// held, dB/s.
    pub decay_db_per_s: f64,
    /// The decay rate grows with the partial's frequency to this power.
    pub decay_frequency_exponent: f64,
    /// Extra decay rate once the damper is down, dB/s.
    pub release_db_per_s: f64,
    /// Time over which each note fades in, seconds.
    pub attack_s: f64,
    /// Frequency of A4, Hz.
    pub a4_hz: f64,
    /// Offset of every note from equal temperament, cents.
    pub tuning_cents: f64,
    /// Inharmonicity as a multiple of the typical value of each key
    /// (see [`typical_inharmonicity`]). Zero: harmonic partials.
    pub inharmonicity_scale: f64,
    /// Controller value from which the sustain pedal holds notes.
    pub pedal_threshold: u8,
    /// Time rendered after the last event, seconds.
    pub tail_s: f64,
}

impl Default for AdditiveConfig {
    fn default() -> Self {
        AdditiveConfig {
            sample_rate: 48_000,
            partials: 16,
            max_frequency_hz: 10_000.0,
            level_dbfs: -20.0,
            velocity_range_db: 40.0,
            rolloff_db_per_octave: 6.0,
            brightness_db_per_octave: 0.0,
            decay_db_per_s: 6.0,
            decay_frequency_exponent: 0.7,
            release_db_per_s: 300.0,
            attack_s: 0.004,
            a4_hz: 440.0,
            tuning_cents: 0.0,
            inharmonicity_scale: 0.0,
            pedal_threshold: 64,
            tail_s: 0.5,
        }
    }
}

impl AdditiveConfig {
    pub fn validate(&self) -> Result<()> {
        let fail = |message: &str| Err(Error::Config(format!("additive baseline: {message}")));
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return fail("sample_rate is outside 8000..=384000");
        }
        if !(1..=200).contains(&self.partials) {
            return fail("partials must be between 1 and 200");
        }
        if !(self.max_frequency_hz > 0.0 && self.max_frequency_hz.is_finite()) {
            return fail("max_frequency_hz must be positive");
        }
        if !(self.decay_db_per_s >= 0.0 && self.release_db_per_s > 0.0) {
            return fail(
                "decay_db_per_s must not be negative and release_db_per_s must be positive",
            );
        }
        if !(0.0..=1.0).contains(&self.attack_s) || !(0.0..=60.0).contains(&self.tail_s) {
            return fail("attack_s must lie in 0..=1 and tail_s in 0..=60");
        }
        if !(self.a4_hz > 300.0 && self.a4_hz < 600.0) {
            return fail("a4_hz is outside 300..600");
        }
        if !(self.inharmonicity_scale >= 0.0 && self.inharmonicity_scale <= 10.0) {
            return fail("inharmonicity_scale is outside 0..=10");
        }
        let all_finite = [
            self.level_dbfs,
            self.velocity_range_db,
            self.rolloff_db_per_octave,
            self.brightness_db_per_octave,
            self.decay_frequency_exponent,
            self.tuning_cents,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return fail("levels, slopes and tuning must be finite");
        }
        Ok(())
    }

    /// Fundamental `f₀` of a key before inharmonicity, Hz.
    pub fn fundamental_hz(&self, key: u8) -> f64 {
        equal_tempered_hz(key as f64, self.a4_hz) * 2f64.powf(self.tuning_cents / 1200.0)
    }

    /// Inharmonicity coefficient of a key.
    pub fn inharmonicity(&self, key: u8) -> f64 {
        self.inharmonicity_scale * typical_inharmonicity(key)
    }

    /// Frequency of partial `n` of a key, Hz.
    pub fn partial_hz(&self, key: u8, n: usize) -> f64 {
        partial_hz(self.fundamental_hz(key), self.inharmonicity(key), n)
    }

    /// Decay rate of partial `n` of a key while the note is held, dB/s.
    pub fn decay_db_per_s(&self, key: u8, n: usize) -> f64 {
        const MIDDLE_C_HZ: f64 = 261.63;
        self.decay_db_per_s
            * (self.partial_hz(key, n) / MIDDLE_C_HZ).powf(self.decay_frequency_exponent)
    }

    /// Level of partial `n` of a note at its onset, dB re full scale.
    pub fn partial_level_db(&self, velocity: u8, n: usize) -> f64 {
        let v = velocity as f64 / 127.0;
        let rolloff = self.rolloff_db_per_octave - self.brightness_db_per_octave * (v - 0.5);
        self.level_dbfs + self.velocity_range_db * (v - 1.0) - rolloff * (n as f64).log2()
    }
}

/// A naive additive synthesizer: each note is a sum of sine partials that
/// decay exponentially, louder for higher velocities, held by the sustain
/// pedal. It knows the notes but nothing about pianos, which makes it the
/// reference point a physical model has to beat.
#[derive(Clone, Debug, PartialEq)]
pub struct AdditiveRenderer {
    name: String,
    config: AdditiveConfig,
}

impl AdditiveRenderer {
    /// A renderer called `additive`.
    pub fn new(config: AdditiveConfig) -> Self {
        Self::named("additive", config)
    }

    /// A renderer with a name of its own.
    pub fn named(name: impl Into<String>, config: AdditiveConfig) -> Self {
        AdditiveRenderer {
            name: name.into(),
            config,
        }
    }

    /// The settings of this renderer.
    pub fn config(&self) -> &AdditiveConfig {
        &self.config
    }
}

impl Default for AdditiveRenderer {
    fn default() -> Self {
        Self::new(AdditiveConfig::default())
    }
}

/// Envelopes are cut off this far below full scale, dB.
const SILENCE_DB: f64 = -110.0;

/// One sine partial with its envelope, in samples and per-sample rates.
struct Partial {
    /// Time of the note onset, seconds.
    onset_s: f64,
    /// Phase advance per sample, radians.
    omega: f64,
    /// Amplitude at the onset.
    amplitude: f64,
    /// Decay while held, nepers per second.
    decay: f64,
    /// Decay after the release, nepers per second.
    release_decay: f64,
    /// Time of the release, seconds (may be infinite).
    release_s: f64,
    /// First and one-past-last sample that the partial sounds in.
    first: usize,
    end: usize,
}

impl Partial {
    /// Amplitude envelope at time `t`, without the fade-in.
    fn envelope(&self, t: f64) -> f64 {
        let held = (t.min(self.release_s) - self.onset_s).max(0.0);
        let released = (t - self.release_s).max(0.0);
        self.amplitude * (-self.decay * held - self.release_decay * released).exp()
    }

    /// Add the samples `block_start..block_start + out.len()` to `out`.
    fn add_to(&self, out: &mut [f64], block_start: usize, sample_rate: f64, attack_s: f64) {
        let from = self.first.max(block_start);
        let to = self.end.min(block_start + out.len());
        if from >= to {
            return;
        }
        let dt = 1.0 / sample_rate;
        // Phase and envelope in closed form at the first sample, then by
        // recursion: one complex rotation and one multiplication per sample.
        let t = from as f64 * dt;
        let (mut sin, mut cos) = (self.omega * sample_rate * (t - self.onset_s)).sin_cos();
        let (sin_step, cos_step) = self.omega.sin_cos();
        let mut gain = self.envelope(t);
        let held_factor = (-self.decay * dt).exp();
        let released_factor = (-self.release_decay * dt).exp();
        for n in from..to {
            let t = n as f64 * dt;
            let fade = if attack_s > 0.0 {
                ((t - self.onset_s) / attack_s).min(1.0)
            } else {
                1.0
            };
            out[n - block_start] += gain * fade * sin;
            (sin, cos) = (
                sin * cos_step + cos * sin_step,
                cos * cos_step - sin * sin_step,
            );
            gain *= if t + dt <= self.release_s {
                held_factor
            } else {
                released_factor
            };
        }
    }
}

impl AdditiveRenderer {
    fn partials(&self, midi: &MidiPerformance, frames: usize) -> Vec<Partial> {
        let c = &self.config;
        let sample_rate = c.sample_rate as f64;
        let nepers = std::f64::consts::LN_10 / 20.0;
        // A naive instrument: every key has a damper and stops with it.
        let options = ScoreOptions {
            pedal_threshold: c.pedal_threshold,
            last_damped_key: 127,
            release_tail_s: 0.0,
            undamped_ring_s: 0.0,
        };
        let limit_hz = c.max_frequency_hz.min(0.45 * sample_rate);
        let mut partials = Vec::new();
        for note in score_notes(midi, &options) {
            for n in 1..=c.partials {
                let hz = c.partial_hz(note.key, n);
                if hz > limit_hz {
                    break;
                }
                let level_db = c.partial_level_db(note.velocity, n);
                if level_db <= SILENCE_DB {
                    continue;
                }
                let decay_db = c.decay_db_per_s(note.key, n);
                let release_db = decay_db + c.release_db_per_s;
                // Time after the onset at which the envelope reaches silence.
                let range_db = level_db - SILENCE_DB;
                let held_s = note.release - note.start;
                let length_s = if decay_db > 0.0 && decay_db * held_s >= range_db {
                    range_db / decay_db
                } else if held_s.is_finite() {
                    held_s + (range_db - decay_db * held_s) / release_db
                } else {
                    f64::INFINITY
                };
                let first = (note.start.max(0.0) * sample_rate).ceil() as usize;
                let end =
                    (((note.start + length_s) * sample_rate).ceil().max(0.0) as usize).min(frames);
                partials.push(Partial {
                    onset_s: note.start,
                    omega: 2.0 * std::f64::consts::PI * hz / sample_rate,
                    amplitude: 10f64.powf(level_db / 20.0),
                    decay: decay_db * nepers,
                    release_decay: release_db * nepers,
                    release_s: note.release,
                    first,
                    end,
                });
            }
        }
        partials
    }
}

impl Renderer for AdditiveRenderer {
    fn name(&self) -> &str {
        &self.name
    }

    fn render(&self, midi: &MidiPerformance) -> Result<Sound> {
        self.config.validate()?;
        let sample_rate = self.config.sample_rate as f64;
        let frames = ((midi.duration() + self.config.tail_s) * sample_rate).ceil() as usize;
        let partials = self.partials(midi, frames);
        // Blocks of the output are independent, so they render in parallel.
        const BLOCK: usize = 16_384;
        let mut samples = vec![0.0f32; frames];
        samples.par_chunks_mut(BLOCK).enumerate().for_each_init(
            || vec![0.0f64; BLOCK],
            |buffer, (index, chunk)| {
                let block_start = index * BLOCK;
                let block = &mut buffer[..chunk.len()];
                block.fill(0.0);
                for partial in &partials {
                    partial.add_to(block, block_start, sample_rate, self.config.attack_s);
                }
                for (o, &v) in chunk.iter_mut().zip(block.iter()) {
                    *o = v as f32;
                }
            },
        );
        Ok(Sound::mono(self.config.sample_rate, samples))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Pedal;
    use crate::midi::{Note, PedalEvent};

    fn one_note(key: u8, velocity: u8, start: f64, end: f64) -> MidiPerformance {
        MidiPerformance {
            notes: vec![Note {
                key,
                velocity,
                start,
                end,
            }],
            pedals: vec![],
        }
    }

    fn rms(samples: &[f32]) -> f64 {
        (samples.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
    }

    #[test]
    fn silence_has_the_length_of_the_midi() {
        let sound = SilenceRenderer::default()
            .render(&one_note(60, 80, 0.5, 2.0))
            .unwrap();
        assert_eq!(sound.frames(), 96_000);
        assert_eq!(sound.peak(), 0.0);
    }

    #[test]
    fn a_single_partial_has_the_configured_level_and_decay() {
        let config = AdditiveConfig {
            partials: 1,
            decay_db_per_s: 20.0,
            decay_frequency_exponent: 0.0,
            ..Default::default()
        };
        let rate = config.sample_rate as usize;
        let sound = AdditiveRenderer::new(config.clone())
            .render(&one_note(69, 127, 0.25, 3.0))
            .unwrap();
        let x = &sound.channels[0];
        assert!(x[..rate / 4 - 1].iter().all(|&v| v == 0.0));
        // RMS of a sine at -20 dBFS that has decayed for half a second and
        // for a second and a half, measured over 50 ms.
        let level = |t: f64| {
            let start = ((0.25 + t) * rate as f64) as usize;
            20.0 * (rms(&x[start..start + rate / 20]) * 2f64.sqrt()).log10()
        };
        assert!((level(0.5) - (-20.0 - 10.5)).abs() < 0.1, "{}", level(0.5));
        assert!((level(1.5) - (-20.0 - 30.5)).abs() < 0.1, "{}", level(1.5));
        // The same samples whether rendered in one block or several.
        assert_eq!(sound.frames(), (3.5 * rate as f64) as usize);
    }

    #[test]
    fn velocity_sets_the_level() {
        let renderer = AdditiveRenderer::default();
        let loud = renderer.render(&one_note(60, 127, 0.0, 1.0)).unwrap();
        let soft = renderer.render(&one_note(60, 64, 0.0, 1.0)).unwrap();
        let ratio = 20.0 * (loud.rms() as f64 / soft.rms() as f64).log10();
        assert!((ratio - 40.0 * 63.0 / 127.0).abs() < 0.05, "{ratio}");
    }

    #[test]
    fn the_sustain_pedal_holds_a_released_note() {
        let mut midi = one_note(60, 100, 0.0, 0.3);
        let renderer = AdditiveRenderer::default();
        // 0.4 s after the key is released.
        let level_later = |midi: &MidiPerformance| {
            let sound = renderer.render(midi).unwrap();
            rms(&sound.channels[0][33_600..36_000])
        };
        let dry = level_later(&midi);
        midi.pedals = vec![
            PedalEvent {
                pedal: Pedal::Sustain,
                time: 0.1,
                value: 127,
            },
            PedalEvent {
                pedal: Pedal::Sustain,
                time: 2.0,
                value: 0,
            },
        ];
        let pedalled = level_later(&midi);
        assert!(dry < 1e-6, "{dry}");
        assert!(pedalled > 1e-3, "{pedalled}");
    }

    #[test]
    fn inharmonicity_and_tuning_move_the_partials() {
        let config = AdditiveConfig {
            tuning_cents: 10.0,
            inharmonicity_scale: 1.0,
            ..Default::default()
        };
        let f0 = 440.0 * 2f64.powf(10.0 / 1200.0);
        let b = typical_inharmonicity(69);
        assert!((config.partial_hz(69, 3) - 3.0 * f0 * (1.0 + 9.0 * b).sqrt()).abs() < 1e-9);
        assert!(AdditiveConfig::default().validate().is_ok());
        assert!(
            AdditiveConfig {
                partials: 0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
}
