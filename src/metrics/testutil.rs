//! Signals with known properties for the tests of the metrics.

use crate::audio::Sound;
use crate::harness::Renderer;
use crate::harness::baseline::{AdditiveConfig, AdditiveRenderer};
use crate::input::Pedal;
use crate::midi::{MidiPerformance, Note, PedalEvent};

/// A small deterministic random number generator.
pub struct Lcg(pub u64);

impl Lcg {
    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Roughly normal with unit variance (sum of twelve uniforms).
    pub fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// White noise of the given RMS level.
pub fn noise(seed: u64, frames: usize, rms: f64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..frames).map(|_| (rms * rng.normal()) as f32).collect()
}

/// A note.
pub fn note(key: u8, velocity: u8, start: f64, end: f64) -> Note {
    Note {
        key,
        velocity,
        start,
        end,
    }
}

/// A performance from notes, sorted by start time, without pedals.
pub fn performance(mut notes: Vec<Note>) -> MidiPerformance {
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.key.cmp(&b.key)));
    MidiPerformance {
        notes,
        pedals: vec![],
    }
}

/// A sustain pedal event.
pub fn sustain(time: f64, value: u8) -> PedalEvent {
    PedalEvent {
        pedal: Pedal::Sustain,
        time,
        value,
    }
}

/// A few seconds of music that exercises every metric: a line of separate
/// notes over four octaves with varied velocities, a pedalled group in
/// which notes overlap (two of them an octave apart), a rest, and a held
/// dissonant dyad that rings to the end.
pub fn short_piece() -> MidiPerformance {
    let line = [45u8, 60, 62, 64, 66, 67, 69, 71, 63, 70, 65, 61, 76, 84];
    let mut rng = Lcg(7);
    let mut notes = Vec::new();
    for (i, &key) in line.iter().enumerate() {
        let start = 0.3 + 0.5 * i as f64;
        let velocity = 40 + (rng.uniform() * 70.0) as u8;
        notes.push(note(key, velocity, start, start + 0.34));
    }
    notes.push(note(48, 80, 7.3, 7.6));
    notes.push(note(66, 70, 7.5, 7.8));
    notes.push(note(72, 90, 7.7, 8.0));
    notes.push(note(50, 85, 9.2, 10.6));
    notes.push(note(61, 75, 9.25, 10.6));
    let mut midi = performance(notes);
    midi.pedals = vec![sustain(7.35, 127), sustain(8.6, 0)];
    midi
}

/// Render with the additive synthesizer.
pub fn additive(config: &AdditiveConfig, midi: &MidiPerformance) -> Sound {
    AdditiveRenderer::new(config.clone()).render(midi).unwrap()
}

/// An additive synthesizer that is closer to a piano than the default
/// baseline: stretched partials, a tuning offset, loud notes brighter.
pub fn piano_like() -> AdditiveConfig {
    AdditiveConfig {
        sample_rate: 44_100,
        partials: 24,
        inharmonicity_scale: 1.0,
        tuning_cents: 3.0,
        rolloff_db_per_octave: 8.0,
        brightness_db_per_octave: 6.0,
        decay_db_per_s: 9.0,
        ..Default::default()
    }
}

/// Add white noise of the given RMS level to every channel.
pub fn with_noise(mut sound: Sound, seed: u64, rms: f64) -> Sound {
    for (index, channel) in sound.channels.iter_mut().enumerate() {
        let added = noise(seed + index as u64, channel.len(), rms);
        for (x, n) in channel.iter_mut().zip(added) {
            *x += n;
        }
    }
    sound
}

/// The first channel in double precision.
pub fn samples_f64(sound: &Sound) -> Vec<f64> {
    sound.channels[0].iter().map(|&v| v as f64).collect()
}
