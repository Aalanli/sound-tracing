//! What the MIDI says should be sounding: when each string is struck, how
//! long it rings, and where its partials are expected.

use crate::input::Pedal;
use crate::midi::MidiPerformance;

/// How note and pedal events are read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreOptions {
    /// Controller value from which a pedal counts as down.
    pub pedal_threshold: u8,
    /// Highest key that has a damper. Strings above it ring on after the key
    /// is released.
    pub last_damped_key: u8,
    /// Time a damped string is still assumed to sound after its damper
    /// falls, seconds.
    pub release_tail_s: f64,
    /// Time a string without a damper is assumed to sound after it is
    /// struck, seconds.
    pub undamped_ring_s: f64,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        ScoreOptions {
            pedal_threshold: 64,
            last_damped_key: 90,
            release_tail_s: 0.15,
            undamped_ring_s: 2.0,
        }
    }
}

/// One struck note with the times that matter acoustically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreNote {
    /// MIDI key number.
    pub key: u8,
    /// MIDI velocity.
    pub velocity: u8,
    /// Time of the hammer strike, seconds.
    pub start: f64,
    /// Time the key is released, seconds.
    pub key_up: f64,
    /// Time the damper falls back on the string: the key release, postponed
    /// while the sustain pedal (or a sostenuto latch) holds the damper up,
    /// and no later than the next strike of the same key. Infinite when a
    /// pedal is never released.
    pub release: f64,
    /// Time of the next strike of the same key, infinite if there is none.
    pub next_strike: f64,
    /// Time until which the string has to be assumed audible.
    pub ring_end: f64,
}

/// Intervals `(down, up)` during which a pedal is held at or beyond
/// `threshold`. The last interval ends at infinity if the pedal stays down.
pub fn pedal_intervals(midi: &MidiPerformance, pedal: Pedal, threshold: u8) -> Vec<(f64, f64)> {
    let mut intervals = Vec::new();
    let mut down_since: Option<f64> = None;
    for event in midi.pedals.iter().filter(|e| e.pedal == pedal) {
        let down = event.value >= threshold;
        match (down, down_since) {
            (true, None) => down_since = Some(event.time),
            (false, Some(since)) => {
                intervals.push((since, event.time));
                down_since = None;
            }
            _ => {}
        }
    }
    if let Some(since) = down_since {
        intervals.push((since, f64::INFINITY));
    }
    intervals
}

/// Work out, for every note of the performance, when its damper falls and
/// how long the string rings. The result is in the order of `midi.notes`.
pub fn score_notes(midi: &MidiPerformance, options: &ScoreOptions) -> Vec<ScoreNote> {
    let sustain = pedal_intervals(midi, Pedal::Sustain, options.pedal_threshold);
    let sostenuto = pedal_intervals(midi, Pedal::Sostenuto, options.pedal_threshold);

    // Next strike of the same key, found by walking backwards in time.
    let mut order: Vec<usize> = (0..midi.notes.len()).collect();
    order.sort_by(|&a, &b| midi.notes[a].start.total_cmp(&midi.notes[b].start));
    let mut next_strike = vec![f64::INFINITY; midi.notes.len()];
    let mut upcoming = [f64::INFINITY; 128];
    for &index in order.iter().rev() {
        let note = &midi.notes[index];
        let key = (note.key as usize).min(127);
        next_strike[index] = upcoming[key];
        upcoming[key] = note.start;
    }

    midi.notes
        .iter()
        .zip(next_strike)
        .map(|(note, next_strike)| {
            let mut release = note.end;
            // A sostenuto pedal pressed while the key is down latches the damper.
            let latch_end = sostenuto
                .iter()
                .filter(|&&(down, up)| down >= note.start && down <= note.end && up > note.end)
                .map(|&(_, up)| up)
                .fold(f64::NEG_INFINITY, f64::max);
            // Either pedal can take over from the other, so iterate until
            // neither holds the damper at the release time.
            loop {
                let before = release;
                if latch_end > release {
                    release = latch_end;
                }
                if let Some(&(_, up)) = sustain
                    .iter()
                    .find(|&&(down, up)| down <= release && release < up)
                {
                    release = up;
                }
                if release == before {
                    break;
                }
            }
            let release = release.min(next_strike.max(note.start));
            let ring_end = if note.key > options.last_damped_key {
                release.max(note.start + options.undamped_ring_s) + options.release_tail_s
            } else {
                release + options.release_tail_s
            };
            ScoreNote {
                key: note.key,
                velocity: note.velocity,
                start: note.start,
                key_up: note.end,
                release,
                next_strike,
                ring_end,
            }
        })
        .collect()
}

/// Frequency of a key in equal temperament, Hz.
pub fn equal_tempered_hz(key: f64, a4_hz: f64) -> f64 {
    a4_hz * 2f64.powf((key - 69.0) / 12.0)
}

/// Inharmonicity coefficient `B` typical of a grand piano for the given key.
///
/// The logarithm of `B` falls along the bass bridge and rises along the
/// treble bridge; this is the two-line model of Rigaud, David and Daudet,
/// "A parametric model and estimation techniques for the inharmonicity and
/// tuning of the piano" (JASA 2013). It serves as a starting point for the
/// partial search and to place the partials of interfering notes; fitted
/// values replace it wherever enough partials are measured.
pub fn typical_inharmonicity(key: u8) -> f64 {
    let m = key as f64;
    (0.0926 * m - 13.64).exp() + (-0.0847 * m - 6.87).exp()
}

/// Frequency of partial `n` of a stiff string: `n · f0 · sqrt(1 + B n²)`.
pub fn partial_hz(f0: f64, b: f64, n: usize) -> f64 {
    let n = n as f64;
    n * f0 * (1.0 + b * n * n).sqrt()
}

/// Distance in Hz from `f` to the nearest of the first `max_n` partials of a
/// string, and the number of that partial.
pub fn nearest_partial(f: f64, f0: f64, b: f64, max_n: usize) -> (f64, usize) {
    let r = f / f0;
    // Solve n · sqrt(1 + B n²) = r for real n.
    let n_real = if b > 0.0 {
        ((((1.0 + 4.0 * b * r * r).sqrt() - 1.0) / (2.0 * b)).max(0.0)).sqrt()
    } else {
        r
    };
    let max_n = max_n.max(1);
    let low = (n_real.floor() as usize).clamp(1, max_n);
    let high = (n_real.ceil() as usize).clamp(1, max_n);
    let d_low = (partial_hz(f0, b, low) - f).abs();
    let d_high = (partial_hz(f0, b, high) - f).abs();
    if d_low <= d_high {
        (d_low, low)
    } else {
        (d_high, high)
    }
}

/// Name of a MIDI key, such as `A0` or `C#4`.
pub fn key_name(key: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    format!("{}{}", NAMES[key as usize % 12], key as i32 / 12 - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::{Note, PedalEvent};

    fn note(key: u8, start: f64, end: f64) -> Note {
        Note {
            key,
            velocity: 64,
            start,
            end,
        }
    }

    fn pedal(pedal: Pedal, time: f64, value: u8) -> PedalEvent {
        PedalEvent { pedal, time, value }
    }

    #[test]
    fn sustain_pedal_postpones_the_release() {
        let midi = MidiPerformance {
            notes: vec![note(60, 0.0, 1.0), note(64, 0.5, 3.0), note(67, 6.0, 7.0)],
            pedals: vec![
                pedal(Pedal::Sustain, 0.8, 127),
                pedal(Pedal::Sustain, 2.0, 0),
                pedal(Pedal::Sustain, 6.5, 100),
            ],
        };
        let score = score_notes(&midi, &ScoreOptions::default());
        assert_eq!(score[0].release, 2.0); // held by the pedal
        assert_eq!(score[1].release, 3.0); // pedal already up at the key release
        assert_eq!(score[2].release, f64::INFINITY); // pedal never released
        assert!((score[0].ring_end - 2.15).abs() < 1e-12);
    }

    #[test]
    fn a_new_strike_ends_the_previous_note_of_the_key() {
        let midi = MidiPerformance {
            notes: vec![note(60, 0.0, 1.0), note(60, 1.5, 2.0)],
            pedals: vec![pedal(Pedal::Sustain, 0.5, 127)],
        };
        let score = score_notes(&midi, &ScoreOptions::default());
        assert_eq!(score[0].release, 1.5);
        assert_eq!(score[0].next_strike, 1.5);
        assert_eq!(score[1].next_strike, f64::INFINITY);
    }

    #[test]
    fn sostenuto_latches_only_keys_that_are_down() {
        let midi = MidiPerformance {
            notes: vec![note(48, 0.0, 1.0), note(72, 0.6, 1.2)],
            pedals: vec![
                pedal(Pedal::Sostenuto, 0.5, 127),
                pedal(Pedal::Sostenuto, 4.0, 0),
            ],
        };
        let score = score_notes(&midi, &ScoreOptions::default());
        assert_eq!(score[0].release, 4.0);
        assert_eq!(score[1].release, 1.2);
    }

    #[test]
    fn strings_without_dampers_ring_on() {
        let midi = MidiPerformance {
            notes: vec![note(100, 1.0, 1.1)],
            pedals: vec![],
        };
        let score = score_notes(&midi, &ScoreOptions::default());
        assert!((score[0].ring_end - 3.15).abs() < 1e-12);
    }

    #[test]
    fn partial_positions() {
        assert!((equal_tempered_hz(69.0, 440.0) - 440.0).abs() < 1e-12);
        assert!((equal_tempered_hz(57.0, 440.0) - 220.0).abs() < 1e-9);
        // Typical values: a few 1e-4 in the bass and the middle, about 1e-2 at the top.
        assert!((1e-4..5e-4).contains(&typical_inharmonicity(21)));
        assert!((1e-4..1e-3).contains(&typical_inharmonicity(60)));
        assert!((5e-3..5e-2).contains(&typical_inharmonicity(108)));
        let (f0, b) = (100.0, 1e-3);
        for n in [1, 7, 30] {
            let (distance, index) = nearest_partial(partial_hz(f0, b, n) + 0.3, f0, b, 60);
            assert_eq!(index, n);
            assert!((distance - 0.3).abs() < 1e-9);
        }
        // Beyond the last partial considered, the distance grows.
        assert!(nearest_partial(partial_hz(f0, b, 40), f0, b, 20).0 > 1000.0);
        assert_eq!(key_name(21), "A0");
        assert_eq!(key_name(60), "C4");
        assert_eq!(key_name(108), "C8");
    }
}
