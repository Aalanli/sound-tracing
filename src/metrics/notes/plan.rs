//! From the MIDI alone: which partials of which notes can be measured.

use rayon::prelude::*;

use super::NotesConfig;
use crate::metrics::score::{
    ScoreNote, equal_tempered_hz, nearest_partial, partial_hz, typical_inharmonicity,
};

/// Stretch of partial `n` above `n·f₀` in cents is about this times `B·n²`
/// (`1200 / (2 ln 2)`).
pub(super) const STRETCH_CENTS: f64 = 865.6;
/// Level frames are this many periods of the fundamental long, so that
/// neighbouring partials of the note itself are well separated.
const FRAME_PERIODS: f64 = 7.0;
/// Shortest level frame, seconds. Longer frames resolve partials of other
/// notes better; decay rates do not suffer because a windowed measurement of
/// an exponential decay keeps its slope.
const MIN_FRAME_S: f64 = 0.09;
/// Longest level frame, seconds.
const MAX_FRAME_S: f64 = 0.25;
/// Shortest window from which partial frequencies are measured, seconds.
const MIN_FREQUENCY_WINDOW_S: f64 = 0.05;
/// ... and in periods of the fundamental.
const MIN_FREQUENCY_PERIODS: f64 = 6.0;
/// Partials of other notes considered as possible interference.
const INTERFERER_PARTIALS: usize = 60;
/// Partials closer than this many inverse window lengths cannot be told
/// apart (half the main lobe of the Hann window).
const GUARD_RESOLUTION: f64 = 2.0;
/// A note's attack is only measured when no other note starts within this
/// time before it ...
const ATTACK_CLEAR_BEFORE_S: f64 = 0.08;
/// ... or after it, seconds.
const ATTACK_CLEAR_AFTER_S: f64 = 0.16;
/// Time kept free at both ends of the excerpt, on top of the MIDI offset
/// search range, seconds.
const EDGE_MARGIN_S: f64 = 0.02;
/// Strings without dampers are followed this long after the strike, seconds.
const UNDAMPED_HOLD_S: f64 = 2.0;

/// One partial of a planned note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedPartial {
    /// Partial number, from 1.
    pub n: usize,
    /// Frequency expected from equal temperament and typical inharmonicity, Hz.
    pub expected_hz: f64,
    /// No other note interferes while the partial's frequency is measured.
    pub frequency_clean: bool,
    /// No other note interferes while the partial's first level is measured.
    pub level_clean: bool,
    /// Time at which a later note starts to interfere, seconds (infinite if
    /// none does). Decay fits stop here.
    pub clean_until_s: f64,
}

/// A note of the excerpt with everything the measurement needs to know.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedNote {
    /// MIDI key number.
    pub key: u8,
    /// MIDI velocity.
    pub velocity: u8,
    /// Onset time, seconds from the start of the excerpt.
    pub start_s: f64,
    /// Equal-tempered frequency of the key, Hz.
    pub nominal_hz: f64,
    /// Typical inharmonicity of the key, the starting point of the fit.
    pub prior_b: f64,
    /// Whether the note lies far enough inside the excerpt to be measured.
    pub analysable: bool,
    /// Length of the window for frequency measurement, seconds; zero when
    /// the note is too short for one.
    pub frequency_window_s: f64,
    /// Length of the frames in which partial levels are followed, seconds.
    pub frame_s: f64,
    /// Time until which the string is held (by key or pedal), seconds.
    pub hold_end_s: f64,
    /// No other note starts close enough to disturb the attack measurement.
    pub isolated_onset: bool,
    /// The partials to look for, lowest first.
    pub partials: Vec<PlannedPartial>,
}

/// The analysis plan for an excerpt.
#[derive(Clone, Debug, PartialEq)]
pub struct NotePlan {
    /// Every note that starts inside the excerpt, in MIDI order.
    pub notes: Vec<PlannedNote>,
    /// Length of the excerpt, seconds.
    pub duration_s: f64,
}

struct Interferer {
    f0: f64,
    b: f64,
    start: f64,
}

/// Plan the analysis of the notes that start within `0..duration_s`.
///
/// `score` may (and should) contain earlier notes: those still sounding
/// count as interference. `sample_rate` limits the partials to below the
/// Nyquist frequency.
pub fn plan_notes(
    score: &[ScoreNote],
    duration_s: f64,
    sample_rate: f64,
    config: &NotesConfig,
) -> NotePlan {
    let limit_hz = config.max_frequency_hz.min(0.45 * sample_rate);
    let margin = config.midi_search_s + EDGE_MARGIN_S;
    let notes = score
        .par_iter()
        .enumerate()
        .filter(|(_, note)| {
            note.start >= 0.0 && note.start < duration_s && (21..=108).contains(&note.key)
        })
        .map(|(index, note)| plan_note(score, index, note, duration_s, limit_hz, margin, config))
        .collect();
    NotePlan { notes, duration_s }
}

fn plan_note(
    score: &[ScoreNote],
    index: usize,
    note: &ScoreNote,
    duration_s: f64,
    limit_hz: f64,
    margin: f64,
    config: &NotesConfig,
) -> PlannedNote {
    let nominal_hz = equal_tempered_hz(note.key as f64, config.a4_hz);
    let prior_b = typical_inharmonicity(note.key);
    let frame_s = (FRAME_PERIODS / nominal_hz).clamp(MIN_FRAME_S, MAX_FRAME_S);
    let held_until = if note.key > config.last_damped_key {
        note.release
            .max(note.start + UNDAMPED_HOLD_S)
            .min(note.next_strike)
    } else {
        note.release
    };
    let hold_end_s = held_until.min(duration_s - margin);
    let analysis_start = note.start + config.onset_skip_s;
    let mut planned = PlannedNote {
        key: note.key,
        velocity: note.velocity,
        start_s: note.start,
        nominal_hz,
        prior_b,
        analysable: false,
        frequency_window_s: 0.0,
        frame_s,
        hold_end_s,
        isolated_onset: false,
        partials: Vec::new(),
    };
    if note.start < margin
        || nominal_hz >= limit_hz
        || analysis_start + frame_s > duration_s - margin
    {
        return planned;
    }
    planned.analysable = true;
    let available = hold_end_s - analysis_start;
    let shortest = MIN_FREQUENCY_WINDOW_S.max(MIN_FREQUENCY_PERIODS / nominal_hz);
    if available >= shortest {
        planned.frequency_window_s = available.min(config.frequency_window_s);
    }
    let frequency_end = analysis_start + planned.frequency_window_s;
    let level_end = analysis_start + frame_s;
    let decay_end = hold_end_s.min(analysis_start + config.decay_window_s);
    let horizon = decay_end.max(frequency_end).max(level_end);

    planned.isolated_onset = score.iter().enumerate().all(|(j, other)| {
        j == index
            || other.start < note.start - ATTACK_CLEAR_BEFORE_S
            || other.start > note.start + ATTACK_CLEAR_AFTER_S
    });

    // Other strings that sound at some point of the analysis. An earlier
    // strike of the same key is the same string and not interference.
    let interferers: Vec<Interferer> = score
        .iter()
        .enumerate()
        .filter(|&(j, other)| {
            j != index
                && other.key != note.key
                && other.ring_end > note.start
                && other.start < horizon
        })
        .map(|(_, other)| Interferer {
            f0: equal_tempered_hz(other.key as f64, config.a4_hz),
            b: typical_inharmonicity(other.key),
            start: other.start,
        })
        .collect();

    for n in 1..=config.max_partials {
        let expected_hz = partial_hz(nominal_hz, prior_b, n);
        if expected_hz > limit_hz {
            break;
        }
        let mut partial = PlannedPartial {
            n,
            expected_hz,
            frequency_clean: planned.frequency_window_s > 0.0,
            level_clean: true,
            clean_until_s: f64::INFINITY,
        };
        for other in &interferers {
            let (distance, m) =
                nearest_partial(expected_hz, other.f0, other.b, INTERFERER_PARTIALS);
            // The expected positions are uncertain by the tuning and by the
            // inharmonicity of both strings, which matters more the higher
            // the partial.
            let uncertain =
                0.5 * STRETCH_CENTS * (prior_b * (n * n) as f64 + other.b * (m * m) as f64);
            let cents = (config.guard_cents + uncertain).min(100.0);
            let relative = expected_hz * (2f64.powf(cents / 1200.0) - 1.0);
            if partial.frequency_clean
                && other.start < frequency_end
                && distance < relative.max(GUARD_RESOLUTION / planned.frequency_window_s)
            {
                partial.frequency_clean = false;
            }
            if distance < relative.max(GUARD_RESOLUTION / frame_s) {
                if other.start < level_end {
                    partial.level_clean = false;
                } else {
                    partial.clean_until_s = partial.clean_until_s.min(other.start);
                }
            }
        }
        planned.partials.push(partial);
    }
    planned
}
