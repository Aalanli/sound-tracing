//! What is left after the music stops: the sound in the gaps where the MIDI
//! has every damper down.
//!
//! Once all strings are damped, what remains is the ring-out of the dampers,
//! the soundboard and, above all, the reverberation of the room. Its decay
//! rate and how far the level drops in the first moments are therefore a
//! view of the room model (and of damper efficiency) that the sustained
//! parts of the music do not give.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::dynamics::mean_square_envelope;
use super::score::ScoreNote;
use super::spectral::samples;
use super::stats::{fit_line_unweighted, median, power_db};

/// Window of the level envelope in which the decay is followed, seconds.
const ENVELOPE_WINDOW_S: f64 = 0.02;
/// Time between envelope values, seconds.
const ENVELOPE_HOP_S: f64 = 0.005;
/// The level before the release is averaged over this long, seconds.
const BEFORE_S: f64 = 0.05;
/// The decay fit starts this long after the release, once the dampers have
/// settled, seconds.
const SETTLE_S: f64 = 0.04;
/// The drop is read this long after the release, seconds.
const DROP_AT_S: f64 = 0.2;
/// A decay fit needs at least this much time, seconds.
const MIN_FIT_S: f64 = 0.06;
/// The decay is followed at most this far down, dB.
const FIT_RANGE_DB: f64 = 50.0;

/// Settings of the release analysis.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ReleaseConfig {
    /// Whether the release metrics are computed when MIDI is available.
    pub enabled: bool,
    /// Shortest silence in the MIDI that is analysed, seconds.
    pub min_gap_s: f64,
    /// Longest stretch of a silence over which the decay is fitted, seconds.
    pub max_fit_s: f64,
}

impl Default for ReleaseConfig {
    fn default() -> Self {
        ReleaseConfig {
            enabled: true,
            min_gap_s: 0.25,
            max_fit_s: 1.5,
        }
    }
}

impl ReleaseConfig {
    pub fn validate(&self) -> Result<()> {
        if !(self.min_gap_s >= 0.1 && self.max_fit_s >= self.min_gap_s) {
            return Err(Error::Config(
                "metrics.release: need 0.1 <= min_gap_s <= max_fit_s".into(),
            ));
        }
        Ok(())
    }
}

/// The sound after all notes are released, in candidate and reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct ReleaseMetrics {
    /// Number of silences in the MIDI (all dampers down) that were long enough to analyse (count).
    pub gaps: usize,
    /// Median decay rate of the reference's level during the silences, dB/s (information; 60 divided by it is the reverberation time).
    pub reference_decay_db_per_s: Option<f64>,
    /// Median decay rate of the candidate's level during the silences, dB/s (compare with the reference).
    pub candidate_decay_db_per_s: Option<f64>,
    /// Median over silences of the candidate's decay rate over the reference's; 1 is best, above 1 means the candidate's room is too dry.
    pub decay_ratio: Option<f64>,
    /// Median fall of the reference's level in the first 200 ms after the release, dB (information).
    pub reference_drop_db: Option<f64>,
    /// Median fall of the candidate's level in the first 200 ms after the release, dB (compare with the reference).
    pub candidate_drop_db: Option<f64>,
    /// Median over silences of the candidate's drop minus the reference's, dB; 0 is best, positive means the candidate goes quiet too abruptly.
    pub drop_error_db: Option<f64>,
}

/// Intervals within `0..duration_s` during which no damped string is held,
/// each at least `min_gap_s` long and following some note.
pub fn silent_gaps(score: &[ScoreNote], duration_s: f64, min_gap_s: f64) -> Vec<(f64, f64)> {
    let mut held: Vec<(f64, f64)> = score
        .iter()
        .filter(|n| n.start < duration_s && n.release > n.start)
        .map(|n| (n.start, n.release))
        .collect();
    held.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut gaps = Vec::new();
    let mut covered_until = f64::NEG_INFINITY;
    for (start, release) in held {
        if covered_until.is_finite() && covered_until >= 0.0 && start - covered_until >= min_gap_s {
            gaps.push((covered_until, start));
        }
        covered_until = covered_until.max(release);
    }
    if covered_until.is_finite() && covered_until >= 0.0 && duration_s - covered_until >= min_gap_s
    {
        gaps.push((covered_until, duration_s));
    }
    gaps
}

/// `(decay rate in dB/s, drop in dB)` of one signal in one gap.
fn measure_gap(
    envelope: &[f64],
    hop_s: f64,
    gap: (f64, f64),
    offset_s: f64,
    quietest_db: f64,
    config: &ReleaseConfig,
) -> (Option<f64>, Option<f64>) {
    let (start, end) = (gap.0 + offset_s, gap.1 + offset_s);
    let level = |from: f64, to: f64| -> Option<f64> {
        let first = (from / hop_s).ceil().max(0.0) as usize;
        let last = ((to / hop_s).floor() as usize).min(envelope.len().checked_sub(1)?);
        if first > last {
            return None;
        }
        let sum: f64 = envelope[first..=last].iter().sum();
        Some(power_db(sum / (last - first + 1) as f64))
    };
    let Some(before) = level(start - BEFORE_S, start) else {
        return (None, None);
    };
    // Nothing to follow if the music was already inaudible.
    if before < quietest_db + 20.0 {
        return (None, None);
    }
    let half_window = 0.5 * ENVELOPE_WINDOW_S;
    let drop = (end - start >= DROP_AT_S + 0.03)
        .then(|| level(start + DROP_AT_S - 0.02, start + DROP_AT_S + 0.02))
        .flatten()
        .map(|after| before - after);

    // Follow the level down until it nears the quietest moment of the
    // excerpt (the noise floor) or has fallen far enough.
    let fit_start = start + SETTLE_S;
    let fit_end = (end - half_window).min(start + config.max_fit_s);
    let limit = (quietest_db + 6.0).max(before - FIT_RANGE_DB);
    let first = (fit_start / hop_s).ceil().max(0.0) as usize;
    let mut points = Vec::new();
    for (i, &power) in envelope.iter().enumerate().skip(first) {
        let t = i as f64 * hop_s;
        let db = power_db(power);
        if t > fit_end || db <= limit {
            break;
        }
        points.push((t, db));
    }
    let decay = match (points.first(), points.last()) {
        (Some(first), Some(last)) if last.0 - first.0 >= MIN_FIT_S => {
            fit_line_unweighted(points.iter().copied()).map(|line| -line.slope)
        }
        _ => None,
    };
    (decay, drop)
}

/// Compare the sound in the silences of the MIDI.
///
/// The offsets are the lags of each signal behind the MIDI.
pub fn release_metrics(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    score: &[ScoreNote],
    reference_offset_s: f64,
    candidate_offset_s: f64,
    config: &ReleaseConfig,
) -> ReleaseMetrics {
    let duration_s = reference.len() as f64 / sample_rate;
    let gaps = silent_gaps(score, duration_s, config.min_gap_s);
    let mut metrics = ReleaseMetrics {
        gaps: gaps.len(),
        ..Default::default()
    };
    if gaps.is_empty() {
        return metrics;
    }
    let window = samples(ENVELOPE_WINDOW_S, sample_rate);
    let hop = samples(ENVELOPE_HOP_S, sample_rate);
    let hop_s = hop as f64 / sample_rate;
    let analyse = |x: &[f64], offset_s: f64| -> Vec<(Option<f64>, Option<f64>)> {
        let envelope = mean_square_envelope(x, window, hop);
        let quietest_db = power_db(envelope.iter().copied().fold(f64::INFINITY, f64::min));
        gaps.iter()
            .map(|&gap| measure_gap(&envelope, hop_s, gap, offset_s, quietest_db, config))
            .collect()
    };
    let reference = analyse(reference, reference_offset_s);
    let candidate = analyse(candidate, candidate_offset_s);

    let present = |values: &[(Option<f64>, Option<f64>)], decay: bool| -> Vec<f64> {
        values
            .iter()
            .filter_map(|&(d, drop)| if decay { d } else { drop })
            .collect()
    };
    metrics.reference_decay_db_per_s = median(&present(&reference, true));
    metrics.candidate_decay_db_per_s = median(&present(&candidate, true));
    metrics.reference_drop_db = median(&present(&reference, false));
    metrics.candidate_drop_db = median(&present(&candidate, false));
    let (mut ratios, mut drops) = (Vec::new(), Vec::new());
    for (r, c) in reference.iter().zip(&candidate) {
        if let (Some(rd), Some(cd)) = (r.0, c.0)
            && rd > 1.0
            && cd > 1.0
        {
            ratios.push(cd / rd);
        }
        if let (Some(rd), Some(cd)) = (r.1, c.1) {
            drops.push(cd - rd);
        }
    }
    metrics.decay_ratio = median(&ratios);
    metrics.drop_error_db = median(&drops);
    metrics
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(start: f64, release: f64) -> ScoreNote {
        ScoreNote {
            key: 60,
            velocity: 80,
            start,
            key_up: release,
            release,
            next_strike: f64::INFINITY,
            ring_end: release + 0.15,
        }
    }

    #[test]
    fn gaps_are_where_nothing_is_held() {
        let score = [
            note(0.5, 1.0),
            note(0.8, 1.5),
            note(2.5, 3.0),
            note(3.1, 3.4),
        ];
        let gaps = silent_gaps(&score, 5.0, 0.25);
        assert_eq!(gaps, vec![(1.5, 2.5), (3.4, 5.0)]);
        // A note still held from before the excerpt leaves no gap at its start.
        assert!(silent_gaps(&[note(-2.0, 7.0)], 5.0, 0.25).is_empty());
    }

    #[test]
    fn decay_rate_of_an_exponential_tail_is_recovered() {
        let rate = 48_000.0;
        // A tone that is steady for one second and then decays at 40 dB/s,
        // against one that decays at 80 dB/s.
        let tone = |decay_db_per_s: f64| -> Vec<f64> {
            (0..(3.0 * rate) as usize)
                .map(|i| {
                    let t = i as f64 / rate;
                    let gain = 10f64.powf(-decay_db_per_s * (t - 1.0).max(0.0) / 20.0);
                    0.5 * gain * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                })
                .collect()
        };
        let score = [note(0.1, 1.0)];
        let metrics = release_metrics(
            &tone(40.0),
            &tone(80.0),
            rate,
            &score,
            0.0,
            0.0,
            &ReleaseConfig::default(),
        );
        assert_eq!(metrics.gaps, 1);
        assert!((metrics.reference_decay_db_per_s.unwrap() - 40.0).abs() < 1.0);
        assert!((metrics.candidate_decay_db_per_s.unwrap() - 80.0).abs() < 2.0);
        assert!((metrics.decay_ratio.unwrap() - 2.0).abs() < 0.1);
        assert!((metrics.reference_drop_db.unwrap() - 8.0).abs() < 1.0);
        assert!((metrics.drop_error_db.unwrap() - 8.0).abs() < 1.0);
    }
}
