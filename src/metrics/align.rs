//! Bringing a candidate onto the time axis and level of the reference.
//!
//! The time offset comes from the cross-correlation of onset-strength
//! envelopes, which works between different instruments where waveform
//! correlation does not. The gain equalizes the RMS levels.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::audio::Sound;
use crate::error::{Error, Result};

use super::dynamics::{OnsetEnvelope, onset_strength};

/// Window of the onset envelope used for alignment, seconds.
const ALIGN_WINDOW_S: f64 = 0.0116;
/// Resolution of the onset envelope used for alignment, seconds.
const ALIGN_HOP_S: f64 = 0.001;
/// Lowest band of the onset envelope used for alignment, Hz. A piano's low
/// partials build up over tens of milliseconds while the upper ones start
/// at once, so the upper bands mark the onsets more sharply. (Measured on
/// MAESTRO recordings against the additive baseline, leaving out the bands
/// below 1 kHz doubled the correlation peak and brought the offsets within
/// a few milliseconds of those found against the MIDI.)
const ALIGN_MIN_HZ: f64 = 1000.0;
/// How much the correlation at the edge of the search window is reduced
/// relative to zero lag. With music in a steady rhythm the correlation has
/// near-equal peaks one beat apart; this picks the nearest.
const LAG_PENALTY: f64 = 0.1;

/// Settings of the alignment.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AlignConfig {
    /// Largest time offset searched in either direction, seconds. Zero
    /// switches the time alignment off.
    pub search_window_s: f64,
    /// Whether the candidate is scaled to the RMS level of the reference.
    pub match_gain: bool,
}

impl Default for AlignConfig {
    fn default() -> Self {
        AlignConfig {
            search_window_s: 0.25,
            match_gain: true,
        }
    }
}

impl AlignConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=10.0).contains(&self.search_window_s) {
            return Err(Error::Config(
                "search_window_s is outside 0..=10 seconds".into(),
            ));
        }
        Ok(())
    }
}

/// What was done to a candidate to align it with the reference.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    /// Time by which the candidate lagged the reference and was advanced, seconds (negative: it was early).
    pub offset_s: f64,
    /// Peak of the normalized cross-correlation of the onset envelopes, 0 to 1; low values mean the offset is not trustworthy.
    pub correlation: f64,
    /// Factor the candidate was multiplied by.
    pub gain: f64,
}

impl Alignment {
    /// The gain in dB.
    pub fn gain_db(&self) -> f64 {
        20.0 * self.gain.max(1e-15).log10()
    }
}

/// Lag of `b` behind `a` that maximizes their normalized cross-correlation,
/// searched over `-max_lag..=max_lag` samples and refined to a fraction of a
/// sample. Returns the lag and the correlation at the peak, or `None` when
/// either input is constant.
pub fn best_lag(a: &[f64], b: &[f64], max_lag: usize) -> Option<(f64, f64)> {
    let centred = |x: &[f64]| -> Vec<f64> {
        let mean = x.iter().sum::<f64>() / x.len().max(1) as f64;
        x.iter().map(|v| v - mean).collect()
    };
    let (a, b) = (centred(a), centred(b));
    let norm = (a.iter().map(|v| v * v).sum::<f64>() * b.iter().map(|v| v * v).sum::<f64>()).sqrt();
    if norm <= 0.0 {
        return None;
    }
    let max_lag = max_lag as isize;
    let correlation: Vec<f64> = (-max_lag..=max_lag)
        .into_par_iter()
        .map(|lag| {
            // sum over t of a[t] · b[t + lag]
            let (a_start, b_start) = if lag >= 0 {
                (0usize, lag as usize)
            } else {
                ((-lag) as usize, 0usize)
            };
            if a_start >= a.len() || b_start >= b.len() {
                return 0.0;
            }
            a[a_start..]
                .iter()
                .zip(&b[b_start..])
                .map(|(x, y)| x * y)
                .sum::<f64>()
                / norm
        })
        .collect();
    let weight = |i: usize| -> f64 {
        if max_lag == 0 {
            return 1.0;
        }
        1.0 - LAG_PENALTY * (i as f64 - max_lag as f64).abs() / max_lag as f64
    };
    let (best, _) = correlation
        .iter()
        .enumerate()
        .map(|(i, &c)| (i, c * weight(i)))
        .max_by(|x, y| x.1.total_cmp(&y.1))?;
    let peak = correlation[best];
    if peak <= 0.0 {
        return None;
    }
    // Parabola through the peak and its neighbours.
    let mut lag = best as f64 - max_lag as f64;
    if best > 0 && best + 1 < correlation.len() {
        let (left, right) = (correlation[best - 1], correlation[best + 1]);
        let curvature = left - 2.0 * peak + right;
        if curvature < 0.0 {
            lag += (0.5 * (left - right) / curvature).clamp(-0.5, 0.5);
        }
    }
    Some((lag, peak.min(1.0)))
}

/// Time by which `candidate` lags `reference`, in seconds, and the
/// correlation of their onset envelopes at that offset. Both signals must
/// have the same sample rate. `(0, 0)` when nothing can be correlated.
pub fn estimate_offset(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    search_window_s: f64,
) -> (f64, f64) {
    if search_window_s <= 0.0 {
        return (0.0, 0.0);
    }
    let a = alignment_envelope(reference, sample_rate);
    let b = alignment_envelope(candidate, sample_rate);
    let max_lag = (search_window_s / a.hop_s).round() as usize;
    match best_lag(&a.values, &b.values, max_lag) {
        Some((lag, correlation)) => (lag * a.hop_s, correlation),
        None => (0.0, 0.0),
    }
}

/// The fine-grained onset envelope used for alignment.
pub fn alignment_envelope(x: &[f64], sample_rate: f64) -> OnsetEnvelope {
    onset_strength(x, sample_rate, ALIGN_WINDOW_S, ALIGN_HOP_S, ALIGN_MIN_HZ)
}

/// Root mean square of a signal.
pub fn rms(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// Average of the channels of a sound, in double precision.
pub fn mono(sound: &Sound) -> Vec<f64> {
    let channels = sound.num_channels();
    let mut out = vec![0.0f64; sound.frames()];
    for channel in &sound.channels {
        for (o, &x) in out.iter_mut().zip(channel) {
            *o += x as f64;
        }
    }
    if channels > 1 {
        let inv = 1.0 / channels as f64;
        out.iter_mut().for_each(|o| *o *= inv);
    }
    out
}

/// Advance `sound` by `shift` samples (delay it when negative) and cut or
/// zero-pad it to `frames` samples.
pub fn shifted(sound: &Sound, shift: isize, frames: usize) -> Sound {
    let channels = sound
        .channels
        .iter()
        .map(|channel| {
            (0..frames as isize)
                .map(|n| {
                    let index = n + shift;
                    if index >= 0 && (index as usize) < channel.len() {
                        channel[index as usize]
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    Sound {
        sample_rate: sound.sample_rate,
        channels,
    }
}

/// Align `candidate` to `reference`: resample it to the reference's rate if
/// needed, remove the time offset, cut or zero-pad it to the reference's
/// length and match the gain. Returns the aligned candidate and what was done.
pub fn align(
    reference: &Sound,
    candidate: &Sound,
    config: &AlignConfig,
) -> Result<(Sound, Alignment)> {
    if reference.num_channels() == 0 || reference.frames() == 0 {
        return Err(Error::Audio("the reference is empty".into()));
    }
    let resampled;
    let candidate = if candidate.sample_rate != reference.sample_rate {
        resampled = candidate.resampled(reference.sample_rate);
        &resampled
    } else {
        candidate
    };
    let sample_rate = reference.sample_rate as f64;
    let reference_mono = mono(reference);
    let (offset_s, correlation) = estimate_offset(
        &reference_mono,
        &mono(candidate),
        sample_rate,
        config.search_window_s,
    );
    let shift = (offset_s * sample_rate).round() as isize;
    let mut aligned = shifted(candidate, shift, reference.frames());
    if aligned.channels.is_empty() {
        aligned = Sound::silence(reference.sample_rate, 1, reference.frames());
    }
    let mut gain = 1.0;
    if config.match_gain {
        let (reference_rms, candidate_rms) = (rms(&reference_mono), rms(&mono(&aligned)));
        if reference_rms > 0.0 && candidate_rms > 1e-12 {
            gain = reference_rms / candidate_rms;
            aligned.scale(gain as f32);
        }
    }
    Ok((
        aligned,
        Alignment {
            // Report the shift that was applied, which is a whole number of samples.
            offset_s: shift as f64 / sample_rate,
            correlation,
            gain,
        },
    ))
}
