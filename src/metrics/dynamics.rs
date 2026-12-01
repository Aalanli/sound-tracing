//! Loudness over time: whether the level follows the playing.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::spectral::{FilterBank, Spectrogram, samples, third_octave_bands};
use super::stats::{pearson, power_db};

/// Lowest band of the onset-strength envelope of the dynamics group, Hz.
const ONSET_MIN_HZ: f64 = 100.0;

/// Settings of the dynamics comparison.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DynamicsConfig {
    /// Window of the RMS envelope, seconds.
    pub window_s: f64,
    /// Time between envelope values, seconds.
    pub hop_s: f64,
    /// Range below the loudest frame over which envelopes are compared, dB.
    pub range_db: f64,
    /// Window of the onset-strength envelope, seconds.
    pub onset_window_s: f64,
    /// Time between onset-strength values, seconds.
    pub onset_hop_s: f64,
}

impl Default for DynamicsConfig {
    fn default() -> Self {
        DynamicsConfig {
            window_s: 0.05,
            hop_s: 0.01,
            range_db: 60.0,
            onset_window_s: 0.023,
            onset_hop_s: 0.01,
        }
    }
}

impl DynamicsConfig {
    pub fn validate(&self) -> Result<()> {
        let ok = |window: f64, hop: f64| window > 0.0 && window <= 2.0 && hop > 0.0 && hop <= 1.0;
        if !ok(self.window_s, self.hop_s) || !ok(self.onset_window_s, self.onset_hop_s) {
            return Err(Error::Config(
                "metrics.dynamics: windows must lie in (0, 2] and hops in (0, 1] seconds".into(),
            ));
        }
        if !(self.range_db > 0.0 && self.range_db.is_finite()) {
            return Err(Error::Config(
                "metrics.dynamics.range_db must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// How well the level over time of the candidate follows the reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct DynamicsMetrics {
    /// Correlation between the RMS envelopes in dB; higher is better, 1 is perfect. Independent of gain.
    pub rms_envelope_correlation: f64,
    /// RMS difference between the RMS envelopes over the frames in which the reference is active, dB; lower is better. Depends on gain.
    pub rms_envelope_error_db: f64,
    /// Correlation between the onset-strength envelopes (spectral flux); higher is better, 1 is perfect. Independent of gain.
    pub onset_strength_correlation: f64,
}

/// Mean square of `x` in windows of `window` samples centred every `hop`
/// samples.
pub fn mean_square_envelope(x: &[f64], window: usize, hop: usize) -> Vec<f64> {
    let window = window.max(1);
    let hop = hop.max(1);
    let mut prefix = Vec::with_capacity(x.len() + 1);
    let mut sum = 0.0;
    prefix.push(0.0);
    for &v in x {
        sum += v * v;
        prefix.push(sum);
    }
    let half = window / 2;
    (0..x.len() / hop + 1)
        .map(|i| {
            let centre = i * hop;
            let start = centre.saturating_sub(half);
            let end = (centre + window - half).min(x.len());
            if end > start {
                (prefix[end] - prefix[start]) / window as f64
            } else {
                0.0
            }
        })
        .collect()
}

/// An onset-strength envelope: how much the spectrum grows from frame to frame.
#[derive(Clone, Debug)]
pub struct OnsetEnvelope {
    /// One value per frame; frame `i` is centred on time `i · hop_s`.
    pub values: Vec<f64>,
    /// Seconds between values.
    pub hop_s: f64,
    /// Length of the analysis window, seconds.
    pub window_s: f64,
}

/// Onset strength of `x`: the rise in level from one frame to the next,
/// in dB, averaged over the third-octave bands from `min_hz` to 12.5 kHz.
///
/// Levels are floored 60 dB below the loudest band value of the signal
/// itself, so the envelope does not depend on gain and is not driven by the
/// noise floor.
pub fn onset_strength(
    x: &[f64],
    sample_rate: f64,
    window_s: f64,
    hop_s: f64,
    min_hz: f64,
) -> OnsetEnvelope {
    let spec = Spectrogram::with_window_s(x, sample_rate, window_s, hop_s);
    let bands = third_octave_bands(min_hz, 12_500.0, 0.49 * sample_rate);
    let edges: Vec<(f64, f64)> = bands.iter().map(|b| (b.low_hz, b.high_hz)).collect();
    let bank = FilterBank::rectangular(spec.bins(), spec.bin_hz(), &edges);
    let hop_s = spec.hop_s();
    let window_s = samples(window_s, sample_rate) as f64 / sample_rate;
    let count = bank.len();
    let mut values = vec![0.0; spec.frames()];
    if count == 0 {
        return OnsetEnvelope {
            values,
            hop_s,
            window_s,
        };
    }
    let powers = spec.band_powers(&bank);
    let floor = powers.iter().fold(0.0, |m: f64, &p| m.max(p)) * 1e-6;
    if floor > 0.0 {
        let level = |p: f64| power_db(p.max(floor));
        for i in 1..spec.frames() {
            let previous = &powers[(i - 1) * count..i * count];
            let current = &powers[i * count..(i + 1) * count];
            values[i] = current
                .iter()
                .zip(previous)
                .map(|(&c, &p)| (level(c) - level(p)).max(0.0))
                .sum::<f64>()
                / count as f64;
        }
    }
    OnsetEnvelope {
        values,
        hop_s,
        window_s,
    }
}

/// Compare the dynamics of two signals of equal length.
pub fn dynamics_metrics(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    config: &DynamicsConfig,
) -> DynamicsMetrics {
    let window = samples(config.window_s, sample_rate);
    let hop = samples(config.hop_s, sample_rate);
    let ref_env = mean_square_envelope(reference, window, hop);
    let cand_env = mean_square_envelope(candidate, window, hop);
    let max_of = |values: &[f64]| values.iter().fold(0.0, |m: f64, &v| m.max(v));
    let range = 10f64.powf(-config.range_db / 10.0);
    let ref_floor = max_of(&ref_env) * range;
    let cand_floor = max_of(&cand_env) * range;

    // Correlation: each envelope floored relative to its own maximum, so the
    // result does not change with gain.
    let to_db = |values: &[f64], floor: f64| -> Vec<f64> {
        values
            .iter()
            .map(|&p| {
                if floor > 0.0 {
                    power_db(p.max(floor))
                } else {
                    0.0
                }
            })
            .collect()
    };
    let rms_envelope_correlation =
        pearson(&to_db(&ref_env, ref_floor), &to_db(&cand_env, cand_floor));

    // Error: absolute levels, over the frames where the reference sounds.
    let (mut squares, mut used) = (0.0, 0usize);
    for (&r, &c) in ref_env.iter().zip(&cand_env) {
        if r > ref_floor {
            let d = power_db(c.max(ref_floor) / r);
            squares += d * d;
            used += 1;
        }
    }
    let rms_envelope_error_db = if used > 0 {
        (squares / used as f64).sqrt()
    } else {
        0.0
    };

    let onsets = |x: &[f64]| {
        onset_strength(
            x,
            sample_rate,
            config.onset_window_s,
            config.onset_hop_s,
            ONSET_MIN_HZ,
        )
    };
    let ref_onsets = onsets(reference);
    let cand_onsets = onsets(candidate);
    DynamicsMetrics {
        rms_envelope_correlation,
        rms_envelope_error_db,
        onset_strength_correlation: pearson(&ref_onsets.values, &cand_onsets.values),
    }
}
