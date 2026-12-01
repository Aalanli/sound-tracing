//! Third-octave bands: which frequency ranges are too loud, too quiet or
//! evolve wrongly over time.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::spectral::{FilterBank, Spectrogram, third_octave_bands};
use super::stats::{fit_line_unweighted, mean, power_db};

/// Settings of the third-octave band comparison.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct BandsConfig {
    /// Nominal centre of the lowest band, Hz.
    pub min_hz: f64,
    /// Nominal centre of the highest band, Hz (bands that would cross the
    /// Nyquist frequency are dropped).
    pub max_hz: f64,
    /// Window of the long-term spectrum, seconds. It has to be long: the
    /// 25 Hz band is under 6 Hz wide.
    pub level_window_s: f64,
    /// Window of the band envelopes, seconds.
    pub envelope_window_s: f64,
    /// Bands whose reference level is further than this below the strongest
    /// band are left out of the summary figures, dB.
    pub active_range_db: f64,
    /// Range below a band's loudest frame over which its envelope is
    /// compared, dB.
    pub envelope_range_db: f64,
}

impl Default for BandsConfig {
    fn default() -> Self {
        BandsConfig {
            min_hz: 25.0,
            max_hz: 16_000.0,
            level_window_s: 0.74,
            envelope_window_s: 0.093,
            active_range_db: 50.0,
            envelope_range_db: 50.0,
        }
    }
}

impl BandsConfig {
    pub fn validate(&self) -> Result<()> {
        if !(self.min_hz > 0.0 && self.max_hz >= self.min_hz) {
            return Err(Error::Config(
                "metrics.bands: need 0 < min_hz <= max_hz".into(),
            ));
        }
        let window_ok = |w: f64| w > 0.0 && w <= 4.0;
        if !window_ok(self.level_window_s) || !window_ok(self.envelope_window_s) {
            return Err(Error::Config(
                "metrics.bands: windows must lie in (0, 4] seconds".into(),
            ));
        }
        if !(self.active_range_db > 0.0 && self.envelope_range_db > 0.0) {
            return Err(Error::Config(
                "metrics.bands: ranges must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// The comparison in one third-octave band.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BandRow {
    /// Nominal centre frequency as text, used to name the band in reports.
    pub label: String,
    /// Nominal centre frequency, Hz.
    pub center_hz: f64,
    /// Long-term level of the reference in this band, dB re full scale (information).
    pub reference_level_db: f64,
    /// Long-term level of the candidate minus that of the reference, dB; 0 is best, positive means the candidate is too loud in this band. Depends on gain.
    pub level_diff_db: f64,
    /// RMS difference between the band's level over time in candidate and reference after removing the long-term level difference, dB; lower is better. Independent of gain.
    pub envelope_error_db: f64,
    /// Whether the reference has enough energy in this band for it to count in the summary figures.
    pub active: bool,
}

/// Third-octave band comparison of candidate and reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct BandMetrics {
    /// Mean absolute long-term level difference over the active bands, dB; lower is better. Depends on gain.
    pub level_error_db: f64,
    /// Standard deviation of the long-term level differences over the active bands (the error of the spectral shape), dB; lower is better. Independent of gain.
    pub shape_error_db: f64,
    /// Slope of the level difference against band frequency, dB per octave; 0 is best, positive means the candidate is brighter. Independent of gain.
    pub tilt_db_per_octave: f64,
    /// Mean over the active bands of the per-band envelope error, dB; lower is better. Independent of gain.
    pub envelope_error_db: f64,
    /// One row per third-octave band, low to high.
    pub bands: Vec<BandRow>,
}

/// Compare two signals of equal length band by band.
pub fn band_metrics(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    config: &BandsConfig,
) -> BandMetrics {
    let bands = third_octave_bands(config.min_hz, config.max_hz, 0.49 * sample_rate);
    if bands.is_empty() {
        return BandMetrics::default();
    }
    let edges: Vec<(f64, f64)> = bands.iter().map(|b| (b.low_hz, b.high_hz)).collect();

    // Long-term level per band from an averaged spectrum.
    let long_term = |x: &[f64]| -> Vec<f64> {
        let spec = Spectrogram::with_window_s(
            x,
            sample_rate,
            config.level_window_s,
            config.level_window_s / 2.0,
        );
        let bank = FilterBank::rectangular(spec.bins(), spec.bin_hz(), &edges);
        let mut out = vec![0.0; bank.len()];
        bank.apply(&spec.mean_spectrum(), &mut out);
        out
    };
    let ref_level = long_term(reference);
    let cand_level = long_term(candidate);
    let ref_total: f64 = ref_level.iter().sum();
    // A floor far below the reference keeps empty bands finite.
    let floor = ref_total * 1e-10;
    let strongest = ref_level.iter().fold(0.0, |m: f64, &p| m.max(p));
    let active_threshold = strongest * 10f64.powf(-config.active_range_db / 10.0);

    // Level of each band over time.
    let envelopes = |x: &[f64]| -> (Vec<f64>, usize) {
        let spec = Spectrogram::with_window_s(
            x,
            sample_rate,
            config.envelope_window_s,
            config.envelope_window_s / 4.0,
        );
        let bank = FilterBank::rectangular(spec.bins(), spec.bin_hz(), &edges);
        (spec.band_powers(&bank), spec.frames())
    };
    let (ref_env, ref_frames) = envelopes(reference);
    let (cand_env, cand_frames) = envelopes(candidate);
    let frames = ref_frames.min(cand_frames);
    let count = bands.len();
    let range = 10f64.powf(-config.envelope_range_db / 10.0);

    let rows: Vec<BandRow> = bands
        .iter()
        .enumerate()
        .map(|(b, band)| {
            let level_diff_db = power_db((cand_level[b] + floor) / (ref_level[b] + floor));
            // Envelope shape: bring the candidate to the reference's
            // long-term level in this band, then compare frame by frame over
            // a limited range below the band's loudest frame.
            let gain = if cand_level[b] > 0.0 && ref_level[b] > 0.0 {
                ref_level[b] / cand_level[b]
            } else {
                1.0
            };
            let peak = (0..frames).fold(0.0, |m: f64, i| m.max(ref_env[i * count + b]));
            let env_floor = peak * range;
            let (mut squares, mut used) = (0.0, 0usize);
            if env_floor > 0.0 {
                for i in 0..frames {
                    let r = ref_env[i * count + b];
                    let c = cand_env[i * count + b] * gain;
                    if r <= env_floor && c <= env_floor {
                        continue;
                    }
                    let d = power_db(c.max(env_floor) / r.max(env_floor));
                    squares += d * d;
                    used += 1;
                }
            }
            let label = if band.nominal_hz.fract() == 0.0 {
                format!("{:.0}", band.nominal_hz)
            } else {
                format!("{}", band.nominal_hz)
            };
            BandRow {
                label,
                center_hz: band.nominal_hz,
                reference_level_db: power_db(ref_level[b] + floor),
                level_diff_db,
                envelope_error_db: if used > 0 {
                    (squares / used as f64).sqrt()
                } else {
                    0.0
                },
                active: ref_level[b] >= active_threshold && ref_level[b] > 0.0,
            }
        })
        .collect();

    let active: Vec<&BandRow> = rows.iter().filter(|r| r.active).collect();
    let diffs: Vec<f64> = active.iter().map(|r| r.level_diff_db).collect();
    let mean_diff = mean(&diffs).unwrap_or(0.0);
    let shape_error_db = mean(
        &diffs
            .iter()
            .map(|d| (d - mean_diff).powi(2))
            .collect::<Vec<_>>(),
    )
    .map_or(0.0, f64::sqrt);
    let tilt_db_per_octave =
        fit_line_unweighted(active.iter().map(|r| (r.center_hz.log2(), r.level_diff_db)))
            .map_or(0.0, |line| line.slope);
    BandMetrics {
        level_error_db: mean(&diffs.iter().map(|d| d.abs()).collect::<Vec<_>>()).unwrap_or(0.0),
        shape_error_db,
        tilt_db_per_octave,
        envelope_error_db: mean(
            &active
                .iter()
                .map(|r| r.envelope_error_db)
                .collect::<Vec<_>>(),
        )
        .unwrap_or(0.0),
        bands: rows,
    }
}
