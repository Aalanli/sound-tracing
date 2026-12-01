//! Distances between short-time spectra: overall timbre and how it changes
//! over time, without regard to phase.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::spectral::{FilterBank, Spectrogram, cepstral_rows};

/// Settings of the spectral distances.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SpectrumConfig {
    /// Analysis window, seconds.
    pub window_s: f64,
    /// Time between frames, seconds.
    pub hop_s: f64,
    /// Windows of the multi-resolution STFT distance, seconds. Each uses a
    /// hop of a quarter window.
    pub multi_resolution_windows_s: Vec<f64>,
    /// Number of mel bands.
    pub mel_bands: usize,
    /// Lowest mel band edge, Hz.
    pub mel_min_hz: f64,
    /// Highest mel band edge, Hz (limited to the Nyquist frequency).
    pub mel_max_hz: f64,
    /// Number of cepstral coefficients in the mel-cepstral distortion.
    pub cepstral_coefficients: usize,
    /// Level below the loudest spectral value at which logarithmic spectra
    /// are floored, dB (negative). It keeps the recording's noise floor and
    /// the model's digital silence from dominating the log distances.
    pub floor_db: f64,
}

impl Default for SpectrumConfig {
    fn default() -> Self {
        SpectrumConfig {
            window_s: 0.046,
            hop_s: 0.0115,
            multi_resolution_windows_s: vec![0.0116, 0.0232, 0.0464],
            mel_bands: 80,
            mel_min_hz: 30.0,
            mel_max_hz: 16_000.0,
            cepstral_coefficients: 13,
            floor_db: -70.0,
        }
    }
}

impl SpectrumConfig {
    pub fn validate(&self) -> Result<()> {
        let window_ok = |w: f64| w > 0.0 && w <= 2.0;
        if !window_ok(self.window_s) || !(self.hop_s > 0.0 && self.hop_s <= self.window_s) {
            return Err(Error::Config(
                "metrics.spectrum: need 0 < hop_s <= window_s <= 2".into(),
            ));
        }
        if self.multi_resolution_windows_s.is_empty()
            || !self
                .multi_resolution_windows_s
                .iter()
                .all(|&w| window_ok(w))
        {
            return Err(Error::Config(
                "metrics.spectrum.multi_resolution_windows_s needs positive windows".into(),
            ));
        }
        if self.mel_bands < 2 || self.cepstral_coefficients == 0 {
            return Err(Error::Config(
                "metrics.spectrum: need at least 2 mel bands and 1 cepstral coefficient".into(),
            ));
        }
        if self.cepstral_coefficients >= self.mel_bands {
            return Err(Error::Config(
                "metrics.spectrum.cepstral_coefficients must be below mel_bands".into(),
            ));
        }
        if !(self.mel_min_hz >= 0.0 && self.mel_max_hz > self.mel_min_hz) {
            return Err(Error::Config(
                "metrics.spectrum: need 0 <= mel_min_hz < mel_max_hz".into(),
            ));
        }
        if !(self.floor_db < 0.0 && self.floor_db.is_finite()) {
            return Err(Error::Config(
                "metrics.spectrum.floor_db must be negative and finite".into(),
            ));
        }
        Ok(())
    }
}

/// Distances between the short-time spectra of candidate and reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct SpectrumMetrics {
    /// Log-spectral distance: RMS over frequency of the dB difference between the magnitude spectra, averaged over frames, dB; lower is better. Depends on gain.
    pub log_spectral_distance_db: f64,
    /// Spectral convergence: norm of the magnitude difference over the norm of the reference magnitudes, dimensionless; lower is better (1 for silence). Depends on gain.
    pub spectral_convergence: f64,
    /// Multi-resolution STFT distance: spectral convergence plus mean absolute log-magnitude difference (nepers), averaged over the window sizes; lower is better. Depends on gain.
    pub multi_resolution_stft: f64,
    /// Log-mel distance: RMS over mel bands of the dB difference, averaged over frames, dB; lower is better. Depends on gain.
    pub log_mel_distance_db: f64,
    /// Mel-cepstral distortion over the frames in which the reference is active, dB; lower is better. Independent of gain.
    pub mel_cepstral_distortion_db: f64,
}

/// Sum of squared magnitude differences and of squared reference magnitudes.
fn convergence_terms(reference: &Spectrogram, candidate: &Spectrogram) -> (f64, f64) {
    let (mut difference, mut total) = (0.0, 0.0);
    for (&r, &c) in reference.power().iter().zip(candidate.power()) {
        let d = c.sqrt() - r.sqrt();
        difference += d * d;
        total += r;
    }
    (difference, total)
}

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

/// Compare the short-time spectra of two signals of equal length.
pub fn spectrum_metrics(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    config: &SpectrumConfig,
) -> SpectrumMetrics {
    let ref_spec =
        Spectrogram::with_window_s(reference, sample_rate, config.window_s, config.hop_s);
    let cand_spec =
        Spectrogram::with_window_s(candidate, sample_rate, config.window_s, config.hop_s);
    let frames = ref_spec.frames().min(cand_spec.frames());
    let bins = ref_spec.bins();
    let floor_ratio = 10f64.powf(config.floor_db / 10.0);

    // Log-spectral distance, both spectra floored relative to the loudest
    // bin of the reference.
    let floor = ref_spec.max_power() * floor_ratio;
    let mut lsd_sum = 0.0;
    for i in 0..frames {
        let mut squares = 0.0;
        for (&r, &c) in ref_spec.frame(i).iter().zip(cand_spec.frame(i)) {
            let d = 10.0 * (c.max(floor) / r.max(floor)).log10();
            squares += d * d;
        }
        lsd_sum += (squares / bins as f64).sqrt();
    }
    let log_spectral_distance_db = if floor > 0.0 {
        lsd_sum / frames.max(1) as f64
    } else {
        0.0
    };

    let (difference, total) = convergence_terms(&ref_spec, &cand_spec);
    let spectral_convergence = ratio(difference, total).sqrt();

    // Mel spectra.
    let max_hz = config.mel_max_hz.min(0.5 * sample_rate);
    let bank = FilterBank::mel(
        bins,
        ref_spec.bin_hz(),
        config.mel_bands,
        config.mel_min_hz.min(0.5 * max_hz),
        max_hz,
    );
    let ref_mel = ref_spec.band_powers(&bank);
    let cand_mel = cand_spec.band_powers(&bank);
    let bands = bank.len();
    let max_of = |values: &[f64]| values.iter().fold(0.0, |m: f64, &v| m.max(v));
    let ref_mel_max = max_of(&ref_mel);
    let mel_floor = ref_mel_max * floor_ratio;
    let mut mel_sum = 0.0;
    for (r_row, c_row) in ref_mel
        .chunks(bands)
        .zip(cand_mel.chunks(bands))
        .take(frames)
    {
        let squares: f64 = r_row
            .iter()
            .zip(c_row)
            .map(|(&r, &c)| {
                let d = 10.0 * (c.max(mel_floor) / r.max(mel_floor)).log10();
                d * d
            })
            .sum();
        mel_sum += (squares / bands as f64).sqrt();
    }
    let log_mel_distance_db = if mel_floor > 0.0 {
        mel_sum / frames.max(1) as f64
    } else {
        0.0
    };

    // Mel-cepstral distortion. Each signal is floored relative to its own
    // maximum, so scaling a signal shifts all its log bands equally; that
    // shift lands in the zeroth coefficient, which is left out.
    let rows = cepstral_rows(bands, config.cepstral_coefficients);
    let cepstrum = |row: &[f64], floor: f64, log_bands: &mut [f64], out: &mut [f64]| {
        for (l, &p) in log_bands.iter_mut().zip(row) {
            // Log magnitude: half the log power.
            *l = if floor > 0.0 {
                0.5 * p.max(floor).ln()
            } else {
                0.0
            };
        }
        for (o, basis) in out.iter_mut().zip(&rows) {
            *o = basis.iter().zip(log_bands.iter()).map(|(b, l)| b * l).sum();
        }
    };
    let cand_mel_floor = max_of(&cand_mel) * floor_ratio;
    let ref_frame_power = ref_spec.frame_power();
    let active_threshold = max_of(&ref_frame_power) * 1e-6;
    let mut log_bands = vec![0.0; bands];
    let mut ref_cepstrum = vec![0.0; config.cepstral_coefficients];
    let mut cand_cepstrum = vec![0.0; config.cepstral_coefficients];
    let (mut mcd_sum, mut mcd_frames) = (0.0, 0usize);
    for (i, (r_row, c_row)) in ref_mel
        .chunks(bands)
        .zip(cand_mel.chunks(bands))
        .take(frames)
        .enumerate()
    {
        if ref_frame_power[i] < active_threshold {
            continue;
        }
        cepstrum(r_row, mel_floor, &mut log_bands, &mut ref_cepstrum);
        cepstrum(c_row, cand_mel_floor, &mut log_bands, &mut cand_cepstrum);
        let squares: f64 = ref_cepstrum
            .iter()
            .zip(&cand_cepstrum)
            .map(|(r, c)| (r - c) * (r - c))
            .sum();
        mcd_sum += 10.0 / std::f64::consts::LN_10 * (2.0 * squares).sqrt();
        mcd_frames += 1;
    }
    let mel_cepstral_distortion_db = ratio(mcd_sum, mcd_frames as f64);

    // Multi-resolution STFT distance.
    let mut resolution_sum = 0.0;
    for &window_s in &config.multi_resolution_windows_s {
        let r = Spectrogram::with_window_s(reference, sample_rate, window_s, window_s / 4.0);
        let c = Spectrogram::with_window_s(candidate, sample_rate, window_s, window_s / 4.0);
        let (difference, total) = convergence_terms(&r, &c);
        let floor = r.max_power() * floor_ratio;
        let log_difference: f64 = if floor > 0.0 {
            r.power()
                .iter()
                .zip(c.power())
                .map(|(&rp, &cp)| 0.5 * (cp.max(floor) / rp.max(floor)).ln().abs())
                .sum::<f64>()
                / r.power().len().max(1) as f64
        } else {
            0.0
        };
        resolution_sum += ratio(difference, total).sqrt() + log_difference;
    }
    let multi_resolution_stft =
        resolution_sum / config.multi_resolution_windows_s.len().max(1) as f64;

    SpectrumMetrics {
        log_spectral_distance_db,
        spectral_convergence,
        multi_resolution_stft,
        log_mel_distance_db,
        mel_cepstral_distortion_db,
    }
}
