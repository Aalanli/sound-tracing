//! Short-time Fourier analysis shared by the metrics: windows, spectrograms
//! and filter banks (third-octave, semitone and mel bands).

use std::f64::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};

/// Periodic Hann window of length `n`.
pub fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect()
}

/// A forward real FFT of the given length.
pub fn plan_fft(n: usize) -> Arc<dyn RealToComplex<f64>> {
    RealFftPlanner::<f64>::new().plan_fft_forward(n)
}

/// Smallest power of two that is at least `n`.
pub fn next_pow2(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Number of samples in `seconds`, at least one.
pub fn samples(seconds: f64, sample_rate: f64) -> usize {
    ((seconds * sample_rate).round() as usize).max(1)
}

/// Power spectra of overlapping, Hann-windowed frames of a signal.
///
/// Frame `i` is centred on sample `i · hop`; the signal is taken as zero
/// outside its ends. The power is scaled so that the sum over the bins of a
/// frame is the mean square of the windowed samples: a full-scale sine sums
/// to 0.5 (−3 dB).
pub struct Spectrogram {
    /// Samples per second of the analysed signal.
    pub sample_rate: f64,
    /// FFT length.
    pub n_fft: usize,
    /// Samples between frames.
    pub hop: usize,
    bins: usize,
    frames: usize,
    power: Vec<f64>,
}

impl Spectrogram {
    /// Analyse `x` with a window of `window_len` samples, zero-padded to
    /// `n_fft`, every `hop` samples.
    pub fn new(x: &[f64], sample_rate: f64, window_len: usize, n_fft: usize, hop: usize) -> Self {
        let window_len = window_len.clamp(2, n_fft);
        let hop = hop.max(1);
        let window = hann(window_len);
        let window_energy: f64 = window.iter().map(|w| w * w).sum();
        let scale = 1.0 / (n_fft as f64 * window_energy);
        let fft = plan_fft(n_fft);
        let bins = n_fft / 2 + 1;
        let frames = x.len() / hop + 1;
        let half = (window_len / 2) as isize;
        let mut power = vec![0.0; frames * bins];
        power.par_chunks_mut(bins).enumerate().for_each_init(
            || {
                (
                    fft.make_input_vec(),
                    fft.make_output_vec(),
                    fft.make_scratch_vec(),
                )
            },
            |(input, output, scratch), (frame, row)| {
                input.fill(0.0);
                let start = (frame * hop) as isize - half;
                for (j, w) in window.iter().enumerate() {
                    let index = start + j as isize;
                    if index >= 0 && (index as usize) < x.len() {
                        input[j] = w * x[index as usize];
                    }
                }
                fft.process_with_scratch(input, output, scratch)
                    .expect("buffers come from the plan");
                for (k, (p, c)) in row.iter_mut().zip(output.iter()).enumerate() {
                    // Every bin but the first and last stands for two
                    // conjugate bins of the full spectrum.
                    let sides = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
                    *p = sides * c.norm_sqr() * scale;
                }
            },
        );
        Spectrogram {
            sample_rate,
            n_fft,
            hop,
            bins,
            frames,
            power,
        }
    }

    /// Analyse with a window given in seconds; the FFT length is the next
    /// power of two.
    pub fn with_window_s(x: &[f64], sample_rate: f64, window_s: f64, hop_s: f64) -> Self {
        let window_len = samples(window_s, sample_rate).max(2);
        Spectrogram::new(
            x,
            sample_rate,
            window_len,
            next_pow2(window_len),
            samples(hop_s, sample_rate),
        )
    }

    /// Number of frames.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Number of frequency bins per frame.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Spacing of the frequency bins, Hz.
    pub fn bin_hz(&self) -> f64 {
        self.sample_rate / self.n_fft as f64
    }

    /// Seconds between frames.
    pub fn hop_s(&self) -> f64 {
        self.hop as f64 / self.sample_rate
    }

    /// Power per bin of frame `i`.
    pub fn frame(&self, i: usize) -> &[f64] {
        &self.power[i * self.bins..(i + 1) * self.bins]
    }

    /// All frames, one after the other.
    pub fn power(&self) -> &[f64] {
        &self.power
    }

    /// Largest power of any bin of any frame.
    pub fn max_power(&self) -> f64 {
        self.power.iter().fold(0.0, |m: f64, &p| m.max(p))
    }

    /// Sum over bins of each frame: the mean square of the windowed frame.
    pub fn frame_power(&self) -> Vec<f64> {
        (0..self.frames)
            .map(|i| self.frame(i).iter().sum())
            .collect()
    }

    /// Average power per bin over all frames (a long-term spectrum).
    pub fn mean_spectrum(&self) -> Vec<f64> {
        let mut sum = vec![0.0; self.bins];
        for i in 0..self.frames {
            for (s, p) in sum.iter_mut().zip(self.frame(i)) {
                *s += p;
            }
        }
        let inv = 1.0 / self.frames.max(1) as f64;
        sum.iter_mut().for_each(|s| *s *= inv);
        sum
    }

    /// Apply a filter bank to every frame. The result has
    /// `frames × bank.len()` values, frame after frame.
    pub fn band_powers(&self, bank: &FilterBank) -> Vec<f64> {
        let mut out = vec![0.0; self.frames * bank.len()];
        if bank.is_empty() {
            return out;
        }
        for (i, row) in out.chunks_mut(bank.len()).enumerate() {
            bank.apply(self.frame(i), row);
        }
        out
    }
}

/// A set of weighted sums over the bins of a spectrum, one per band.
pub struct FilterBank {
    /// For each band: the first bin and the weights of consecutive bins.
    rows: Vec<(usize, Vec<f64>)>,
}

impl FilterBank {
    /// Rectangular bands between the given `(low, high)` edges in Hz. A bin
    /// stands for the interval of one bin width around its centre and
    /// contributes in proportion to its overlap with the band, so bands
    /// narrower than a bin still share the power fairly.
    pub fn rectangular(bins: usize, bin_hz: f64, edges: &[(f64, f64)]) -> Self {
        let rows = edges
            .iter()
            .map(|&(low, high)| {
                let first = ((low / bin_hz + 0.5).floor().max(0.0) as usize).min(bins);
                let mut weights = Vec::new();
                let mut k = first;
                while k < bins {
                    let bin_low = (k as f64 - 0.5) * bin_hz;
                    let bin_high = bin_low + bin_hz;
                    if bin_low >= high {
                        break;
                    }
                    let overlap = bin_high.min(high) - bin_low.max(low);
                    weights.push(overlap.max(0.0) / bin_hz);
                    k += 1;
                }
                (first, weights)
            })
            .collect();
        FilterBank { rows }
    }

    /// Triangular filters with centres equally spaced on the mel scale
    /// between `min_hz` and `max_hz`, each with unit peak.
    pub fn mel(bins: usize, bin_hz: f64, bands: usize, min_hz: f64, max_hz: f64) -> Self {
        let to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let (mel_low, mel_high) = (to_mel(min_hz), to_mel(max_hz));
        let points: Vec<f64> = (0..bands + 2)
            .map(|i| to_hz(mel_low + (mel_high - mel_low) * i as f64 / (bands + 1) as f64))
            .collect();
        let rows = (0..bands)
            .map(|b| {
                let (low, centre, high) = (points[b], points[b + 1], points[b + 2]);
                let first = ((low / bin_hz).ceil().max(0.0) as usize).min(bins);
                let mut weights = Vec::new();
                let mut k = first;
                while k < bins && (k as f64) * bin_hz < high {
                    let f = k as f64 * bin_hz;
                    let w = if f <= centre {
                        (f - low) / (centre - low)
                    } else {
                        (high - f) / (high - centre)
                    };
                    weights.push(w.max(0.0));
                    k += 1;
                }
                if weights.iter().all(|&w| w <= 0.0) {
                    // The filter is narrower than a bin: give it the nearest one.
                    let nearest = ((centre / bin_hz).round() as usize).min(bins.saturating_sub(1));
                    return (nearest, vec![1.0]);
                }
                (first, weights)
            })
            .collect();
        FilterBank { rows }
    }

    /// Number of bands.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the bank has no bands.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Weighted sums of `spectrum` into `out`, one value per band.
    pub fn apply(&self, spectrum: &[f64], out: &mut [f64]) {
        for (o, (first, weights)) in out.iter_mut().zip(&self.rows) {
            *o = weights
                .iter()
                .zip(&spectrum[*first..])
                .map(|(w, p)| w * p)
                .sum();
        }
    }
}

/// Nominal centre frequencies of the third-octave bands from 25 Hz to 20 kHz.
pub const THIRD_OCTAVE_NOMINAL_HZ: [f64; 30] = [
    25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
    630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
    10000.0, 12500.0, 16000.0, 20000.0,
];

/// A third-octave band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThirdOctaveBand {
    /// Nominal centre frequency used as the band's name, Hz.
    pub nominal_hz: f64,
    /// Exact centre frequency `1000 · 2^(i/3)`, Hz.
    pub center_hz: f64,
    /// Lower edge, Hz.
    pub low_hz: f64,
    /// Upper edge, Hz.
    pub high_hz: f64,
}

/// The third-octave bands whose nominal centre lies in `min_hz..=max_hz` and
/// whose upper edge stays below `limit_hz`.
pub fn third_octave_bands(min_hz: f64, max_hz: f64, limit_hz: f64) -> Vec<ThirdOctaveBand> {
    THIRD_OCTAVE_NOMINAL_HZ
        .iter()
        .enumerate()
        .map(|(i, &nominal_hz)| {
            // Band 16 of the table is the 1 kHz band.
            let center_hz = 1000.0 * 2f64.powf((i as f64 - 16.0) / 3.0);
            ThirdOctaveBand {
                nominal_hz,
                center_hz,
                low_hz: center_hz * 2f64.powf(-1.0 / 6.0),
                high_hz: center_hz * 2f64.powf(1.0 / 6.0),
            }
        })
        .filter(|band| {
            band.nominal_hz >= min_hz && band.nominal_hz <= max_hz && band.high_hz <= limit_hz
        })
        .collect()
}

/// Rows of the cosine transform that turns `inputs` log-band values into
/// cepstral coefficients `1..=coefficients` (the zeroth, the overall level,
/// is left out).
///
/// The scaling is that of a Fourier series of the log spectrum,
/// `L(m) = c₀ + 2·Σ cₖ·cos(π·k·(m + ½)/M)`, which is the convention the
/// mel-cepstral distortion formula assumes.
pub fn cepstral_rows(inputs: usize, coefficients: usize) -> Vec<Vec<f64>> {
    (1..=coefficients)
        .map(|k| {
            (0..inputs)
                .map(|m| (PI * k as f64 * (m as f64 + 0.5) / inputs as f64).cos() / inputs as f64)
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: f64, hz: f64, amplitude: f64, seconds: f64) -> Vec<f64> {
        (0..(rate * seconds) as usize)
            .map(|i| amplitude * (2.0 * PI * hz * i as f64 / rate).sin())
            .collect()
    }

    #[test]
    fn frame_power_is_the_mean_square() {
        let x = sine(48_000.0, 1_000.0, 0.5, 1.0);
        let spec = Spectrogram::new(&x, 48_000.0, 2048, 2048, 512);
        let power = spec.frame_power();
        // Away from the edges every frame holds a steady sine of amplitude 0.5.
        let middle = power[power.len() / 2];
        assert!((middle - 0.125).abs() < 1e-3, "{middle}");
        assert_eq!(spec.frames(), 48_000 / 512 + 1);
    }

    #[test]
    fn rectangular_bands_partition_the_power() {
        let x = sine(48_000.0, 997.0, 1.0, 0.5);
        let spec = Spectrogram::new(&x, 48_000.0, 4096, 4096, 1024);
        let bands = third_octave_bands(25.0, 20_000.0, 24_000.0);
        let edges: Vec<_> = bands.iter().map(|b| (b.low_hz, b.high_hz)).collect();
        let bank = FilterBank::rectangular(spec.bins(), spec.bin_hz(), &edges);
        let mut out = vec![0.0; bank.len()];
        bank.apply(spec.frame(spec.frames() / 2), &mut out);
        let total: f64 = out.iter().sum();
        let index = bands.iter().position(|b| b.nominal_hz == 1000.0).unwrap();
        assert!((total - 0.5).abs() < 1e-3);
        assert!(out[index] / total > 0.999);
        // Adjacent bands share an edge exactly, so nothing is counted twice.
        for pair in bands.windows(2) {
            assert!((pair[0].high_hz - pair[1].low_hz).abs() < 1e-9);
        }
    }

    #[test]
    fn mel_filters_all_have_weight() {
        let bank = FilterBank::mel(257, 44_100.0 / 512.0, 80, 30.0, 16_000.0);
        assert_eq!(bank.len(), 80);
        for (_, weights) in &bank.rows {
            assert!(weights.iter().sum::<f64>() > 0.0);
        }
    }

    #[test]
    fn cepstral_rows_invert_a_cosine_series() {
        // A log spectrum made of two cosine terms has exactly those two
        // cepstral coefficients.
        let bands = 40;
        let log_spectrum: Vec<f64> = (0..bands)
            .map(|m| {
                let phase = PI * (m as f64 + 0.5) / bands as f64;
                1.5 + 2.0 * 0.25 * (2.0 * phase).cos() - 2.0 * 0.1 * (5.0 * phase).cos()
            })
            .collect();
        let coefficients: Vec<f64> = cepstral_rows(bands, 13)
            .iter()
            .map(|row| row.iter().zip(&log_spectrum).map(|(a, b)| a * b).sum())
            .collect();
        for (k, c) in coefficients.iter().enumerate() {
            let expected = match k + 1 {
                2 => 0.25,
                5 => -0.1,
                _ => 0.0,
            };
            assert!((c - expected).abs() < 1e-12, "c{} = {c}", k + 1);
        }
    }
}
