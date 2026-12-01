//! The octave bands as filters, and the band-limited pulse that carries one
//! sound path.
//!
//! Surface and air properties are given per octave band. A response whose
//! gain differs per band is assembled as `Σ_b g_b · (w_b ∗ x)`, where the band
//! filters `w_b` have real, non-negative frequency responses `W_b(f)` that add
//! up to exactly one at every frequency. Equal band gains therefore leave a
//! signal untouched, and unequal ones interpolate smoothly between the band
//! centres: between two neighbouring centres the two weights are
//! `cos²` and `sin²` of the position on a logarithmic frequency axis. The
//! lowest band extends down to 0 Hz and the highest up to the Nyquist
//! frequency.
//!
//! The filters have zero phase, so they do not move a reflection in time.

use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::config::{BAND_CENTERS_HZ, BAND_COUNT};

/// Frequency response `W_b(f)` of the filter of one band.
pub(crate) fn band_weight(band: usize, frequency_hz: f64) -> f64 {
    let lowest = BAND_CENTERS_HZ[0];
    if frequency_hz <= lowest {
        return if band == 0 { 1.0 } else { 0.0 };
    }
    // Position in octaves above the lowest centre: band b is centred at b.
    let offset = (frequency_hz / lowest).log2() - band as f64;
    if band == BAND_COUNT - 1 && offset >= 0.0 {
        return 1.0;
    }
    if offset.abs() >= 1.0 {
        return 0.0;
    }
    (FRAC_PI_2 * offset).cos().powi(2)
}

/// The band filters for signals of one length, applied by FFT. The filtering
/// is circular: callers leave room for the filters' ringing.
pub(crate) struct BandFilters {
    len: usize,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    /// `weights[bin][band]`.
    weights: Vec<[f64; BAND_COUNT]>,
}

impl BandFilters {
    /// Filters for signals of `len` samples (an even number).
    pub fn new(len: usize, sample_rate: f64) -> Self {
        assert!(len >= 2 && len.is_multiple_of(2), "FFT length must be even");
        let mut planner = RealFftPlanner::<f64>::new();
        let weights = (0..=len / 2)
            .map(|bin| {
                let frequency = bin as f64 * sample_rate / len as f64;
                std::array::from_fn(|band| band_weight(band, frequency))
            })
            .collect();
        BandFilters {
            len,
            forward: planner.plan_fft_forward(len),
            inverse: planner.plan_fft_inverse(len),
            weights,
        }
    }

    /// Signal length the filters work on.
    pub fn len(&self) -> usize {
        self.len
    }

    /// `out = Σ_b w_b ∗ trains[b]`: each band's signal through its filter,
    /// summed. The trains are used as scratch space.
    pub fn merge(&self, trains: &mut [Vec<f64>], out: &mut [f64]) {
        assert_eq!(trains.len(), BAND_COUNT);
        let mut spectrum = self.forward.make_output_vec();
        let mut sum = vec![Complex::new(0.0, 0.0); spectrum.len()];
        for (band, train) in trains.iter_mut().enumerate() {
            if train.iter().all(|&x| x == 0.0) {
                continue;
            }
            self.forward
                .process(train, &mut spectrum)
                .expect("buffers have the planned length");
            for ((acc, value), weights) in sum.iter_mut().zip(&spectrum).zip(&self.weights) {
                *acc += value * weights[band];
            }
        }
        self.inverse
            .process(&mut sum, out)
            .expect("real weights keep the spectrum Hermitian");
        let scale = 1.0 / self.len as f64;
        for x in out.iter_mut() {
            *x *= scale;
        }
    }

    /// Hand the part `w_b ∗ signal` of each wanted band to `each(band, part)`.
    /// The parts of all bands add up to the signal. The signal is used as
    /// scratch space.
    pub fn split(
        &self,
        signal: &mut [f64],
        wanted: &[bool; BAND_COUNT],
        mut each: impl FnMut(usize, &[f64]),
    ) {
        let mut spectrum = self.forward.make_output_vec();
        self.forward
            .process(signal, &mut spectrum)
            .expect("buffers have the planned length");
        let mut part_spectrum = spectrum.clone();
        let mut part = self.inverse.make_output_vec();
        let scale = 1.0 / self.len as f64;
        for band in (0..BAND_COUNT).filter(|&band| wanted[band]) {
            for ((out, value), weights) in
                part_spectrum.iter_mut().zip(&spectrum).zip(&self.weights)
            {
                *out = value * (weights[band] * scale);
            }
            self.inverse
                .process(&mut part_spectrum, &mut part)
                .expect("real weights keep the spectrum Hermitian");
            each(band, &part);
        }
    }
}

/// Half the length of the pulse that represents one sound path, samples.
pub(crate) const PULSE_HALF_WIDTH: usize = 32;
/// Number of samples one pulse touches.
pub(crate) const PULSE_TAPS: usize = 2 * PULSE_HALF_WIDTH;

/// Entries of the window table per sample.
const WINDOW_RESOLUTION: usize = 32;
/// Shape parameter of the Kaiser window: side lobes near −90 dB.
const KAISER_BETA: f64 = 9.0;

/// A unit pulse at a fractional sample position: `sinc(n − position)` under a
/// Kaiser window, scaled so that its samples add up to exactly one. At a whole
/// sample position it is a single sample of height one.
pub(crate) struct PulseKernel {
    /// The window for offsets `i / WINDOW_RESOLUTION` samples from the centre.
    window: Vec<f64>,
}

/// Modified Bessel function of the first kind and order zero.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..60 {
        term *= quarter / (k * k) as f64;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

impl PulseKernel {
    pub fn new() -> Self {
        let entries = PULSE_HALF_WIDTH * WINDOW_RESOLUTION;
        let window = (0..=entries + 1)
            .map(|i| {
                let x = (i as f64 / entries as f64).min(1.0);
                bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / bessel_i0(KAISER_BETA)
            })
            .collect();
        PulseKernel { window }
    }

    #[inline]
    fn window_at(&self, offset: f64) -> f64 {
        let position = offset.abs() * WINDOW_RESOLUTION as f64;
        let index = (position as usize).min(self.window.len() - 2);
        let fraction = position - index as f64;
        self.window[index] + fraction * (self.window[index + 1] - self.window[index])
    }

    /// The samples of a unit pulse centred at `position` (in samples). Returns
    /// the index of the sample `taps[0]` belongs to, which can be negative.
    pub fn taps(&self, position: f64, taps: &mut [f64; PULSE_TAPS]) -> i64 {
        let base = position.floor();
        let fraction = position - base;
        let centre = PULSE_HALF_WIDTH - 1;
        let first = base as i64 - centre as i64;
        if fraction < 1e-9 {
            *taps = [0.0; PULSE_TAPS];
            taps[centre] = 1.0;
            return first;
        }
        // sin(π·(j − fraction)) = −(−1)^j · sin(π·fraction) for whole j.
        let sine = (PI * fraction).sin();
        let mut sum = 0.0;
        for (k, tap) in taps.iter_mut().enumerate() {
            let j = k as i64 - centre as i64;
            let x = j as f64 - fraction;
            let sign = if j % 2 == 0 { -1.0 } else { 1.0 };
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                sign * sine / (PI * x)
            };
            *tap = sinc * self.window_at(x);
            sum += *tap;
        }
        for tap in taps.iter_mut() {
            *tap /= sum;
        }
        first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_weights_add_up_to_one() {
        let mut frequency = 1.0;
        while frequency < 30_000.0 {
            let weights: Vec<f64> = (0..BAND_COUNT).map(|b| band_weight(b, frequency)).collect();
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "{frequency} Hz: {sum}");
            assert!(weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
            frequency *= 1.01;
        }
        for (band, centre) in BAND_CENTERS_HZ.iter().enumerate() {
            assert!((band_weight(band, *centre) - 1.0).abs() < 1e-12);
            // Halfway to the next centre on the logarithmic axis the two
            // bands share the signal equally.
            if band + 1 < BAND_COUNT {
                let crossover = centre * 2f64.sqrt();
                assert!((band_weight(band, crossover) - 0.5).abs() < 1e-12);
                assert!((band_weight(band + 1, crossover) - 0.5).abs() < 1e-12);
            }
        }
        assert_eq!(band_weight(0, 0.0), 1.0);
        assert_eq!(band_weight(BAND_COUNT - 1, 20_000.0), 1.0);
    }

    #[test]
    fn equal_gains_leave_a_signal_unchanged() {
        let len = 4096;
        let filters = BandFilters::new(len, 48_000.0);
        let mut signal = vec![0.0; len];
        signal[100] = 1.0;
        signal[101] = -0.5;
        signal[3000] = 0.25;
        let mut trains = vec![signal.clone(); BAND_COUNT];
        let mut out = vec![0.0; len];
        filters.merge(&mut trains, &mut out);
        for (got, want) in out.iter().zip(&signal) {
            assert!((got - want).abs() < 1e-12);
        }

        let mut sum = vec![0.0; len];
        let mut scratch = signal.clone();
        filters.split(&mut scratch, &[true; BAND_COUNT], |_, part| {
            for (acc, x) in sum.iter_mut().zip(part) {
                *acc += x;
            }
        });
        for (got, want) in sum.iter().zip(&signal) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    #[test]
    fn a_tone_at_a_band_centre_stays_in_its_band() {
        let len = 4800;
        let sample_rate = 48_000.0;
        let filters = BandFilters::new(len, sample_rate);
        // 1 kHz: a whole number of periods, so the tone sits on one FFT bin.
        let tone: Vec<f64> = (0..len)
            .map(|n| (2.0 * PI * 1000.0 * n as f64 / sample_rate).sin())
            .collect();
        let mut energies = [0.0; BAND_COUNT];
        filters.split(&mut tone.clone(), &[true; BAND_COUNT], |band, part| {
            energies[band] = part.iter().map(|x| x * x).sum::<f64>();
        });
        let total = tone.iter().map(|x| x * x).sum::<f64>();
        assert!((energies[4] / total - 1.0).abs() < 1e-9);
        for (band, energy) in energies.iter().enumerate() {
            if band != 4 {
                assert!(energy / total < 1e-18);
            }
        }
    }

    #[test]
    fn pulse_keeps_its_area_and_its_position() {
        let kernel = PulseKernel::new();
        let mut taps = [0.0; PULSE_TAPS];

        let first = kernel.taps(200.0, &mut taps);
        assert_eq!(first + PULSE_HALF_WIDTH as i64 - 1, 200);
        assert_eq!(taps[PULSE_HALF_WIDTH - 1], 1.0);
        assert_eq!(taps.iter().filter(|&&x| x != 0.0).count(), 1);

        let mut worst_centroid: f64 = 0.0;
        for step in 1..40 {
            let position = 137.0 + step as f64 / 40.0;
            let first = kernel.taps(position, &mut taps);
            let sum: f64 = taps.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
            let centroid: f64 = taps
                .iter()
                .enumerate()
                .map(|(k, tap)| (first + k as i64) as f64 * tap)
                .sum();
            worst_centroid = worst_centroid.max((centroid - position).abs());
        }
        println!("pulse centroid error: {worst_centroid:.2e} samples");
        assert!(worst_centroid < 1e-3);
    }

    #[test]
    fn pulse_is_band_limited_and_delays_all_frequencies_alike() {
        // The spectrum of a pulse at a fractional position must be
        // exp(−iω·position) up to close to the Nyquist frequency.
        let kernel = PulseKernel::new();
        let mut taps = [0.0; PULSE_TAPS];
        let position = 40.37;
        let first = kernel.taps(position, &mut taps);
        for step in 1..=20 {
            // Up to 0.8 of the Nyquist frequency.
            let omega = PI * 0.8 * step as f64 / 20.0;
            let mut response = Complex::new(0.0, 0.0);
            for (k, tap) in taps.iter().enumerate() {
                response += Complex::from_polar(*tap, -omega * (first + k as i64) as f64);
            }
            let ideal = Complex::from_polar(1.0, -omega * position);
            assert!((response - ideal).norm() < 2e-3, "ω = {omega}: {response}");
        }
    }
}
