//! From board motion to source signals: mixing with the radiation weights,
//! decimation to the output rate, and the end-of-render detection.

use std::f64::consts::PI;

use crate::stage::RadiationModel;

use super::kernels::{self, MIX_PAD, MIX_ROWS, Simd};

/// Mixes blocks of modal accelerations and velocities into source signals,
///
/// ```text
/// signal_s(t) = Σ_m accel_weights[s][m]·ä_m(t) + velocity_weights[s][m]·ȧ_m(t)
/// ```
///
/// The modal history of a block is stored in single precision (each mode's
/// own amplitude sets its rounding, about 144 dB below it) and multiplied
/// with the weight matrix a block at a time. This runs on the calling
/// thread: for a full-size model it is a small fraction of the time
/// stepping, and handing it to a thread pool cost more than it saved.
pub(crate) struct Mixer {
    n_sources: usize,
    n_modes: usize,
    /// Length of one history row: accelerations then velocities, padded.
    width: usize,
    /// `n_sources × width`: per source, acceleration weights then velocity weights.
    weights: Vec<f32>,
    /// `capacity × width` modal history of the current block.
    history: Vec<f32>,
    capacity: usize,
    fill: usize,
    /// `capacity × n_sources` mixed block, time-major.
    mixed: Vec<f32>,
    simd: Simd,
}

impl Mixer {
    /// A mixer for `radiation` over `n_modes` board modes that collects
    /// `capacity` steps per block.
    pub(crate) fn new(radiation: &RadiationModel, n_modes: usize, capacity: usize) -> Self {
        let n_sources = radiation.sources.len();
        let width = (2 * n_modes).div_ceil(MIX_PAD) * MIX_PAD;
        let mut weights = vec![0.0f32; n_sources * width];
        for s in 0..n_sources {
            let row = &mut weights[s * width..(s + 1) * width];
            for m in 0..n_modes {
                row[m] = radiation.accel_weights.get(s, m) as f32;
                row[n_modes + m] = radiation.velocity_weights.get(s, m) as f32;
            }
        }
        Mixer {
            n_sources,
            n_modes,
            width,
            weights,
            history: vec![0.0; capacity * width],
            capacity,
            fill: 0,
            mixed: vec![0.0; capacity * n_sources],
            simd: Simd::detect(),
        }
    }

    /// Append one step of modal accelerations and velocities.
    pub(crate) fn push(&mut self, acceleration: &[f64], velocity: &[f64]) {
        debug_assert!(self.fill < self.capacity);
        let row = &mut self.history[self.fill * self.width..(self.fill + 1) * self.width];
        let (acc, vel) = row.split_at_mut(self.n_modes);
        for (o, &x) in acc.iter_mut().zip(acceleration) {
            *o = x as f32;
        }
        for (o, &x) in vel.iter_mut().zip(velocity) {
            *o = x as f32;
        }
        self.fill += 1;
    }

    /// Whether the block is full and must be mixed before the next push.
    pub(crate) fn is_full(&self) -> bool {
        self.fill == self.capacity
    }

    /// Mix the collected steps. Returns the number of steps and their source
    /// signals, time-major: `signals[step·n_sources + source]`. The block is
    /// empty afterwards.
    pub(crate) fn mix(&mut self) -> (usize, &[f32]) {
        let steps = self.fill;
        self.fill = 0;
        if self.n_sources == 0 || steps == 0 {
            return (steps, &[]);
        }
        let (width, n_sources, simd) = (self.width, self.n_sources, self.simd);
        let weights = &self.weights;
        let history = &self.history[..steps * width];
        let mixed = &mut self.mixed[..steps * n_sources];
        if width == 0 {
            // A board without modes does not move.
            mixed.fill(0.0);
            return (steps, mixed);
        }
        // A few steps at a time, so that their history stays in the nearest
        // cache while all weight rows pass over it.
        for (out, hist) in mixed
            .chunks_mut(MIX_ROWS * n_sources)
            .zip(history.chunks(MIX_ROWS * width))
        {
            kernels::mix_tile(simd, weights, width, n_sources, hist, out);
        }
        (steps, mixed)
    }
}

/// Zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = 0.5 * x;
    for k in 1..200 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// Taps of the low-pass filter used before keeping every `factor`-th sample.
///
/// A Kaiser-windowed sinc with unit gain at zero frequency. It is flat up to
/// `passband` times the output Nyquist frequency and reaches
/// `attenuation_db` at the output Nyquist frequency, so everything that
/// would fold back is removed. The length is odd: the filter has zero phase
/// when centred on the sample that is kept.
pub(crate) fn decimation_taps(factor: usize, passband: f64, attenuation_db: f64) -> Vec<f64> {
    if factor <= 1 {
        return vec![1.0];
    }
    // Frequencies in cycles per input sample.
    let stop = 0.5 / factor as f64;
    let pass = passband * stop;
    let cutoff = 0.5 * (pass + stop);
    let transition = 2.0 * PI * (stop - pass);
    let beta = if attenuation_db > 50.0 {
        0.1102 * (attenuation_db - 8.7)
    } else {
        0.5842 * (attenuation_db - 21.0).powf(0.4) + 0.07886 * (attenuation_db - 21.0)
    };
    let order = ((attenuation_db - 7.95) / (2.285 * transition)).ceil() as usize;
    let half = order.div_ceil(2);
    let n = 2 * half + 1;
    let mut taps = Vec::with_capacity(n);
    let norm = bessel_i0(beta);
    for k in 0..n {
        let x = k as f64 - half as f64;
        let sinc = if x == 0.0 {
            2.0 * cutoff
        } else {
            (2.0 * PI * cutoff * x).sin() / (PI * x)
        };
        let r = x / half as f64;
        let window = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / norm;
        taps.push(sinc * window);
    }
    let sum: f64 = taps.iter().sum();
    taps.iter_mut().for_each(|t| *t /= sum);
    taps
}

/// Low-pass filters source signals at the internal rate and keeps every
/// `factor`-th sample, block by block. Output sample `m` is centred on input
/// sample `m·factor`, so the output has no delay.
pub(crate) struct Decimator {
    factor: usize,
    taps: Vec<f64>,
    /// Half the filter length: input samples needed on either side.
    half: usize,
    /// Per source: input samples not yet fully used. The first of them is
    /// input sample `next_out·factor − half` (samples before time zero are zero).
    pending: Vec<Vec<f32>>,
    /// Number of output samples produced so far.
    next_out: usize,
    simd: Simd,
}

impl Decimator {
    pub(crate) fn new(n_sources: usize, factor: usize, taps: Vec<f64>) -> Self {
        let half = taps.len() / 2;
        Decimator {
            factor: factor.max(1),
            taps,
            half,
            pending: vec![vec![0.0; half]; n_sources],
            next_out: 0,
            simd: Simd::detect(),
        }
    }

    /// Input samples needed beyond the one an output sample is centred on.
    pub(crate) fn lookahead(&self) -> usize {
        self.half
    }

    /// Feed `steps` input samples per source (`block` is time-major,
    /// `block[step·n_sources + source]`) and append the output samples that
    /// have become complete to `outputs`. Returns how many were appended per
    /// source.
    pub(crate) fn push(&mut self, steps: usize, block: &[f32], outputs: &mut [Vec<f32>]) -> usize {
        let n_sources = self.pending.len();
        if n_sources == 0 {
            return 0;
        }
        let (factor, taps, simd) = (self.factor, &self.taps, self.simd);
        let available = self.pending[0].len() + steps;
        let produce = if available >= taps.len() {
            (available - taps.len()) / factor + 1
        } else {
            0
        };
        for (s, (pending, output)) in self.pending.iter_mut().zip(outputs.iter_mut()).enumerate() {
            pending.extend((0..steps).map(|t| block[t * n_sources + s]));
            if taps.len() == 1 {
                output.extend(pending.iter().step_by(factor).take(produce));
            } else {
                output.extend((0..produce).map(|m| {
                    kernels::fir(simd, taps, &pending[m * factor..m * factor + taps.len()]) as f32
                }));
            }
            pending.drain(..produce * factor);
        }
        self.next_out += produce;
        produce
    }

    /// Number of output samples produced so far.
    pub(crate) fn produced(&self) -> usize {
        self.next_out
    }
}

/// Decides when the render may stop before its full length: once the output
/// has stayed below a fraction of its peak for a given time.
pub(crate) struct TailDetector {
    /// Threshold relative to the peak, as an amplitude ratio.
    ratio: f32,
    /// Output samples the signal must stay quiet for.
    window: usize,
    peak: f32,
    /// Number of consecutive quiet samples at the end of the output so far.
    quiet: usize,
    /// Whether a non-finite sample was seen.
    pub broken: bool,
}

impl TailDetector {
    pub(crate) fn new(threshold_db: f64, window: usize) -> Self {
        TailDetector {
            ratio: 10f64.powf(threshold_db / 20.0) as f32,
            window,
            peak: 0.0,
            quiet: 0,
            broken: false,
        }
    }

    /// Account for the output samples from index `from` on.
    pub(crate) fn update(&mut self, outputs: &[Vec<f32>], from: usize) {
        let len = outputs.first().map_or(0, Vec::len);
        for m in from..len {
            let mut level = 0.0f32;
            for output in outputs {
                let x = output[m].abs();
                if !x.is_finite() {
                    self.broken = true;
                }
                level = level.max(x);
            }
            if level > self.peak {
                self.peak = level;
            }
            if level > self.ratio * self.peak {
                self.quiet = 0;
            } else {
                self.quiet += 1;
            }
        }
    }

    /// Whether the output has been quiet for the whole window.
    pub(crate) fn is_quiet(&self) -> bool {
        self.quiet >= self.window
    }

    /// Largest absolute output sample so far.
    #[cfg(test)]
    pub(crate) fn peak(&self) -> f32 {
        self.peak
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{Matrix, SourceDescriptor};

    /// Magnitude of the frequency response of `taps` at `f` cycles per sample.
    fn response(taps: &[f64], f: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (k, t) in taps.iter().enumerate() {
            let phase = 2.0 * PI * f * k as f64;
            re += t * phase.cos();
            im -= t * phase.sin();
        }
        re.hypot(im)
    }

    #[test]
    fn decimation_filter_is_flat_then_dead() {
        for factor in [2usize, 3, 4, 8] {
            let taps = decimation_taps(factor, 0.9, 120.0);
            assert_eq!(taps.len() % 2, 1);
            let nyquist = 0.5 / factor as f64;
            for i in 0..=200 {
                let f = 0.9 * nyquist * i as f64 / 200.0;
                let db = 20.0 * response(&taps, f).log10();
                assert!(db.abs() < 1e-4, "factor {factor}: {db} dB at {f}");
            }
            for i in 0..=400 {
                let f = nyquist + (0.5 - nyquist) * i as f64 / 400.0;
                let db = 20.0 * response(&taps, f).log10();
                assert!(db < -115.0, "factor {factor}: {db} dB at {f}");
            }
        }
        assert_eq!(decimation_taps(1, 0.9, 120.0), vec![1.0]);
    }

    #[test]
    fn decimator_is_delay_free_and_block_independent() {
        let factor = 2;
        let taps = decimation_taps(factor, 0.9, 120.0);
        let n = 4000;
        // A slow sine passes unchanged; sample m of the output is sample 2m
        // of the input.
        let input: Vec<f32> = (0..n).map(|i| (0.01 * i as f32).sin()).collect();
        let run = |block: usize| {
            let mut dec = Decimator::new(1, factor, taps.clone());
            let mut out = vec![Vec::new()];
            for chunk in input.chunks(block) {
                dec.push(chunk.len(), chunk, &mut out);
            }
            assert_eq!(dec.produced(), out[0].len());
            out.remove(0)
        };
        let a = run(256);
        let b = run(7);
        assert_eq!(a, b);
        assert_eq!(a.len(), (n - taps.len() / 2 - 1) / factor + 1);
        for (m, &y) in a.iter().enumerate().skip(taps.len()) {
            assert!((y - input[m * factor]).abs() < 2e-6, "sample {m}");
        }
    }

    #[test]
    fn decimator_passes_samples_through_at_factor_one() {
        let mut dec = Decimator::new(2, 1, decimation_taps(1, 0.9, 120.0));
        let mut out = vec![Vec::new(), Vec::new()];
        // Time-major block of two sources.
        let block = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        assert_eq!(dec.push(3, &block, &mut out), 3);
        assert_eq!(out[0], vec![1.0, 2.0, 3.0]);
        assert_eq!(out[1], vec![10.0, 20.0, 30.0]);
    }

    #[test]
    fn mixer_applies_both_weight_matrices() {
        let n_modes = 37;
        let n_sources = 3;
        let source = SourceDescriptor {
            panel: 0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
        };
        let mut radiation = RadiationModel {
            sources: vec![source; n_sources],
            accel_weights: Matrix::zeros(n_sources, n_modes),
            velocity_weights: Matrix::zeros(n_sources, n_modes),
        };
        for s in 0..n_sources {
            for m in 0..n_modes {
                radiation
                    .accel_weights
                    .set(s, m, ((s * 7 + m * 3) % 11) as f64 - 5.0);
                radiation
                    .velocity_weights
                    .set(s, m, ((s * 5 + m) % 7) as f64 - 3.0);
            }
        }
        let mut mixer = Mixer::new(&radiation, n_modes, 16);
        let steps = 11; // not a multiple of the tile size
        let acc = |t: usize, m: usize| ((t * 13 + m * 5) % 17) as f64 - 8.0;
        let vel = |t: usize, m: usize| ((t * 3 + m * 11) % 13) as f64 - 6.0;
        for t in 0..steps {
            let a: Vec<f64> = (0..n_modes).map(|m| acc(t, m)).collect();
            let v: Vec<f64> = (0..n_modes).map(|m| vel(t, m)).collect();
            mixer.push(&a, &v);
        }
        let (count, mixed) = mixer.mix();
        assert_eq!(count, steps);
        for t in 0..steps {
            for s in 0..n_sources {
                let want: f64 = (0..n_modes)
                    .map(|m| {
                        radiation.accel_weights.get(s, m) * acc(t, m)
                            + radiation.velocity_weights.get(s, m) * vel(t, m)
                    })
                    .sum();
                assert_eq!(
                    mixed[t * n_sources + s] as f64,
                    want,
                    "step {t}, source {s}"
                );
            }
        }
    }

    #[test]
    fn tail_detector_waits_for_a_full_quiet_window() {
        let mut tail = TailDetector::new(-40.0, 5);
        let mut out = vec![vec![1.0f32, 0.5, 0.2, 0.001, 0.001, 0.001]];
        tail.update(&out, 0);
        assert_eq!(tail.peak(), 1.0);
        assert!(!tail.is_quiet());
        out[0].extend([0.02, 0.001, 0.001, 0.001, 0.001]);
        tail.update(&out, 6);
        assert!(!tail.is_quiet(), "the loud sample restarts the window");
        out[0].push(0.0);
        tail.update(&out, 11);
        assert!(tail.is_quiet());
        out[0].push(f32::NAN);
        tail.update(&out, 12);
        assert!(tail.broken);
    }
}
