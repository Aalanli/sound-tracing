//! Convolution of the source signals with the room's impulse responses.
//!
//! The pressure at a microphone is `Σ_s signal_s ∗ h_s`. The signals are cut
//! into blocks; a block of every source is transformed once, multiplied by
//! the spectra of the impulse responses and summed over the sources in the
//! frequency domain, so that each block costs one forward transform per
//! source and one inverse transform per microphone. Blocks are independent
//! and run in parallel; their overlapping tails are added in order.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::error::{Error, Result};
use crate::stage::{InstrumentOutput, RoomResponse};

/// See [`super::apply`].
pub(crate) fn convolve(
    response: &RoomResponse,
    output: &InstrumentOutput,
) -> Result<Vec<Vec<f32>>> {
    if response.sample_rate != output.sample_rate {
        return Err(Error::Simulation(format!(
            "room: the impulse responses are sampled at {} Hz but the source signals at {} Hz",
            response.sample_rate, output.sample_rate
        )));
    }
    let sources = output.signals.len();
    if output.sources.len() != sources {
        return Err(Error::Simulation(format!(
            "room: {} source signals for {} sources",
            sources,
            output.sources.len()
        )));
    }
    for (m, responses) in response.impulse_responses.iter().enumerate() {
        if responses.len() != sources {
            return Err(Error::Simulation(format!(
                "room: microphone {m} has impulse responses for {} sources, \
                 but the instrument has {sources}",
                responses.len()
            )));
        }
    }
    let signal_len = output.signals.first().map_or(0, Vec::len);
    if output
        .signals
        .iter()
        .any(|signal| signal.len() != signal_len)
    {
        return Err(Error::Simulation(
            "room: the source signals differ in length".into(),
        ));
    }

    let microphones = response.impulse_responses.len();
    let response_len = response
        .impulse_responses
        .iter()
        .flatten()
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    if signal_len == 0 || response_len == 0 {
        return Ok(vec![Vec::new(); microphones]);
    }
    let out_len = signal_len + response_len - 1;

    // A block of `hop` signal samples convolved with a response of
    // `response_len` samples fills `fft_len` samples exactly. Twice the
    // response length keeps the hop above half the transform; a signal that
    // fits into a shorter transform gets one block.
    let fft_len = (2 * response_len)
        .next_power_of_two()
        .min(out_len.next_power_of_two())
        .max(2);
    let hop = fft_len - response_len + 1;
    let blocks = signal_len.div_ceil(hop);

    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(fft_len);
    let inverse = planner.plan_fft_inverse(fft_len);
    let spectrum_len = fft_len / 2 + 1;

    // Spectra of the impulse responses, `[microphone · sources + source]`;
    // `None` for a response that is zero throughout. They are the bulk of the
    // memory in use and are kept in single precision, the precision of the
    // responses themselves.
    let pairs: Vec<(usize, usize)> = (0..microphones)
        .flat_map(|m| (0..sources).map(move |s| (m, s)))
        .collect();
    let spectra: Vec<Option<Vec<Complex<f32>>>> = pairs
        .par_iter()
        .map(|&(m, s)| {
            let ir = &response.impulse_responses[m][s];
            if ir.iter().all(|&x| x == 0.0) {
                return None;
            }
            let mut time = vec![0.0; fft_len];
            for (slot, &x) in time.iter_mut().zip(ir) {
                *slot = x as f64;
            }
            let mut spectrum = vec![Complex::new(0.0, 0.0); spectrum_len];
            forward
                .process(&mut time, &mut spectrum)
                .expect("buffers have the planned length");
            Some(
                spectrum
                    .iter()
                    .map(|x| Complex::new(x.re as f32, x.im as f32))
                    .collect(),
            )
        })
        .collect();

    let scale = 1.0 / fft_len as f64;
    let process_block = |block: usize| -> Vec<Vec<f32>> {
        let start = block * hop;
        let end = (start + hop).min(signal_len);
        let mut time = vec![0.0; fft_len];
        let mut spectrum = vec![Complex::new(0.0, 0.0); spectrum_len];
        let mut sums = vec![vec![Complex::new(0.0, 0.0); spectrum_len]; microphones];
        for (s, signal) in output.signals.iter().enumerate() {
            let piece = &signal[start..end];
            if piece.iter().all(|&x| x == 0.0) {
                continue;
            }
            time.fill(0.0);
            for (slot, &x) in time.iter_mut().zip(piece) {
                *slot = x as f64;
            }
            forward
                .process(&mut time, &mut spectrum)
                .expect("buffers have the planned length");
            for (m, sum) in sums.iter_mut().enumerate() {
                if let Some(ir_spectrum) = &spectra[m * sources + s] {
                    for ((acc, x), h) in sum.iter_mut().zip(&spectrum).zip(ir_spectrum) {
                        *acc += x * Complex::new(h.re as f64, h.im as f64);
                    }
                }
            }
        }
        let keep = fft_len.min(out_len - start);
        sums.iter_mut()
            .map(|sum| {
                // The product of two real signals' spectra is real at 0 Hz
                // and at the Nyquist frequency up to rounding.
                sum[0].im = 0.0;
                sum[spectrum_len - 1].im = 0.0;
                inverse
                    .process(sum, &mut time)
                    .expect("buffers have the planned length");
                time[..keep].iter().map(|&x| (x * scale) as f32).collect()
            })
            .collect()
    };

    let mut pressure = vec![vec![0.0f32; out_len]; microphones];
    // A bounded number of blocks is held at a time.
    let wave = rayon::current_num_threads().max(1);
    let indices: Vec<usize> = (0..blocks).collect();
    for group in indices.chunks(wave) {
        let results: Vec<Vec<Vec<f32>>> = group.par_iter().map(|&b| process_block(b)).collect();
        for (&block, result) in group.iter().zip(&results) {
            let start = block * hop;
            for (channel, piece) in pressure.iter_mut().zip(result) {
                for (out, x) in channel[start..].iter_mut().zip(piece) {
                    *out += x;
                }
            }
        }
    }
    Ok(pressure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::SourceDescriptor;

    fn source() -> SourceDescriptor {
        SourceDescriptor {
            panel: 0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
        }
    }

    /// Deterministic test signals without structure.
    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn direct(signal: &[f32], ir: &[f32], out: &mut [f64]) {
        for (i, &x) in signal.iter().enumerate() {
            for (j, &h) in ir.iter().enumerate() {
                out[i + j] += x as f64 * h as f64;
            }
        }
    }

    fn scene(
        microphones: usize,
        sources: usize,
        signal_len: usize,
        ir_len: usize,
    ) -> (RoomResponse, InstrumentOutput) {
        let response = RoomResponse {
            sample_rate: 48_000,
            impulse_responses: (0..microphones)
                .map(|m| {
                    (0..sources)
                        .map(|s| noise(ir_len, (100 + 10 * m + s) as u64))
                        .collect()
                })
                .collect(),
        };
        let output = InstrumentOutput {
            sample_rate: 48_000,
            sources: vec![source(); sources],
            signals: (0..sources)
                .map(|s| noise(signal_len, s as u64 + 1))
                .collect(),
        };
        (response, output)
    }

    fn worst_error(response: &RoomResponse, output: &InstrumentOutput, got: &[Vec<f32>]) -> f64 {
        let mut worst: f64 = 0.0;
        for (m, channel) in got.iter().enumerate() {
            let mut expected = vec![0.0; channel.len()];
            for (signal, ir) in output.signals.iter().zip(&response.impulse_responses[m]) {
                direct(signal, ir, &mut expected);
            }
            for (a, b) in channel.iter().zip(&expected) {
                worst = worst.max((*a as f64 - b).abs());
            }
        }
        worst
    }

    #[test]
    fn equals_direct_convolution_and_sums_the_sources() {
        // One block.
        let (response, output) = scene(2, 3, 50, 17);
        let got = convolve(&response, &output).unwrap();
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|channel| channel.len() == 50 + 17 - 1));
        let error = worst_error(&response, &output, &got);
        println!("convolution error, one block: {error:.2e}");
        assert!(error < 2e-5);

        // Many blocks: the signal is far longer than the response.
        let (response, output) = scene(2, 3, 3001, 40);
        let got = convolve(&response, &output).unwrap();
        assert!(got.iter().all(|channel| channel.len() == 3001 + 40 - 1));
        let error = worst_error(&response, &output, &got);
        println!("convolution error, many blocks: {error:.2e}");
        assert!(error < 2e-5);

        // A response longer than the signal.
        let (response, output) = scene(1, 2, 30, 500);
        let got = convolve(&response, &output).unwrap();
        assert_eq!(got[0].len(), 529);
        assert!(worst_error(&response, &output, &got) < 2e-5);
    }

    #[test]
    fn a_unit_pulse_returns_the_impulse_response() {
        let (response, mut output) = scene(2, 1, 64, 33);
        output.signals[0].fill(0.0);
        output.signals[0][5] = 1.0;
        let got = convolve(&response, &output).unwrap();
        for (channel, irs) in got.iter().zip(&response.impulse_responses) {
            for (n, x) in channel.iter().enumerate() {
                let expected = if (5..5 + 33).contains(&n) {
                    irs[0][n - 5]
                } else {
                    0.0
                };
                assert!((x - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn responses_of_different_lengths_are_accepted() {
        let (mut response, output) = scene(2, 2, 100, 20);
        response.impulse_responses[0][1].truncate(7);
        response.impulse_responses[1][0].clear();
        let got = convolve(&response, &output).unwrap();
        assert!(got.iter().all(|channel| channel.len() == 119));
        assert!(worst_error(&response, &output, &got) < 2e-5);
    }

    #[test]
    fn the_result_is_reproducible() {
        let (response, output) = scene(2, 4, 5000, 300);
        let a = convolve(&response, &output).unwrap();
        let b = convolve(&response, &output).unwrap();
        assert_eq!(a, b);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| convolve(&response, &output).unwrap());
        assert_eq!(a, single);
    }

    #[test]
    fn mismatches_are_errors() {
        let (response, output) = scene(2, 3, 50, 17);

        let mut other_rate = output.clone();
        other_rate.sample_rate = 44_100;
        assert!(convolve(&response, &other_rate).is_err());

        let mut fewer_signals = output.clone();
        fewer_signals.signals.pop();
        fewer_signals.sources.pop();
        assert!(convolve(&response, &fewer_signals).is_err());

        let mut fewer_descriptors = output.clone();
        fewer_descriptors.sources.pop();
        assert!(convolve(&response, &fewer_descriptors).is_err());

        let mut fewer_responses = response.clone();
        fewer_responses.impulse_responses[1].pop();
        assert!(convolve(&fewer_responses, &output).is_err());

        let mut ragged = output.clone();
        ragged.signals[1].pop();
        assert!(convolve(&response, &ragged).is_err());
    }

    #[test]
    fn empty_inputs_give_empty_channels() {
        let (response, mut output) = scene(2, 3, 50, 17);
        for signal in &mut output.signals {
            signal.clear();
        }
        let got = convolve(&response, &output).unwrap();
        assert_eq!(got, vec![Vec::<f32>::new(); 2]);

        let nothing = RoomResponse {
            sample_rate: 48_000,
            impulse_responses: Vec::new(),
        };
        assert!(convolve(&nothing, &output).unwrap().is_empty());
    }
}
