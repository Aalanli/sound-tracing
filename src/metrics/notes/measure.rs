//! Measuring the planned partials of every note in one signal.

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;
use realfft::RealToComplex;
use realfft::num_complex::Complex;

use super::NotesConfig;
use super::plan::{NotePlan, PlannedNote, STRETCH_CENTS};
use crate::metrics::align::{alignment_envelope, best_lag};
use crate::metrics::score::partial_hz;
use crate::metrics::spectral::{next_pow2, plan_fft, samples};
use crate::metrics::stats::{amplitude_db, fit_line_unweighted, power_db};

/// Zero-padding factor of the frequency analysis. With four times padding
/// the parabolic peak interpolation is exact to a small fraction of a cent.
const FREQUENCY_PADDING: usize = 4;
/// Zero-padding factor of the level frames.
const LEVEL_PADDING: usize = 2;
/// Search range for a partial once the string's parameters are being
/// tracked, cents.
const PARTIAL_SEARCH_CENTS: f64 = 20.0;
/// Partials whose frequency misses the fitted stiff-string law by more than
/// this are taken for misdetections and dropped, cents.
const OUTLIER_CENTS: f64 = 10.0;
/// An inharmonicity is only reported when a typical one would move the
/// measured partials by at least this much relative to each other, cents.
const MIN_STRETCH_CENTS: f64 = 5.0;
/// Fitted inharmonicity above this is not physical for a piano string.
const MAX_INHARMONICITY: f64 = 0.1;
/// Assumed error of a frequency measurement as a fraction of the inverse
/// window length. It sets how strongly the typical inharmonicity is held on
/// to while only a few low partials have been found.
const FREQUENCY_ERROR_FRACTION: f64 = 0.03;
/// Nothing below this level is used, dB re full scale.
const ABSOLUTE_FLOOR_DB: f64 = -110.0;
/// The spectrum this close to a peak belongs to the peak, not to the noise
/// floor, in inverse window lengths.
const NOISE_EXCLUDE: f64 = 2.5;
/// Width of spectrum from which a noise floor is estimated, in inverse
/// window lengths (independent values of the spectrum).
const NOISE_CELLS: f64 = 12.0;
/// A decay fit needs at least this many frames ...
const MIN_DECAY_FRAMES: usize = 4;
/// ... spanning at least this long, seconds.
const MIN_DECAY_SPAN_S: f64 = 0.1;
/// A decay is followed until the partial is this close to its noise floor, dB ...
const DECAY_FLOOR_MARGIN_DB: f64 = 10.0;
/// ... or has fallen this far, dB.
const DECAY_RANGE_DB: f64 = 50.0;
/// The onset envelope's log compression makes its peaks lead the onsets by
/// about this fraction of the analysis window.
const ONSET_LEAD_FRACTION: f64 = 0.25;

/// One partial of one note as found in a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialMeasurement {
    /// Partial number, from 1.
    pub n: usize,
    /// Measured frequency, Hz.
    pub frequency_hz: f64,
    /// Level shortly after the onset, dB re a full-scale sine.
    pub level_db: f64,
    /// Height above the surrounding spectrum, dB.
    pub snr_db: f64,
    /// Decay rate while the note is held, dB per second (positive: decaying).
    pub decay_db_per_s: Option<f64>,
}

/// What was measured for one note in one signal. Fields are `None` when the
/// note did not allow the measurement.
#[derive(Clone, Debug, PartialEq)]
pub struct NoteMeasurement {
    /// MIDI key number.
    pub key: u8,
    /// MIDI velocity.
    pub velocity: u8,
    /// Onset time according to the MIDI, seconds.
    pub start_s: f64,
    /// The partials that are free of interference and clear of the noise.
    pub partials: Vec<PartialMeasurement>,
    /// Partials that are free of interference but were not found: their
    /// number and the level of the spectrum where they were expected, dB re
    /// full scale. The partial is no stronger than that.
    pub undetected: Vec<(usize, f64)>,
    /// Fitted `f₀` of the stiff-string law `fₙ = n·f₀·√(1 + B·n²)`, Hz.
    pub fundamental_hz: Option<f64>,
    /// Fitted inharmonicity coefficient `B`.
    pub inharmonicity: Option<f64>,
    /// Deviation of the first partial from equal temperament, cents.
    pub tuning_cents: Option<f64>,
    /// Time for the envelope to rise from 10 % to 90 % of its peak, milliseconds.
    pub attack_ms: Option<f64>,
    /// Power-weighted mean frequency of the partials shortly after the
    /// onset, in units of the key's nominal frequency.
    pub centroid: Option<f64>,
    /// Total level of the partials shortly after the onset, dB re full scale.
    pub level_db: Option<f64>,
}

impl NoteMeasurement {
    fn empty(note: &PlannedNote) -> Self {
        NoteMeasurement {
            key: note.key,
            velocity: note.velocity,
            start_s: note.start_s,
            partials: Vec::new(),
            undetected: Vec::new(),
            fundamental_hz: None,
            inharmonicity: None,
            tuning_cents: None,
            attack_ms: None,
            centroid: None,
            level_db: None,
        }
    }
}

/// FFT plans by length, shared between threads.
struct FftBank {
    plans: HashMap<usize, Arc<dyn RealToComplex<f64>>>,
}

impl FftBank {
    fn new(sizes: impl IntoIterator<Item = usize>) -> Self {
        let mut plans = HashMap::new();
        for size in sizes {
            plans.entry(size).or_insert_with(|| plan_fft(size));
        }
        FftBank { plans }
    }
}

/// Input, output and scratch buffers of one FFT length.
type FftBuffers = (Vec<f64>, Vec<Complex<f64>>, Vec<Complex<f64>>);

/// Buffers of one worker thread.
#[derive(Default)]
struct Workspace {
    buffers: HashMap<usize, FftBuffers>,
    amplitude: Vec<f64>,
    sorted: Vec<f64>,
}

impl Workspace {
    /// Amplitude spectrum of `x[start..start + len]` under a Hann window,
    /// zero-padded to `n_fft`, into `self.amplitude`. A steady sine of
    /// amplitude A peaks at A.
    fn spectrum(&mut self, bank: &FftBank, x: &[f64], start: usize, len: usize, n_fft: usize) {
        let fft = &bank.plans[&n_fft];
        let (input, output, scratch) = self.buffers.entry(n_fft).or_insert_with(|| {
            (
                fft.make_input_vec(),
                fft.make_output_vec(),
                fft.make_scratch_vec(),
            )
        });
        // Hann window by rotating a unit vector, which avoids a cosine per sample.
        let (sin_step, cos_step) = (2.0 * std::f64::consts::PI / len as f64).sin_cos();
        let (mut c, mut s) = (1.0f64, 0.0f64);
        for (slot, &sample) in input.iter_mut().zip(&x[start..start + len]) {
            *slot = (0.5 - 0.5 * c) * sample;
            (c, s) = (c * cos_step - s * sin_step, s * cos_step + c * sin_step);
        }
        input[len..].fill(0.0);
        fft.process_with_scratch(input, output, scratch)
            .expect("buffers come from the plan");
        // The window sums to len / 2 and a sine splits between two bins.
        let scale = 4.0 / len as f64;
        self.amplitude.clear();
        self.amplitude
            .extend(output.iter().map(|c| c.norm() * scale));
    }
}

struct Peak {
    hz: f64,
    amplitude: f64,
}

/// The highest peak of `spectrum` within `half_width_hz` of `centre_hz`,
/// interpolated with a parabola through the logarithms of three bins. `None`
/// when the maximum sits on the edge of the range without being a peak.
fn find_peak(spectrum: &[f64], bin_hz: f64, centre_hz: f64, half_width_hz: f64) -> Option<Peak> {
    if spectrum.len() < 3 {
        return None;
    }
    let low = (((centre_hz - half_width_hz) / bin_hz).ceil().max(1.0)) as usize;
    let high = (((centre_hz + half_width_hz) / bin_hz).floor() as usize).min(spectrum.len() - 2);
    if low > high {
        return None;
    }
    let k = (low..=high).max_by(|&a, &b| spectrum[a].total_cmp(&spectrum[b]))?;
    if spectrum[k] <= 0.0 || spectrum[k] < spectrum[k - 1] || spectrum[k] < spectrum[k + 1] {
        return None;
    }
    let ln = |v: f64| v.max(1e-300).ln();
    let (left, mid, right) = (ln(spectrum[k - 1]), ln(spectrum[k]), ln(spectrum[k + 1]));
    let curvature = left - 2.0 * mid + right;
    let delta = if curvature < 0.0 {
        (0.5 * (left - right) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(Peak {
        hz: (k as f64 + delta) * bin_hz,
        amplitude: (mid - 0.25 * (left - right) * delta).exp(),
    })
}

/// Amplitude of `spectrum` at an exact frequency, from a parabola through
/// the logarithms of the three nearest bins.
fn level_at(spectrum: &[f64], bin_hz: f64, hz: f64) -> f64 {
    if spectrum.len() < 3 {
        return 0.0;
    }
    let position = hz / bin_hz;
    let k = (position.round() as usize).clamp(1, spectrum.len() - 2);
    let delta = (position - k as f64).clamp(-1.0, 1.0);
    let ln = |v: f64| v.max(1e-300).ln();
    let (left, mid, right) = (ln(spectrum[k - 1]), ln(spectrum[k]), ln(spectrum[k + 1]));
    (mid + 0.5 * (right - left) * delta + 0.5 * (left - 2.0 * mid + right) * delta * delta).exp()
}

/// Median amplitude of the spectrum around a partial, leaving out the
/// partial itself and its neighbours of the same note: the level a partial
/// has to stand clear of.
///
/// `neighbours` are the frequencies of the note's partials near `peak_hz`
/// (including it), `spacing_hz` their distance. The band is half a spacing
/// to either side where that holds enough spectrum for a stable median; for
/// low notes, whose partials leave little room between them, it grows to
/// span several gaps.
fn noise_floor(
    spectrum: &[f64],
    sorted: &mut Vec<f64>,
    bin_hz: f64,
    peak_hz: f64,
    neighbours: &[f64],
    spacing_hz: f64,
    window_s: f64,
) -> f64 {
    let exclude = NOISE_EXCLUDE / window_s;
    let wanted = NOISE_CELLS / window_s;
    let clear_per_gap = (spacing_hz - 2.0 * exclude).max(0.05 * spacing_hz);
    let half = 0.5 * spacing_hz * (wanted / clear_per_gap).clamp(1.0, 8.0);
    let low = (((peak_hz - half) / bin_hz).ceil().max(1.0)) as usize;
    let high = (((peak_hz + half) / bin_hz).floor() as usize).min(spectrum.len() - 1);
    sorted.clear();
    let mut smallest = f64::INFINITY;
    for (k, &value) in spectrum.iter().enumerate().take(high + 1).skip(low) {
        let hz = k as f64 * bin_hz;
        smallest = smallest.min(value);
        if neighbours
            .iter()
            .all(|&partial| (hz - partial).abs() > exclude)
        {
            sorted.push(value);
        }
    }
    if sorted.len() < 3 {
        // Nothing but partials in reach; the lowest point between them is
        // the best estimate left.
        return smallest.max(1e-300);
    }
    let mid = sorted.len() / 2;
    let (_, median, _) = sorted.select_nth_unstable_by(mid, f64::total_cmp);
    median.max(1e-300)
}

/// Frequencies of the partials of a string around partial `n`, moved so
/// that partial `n` sits at `actual_hz`.
fn neighbours(fit: &StringFit, n: usize, actual_hz: f64) -> Vec<f64> {
    const REACH: usize = 5;
    let shift = actual_hz - partial_hz(fit.f0, fit.b, n);
    (n.saturating_sub(REACH).max(1)..=n + REACH)
        .map(|m| partial_hz(fit.f0, fit.b, m) + shift)
        .collect()
}

#[derive(Clone, Copy)]
struct Found {
    n: usize,
    hz: f64,
}

#[derive(Clone, Copy)]
struct StringFit {
    f0: f64,
    b: f64,
}

/// Least-squares fit of `(fₙ/n)² = f₀²·(1 + B·n²)`, which is linear in
/// `f₀²` and `f₀²·B`. A measurement error of constant size in Hz makes the
/// left side uncertain in proportion to `1/n`, hence the weights `n²`.
///
/// `prior` adds the typical inharmonicity as one more observation with the
/// given weight; `None` fits the measurements alone. The fitted `B` is
/// returned as it comes out, which may be slightly negative for a string
/// without inharmonicity.
fn fit_string(found: &[Found], nominal_hz: f64, prior: Option<(f64, f64)>) -> Option<StringFit> {
    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for f in found {
        let x = (f.n * f.n) as f64;
        let y = (f.hz / f.n as f64).powi(2);
        let w = x;
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }
    if let Some((prior_b, weight)) = prior {
        sxx += weight;
        sxy += weight * nominal_hz * nominal_hz * prior_b;
    }
    let determinant = sw * sxx - sx * sx;
    if sw <= 0.0 || determinant <= 1e-12 * sw * sxx {
        return None;
    }
    let a = (sy * sxx - sx * sxy) / determinant;
    let c = (sw * sxy - sx * sy) / determinant;
    (a > 0.0).then(|| StringFit {
        f0: a.sqrt(),
        b: c / a,
    })
}

/// The fundamental that fits the measurements best for a given `B`.
fn fit_fundamental(found: &[Found], b: f64) -> StringFit {
    let (mut sum, mut weight) = (0.0, 0.0);
    for f in found {
        let n = f.n as f64;
        sum += n * n * f.hz / (n * (1.0 + b * n * n).sqrt());
        weight += n * n;
    }
    StringFit {
        f0: sum / weight,
        b,
    }
}

/// The string parameters to predict the next partial with.
fn tracking_fit(found: &[Found], note: &PlannedNote, prior_weight: f64) -> StringFit {
    if found.is_empty() {
        return StringFit {
            f0: note.nominal_hz,
            b: note.prior_b,
        };
    }
    fit_string(found, note.nominal_hz, Some((note.prior_b, prior_weight)))
        .filter(|fit| (0.0..=MAX_INHARMONICITY).contains(&fit.b))
        // Otherwise keep the typical inharmonicity and fit the fundamental alone.
        .unwrap_or_else(|| fit_fundamental(found, note.prior_b))
}

/// A fit of the measurements alone, when they are able to determine the
/// inharmonicity: at least three partials, spread widely enough that a
/// typical inharmonicity would move them measurably relative to each other.
/// A string that shows no stretch at all then comes out with `B = 0`.
fn free_fit(found: &[Found], note: &PlannedNote) -> Option<StringFit> {
    if found.len() < 3 {
        return None;
    }
    let lowest = found.iter().map(|f| f.n).min()?;
    let highest = found.iter().map(|f| f.n).max()?;
    let span = (highest * highest) as f64 - (lowest * lowest) as f64;
    if STRETCH_CENTS * note.prior_b * span < MIN_STRETCH_CENTS {
        return None;
    }
    let fit = fit_string(found, note.nominal_hz, None)?;
    if fit.b > MAX_INHARMONICITY {
        None
    } else if fit.b < 0.0 {
        Some(fit_fundamental(found, 0.0))
    } else {
        Some(fit)
    }
}

fn cents(ratio: f64) -> f64 {
    1200.0 * ratio.log2()
}

/// How far around its predicted frequency a partial is searched, Hz.
fn search_half_width(
    note: &PlannedNote,
    fit: &StringFit,
    found: usize,
    n: usize,
    predicted_hz: f64,
    window_s: f64,
    config: &NotesConfig,
) -> f64 {
    // What the inharmonicity contributes to the uncertainty: all of its
    // effect while it is only assumed, a fraction once it is being fitted.
    let stretch = STRETCH_CENTS * fit.b * (n * n) as f64;
    let cents = match found {
        0 => config.tuning_search_cents + stretch,
        1 => PARTIAL_SEARCH_CENTS + stretch,
        _ => PARTIAL_SEARCH_CENTS + 0.3 * stretch,
    };
    let half = predicted_hz * (2f64.powf(cents.min(300.0) / 1200.0) - 1.0);
    // At least what the window resolves, and never as far as the next partial.
    half.max(1.0 / window_s).min(0.4 * note.nominal_hz)
}

/// Decay rate in dB/s from levels at regular intervals, following the
/// partial from its loudest early frame until it nears the noise floor.
fn fit_decay(levels: &[f64], hop_s: f64, floor_db: f64) -> Option<f64> {
    let head = levels.len().min(3);
    let start = (0..head).max_by(|&a, &b| levels[a].total_cmp(&levels[b]))?;
    let limit = (floor_db + DECAY_FLOOR_MARGIN_DB)
        .max(levels[start] - DECAY_RANGE_DB)
        .max(ABSOLUTE_FLOOR_DB);
    let mut end = start;
    while end < levels.len() && levels[end] > limit {
        end += 1;
    }
    let count = end - start;
    if count < MIN_DECAY_FRAMES || (count - 1) as f64 * hop_s < MIN_DECAY_SPAN_S {
        return None;
    }
    let line = fit_line_unweighted((start..end).map(|m| (m as f64 * hop_s, levels[m])))?;
    Some(-line.slope)
}

/// Time for the level around an onset to rise from 10 % to 90 % of its peak
/// amplitude, in milliseconds. Sound that was already there before the
/// onset is subtracted as a pedestal.
fn attack_time_ms(x: &[f64], sample_rate: f64, onset_s: f64, nominal_hz: f64) -> Option<f64> {
    // The smoothing window has to cover the period of the note's low
    // partials, or the envelope follows the waveform.
    let window = samples((1.5 / nominal_hz).clamp(0.003, 0.012), sample_rate);
    let half = window / 2;
    let step = samples(0.00025, sample_rate);
    let begin = ((onset_s - 0.04) * sample_rate).round();
    let end = ((onset_s + 0.15) * sample_rate).round();
    if begin < half as f64 || end + window as f64 >= x.len() as f64 {
        return None;
    }
    let (begin, end) = (begin as usize, end as usize);
    // Running mean square around every grid point.
    let base = begin - half;
    let mut prefix = Vec::with_capacity(end + window - base + 1);
    let mut sum = 0.0;
    prefix.push(0.0);
    for &v in &x[base..end + window] {
        sum += v * v;
        prefix.push(sum);
    }
    let grid: Vec<usize> = (begin..=end).step_by(step).collect();
    let energy: Vec<f64> = grid
        .iter()
        .map(|&i| (prefix[i - half + window - base] - prefix[i - half - base]) / window as f64)
        .collect();
    let time = |index: usize| grid[index] as f64 / sample_rate;

    // Pedestal: windows that end at least 10 ms before the onset.
    let window_s = window as f64 / sample_rate;
    let before: Vec<f64> = (0..grid.len())
        .filter(|&i| time(i) + 0.5 * window_s <= onset_s - 0.01)
        .map(|i| energy[i])
        .collect();
    if before.is_empty() {
        return None;
    }
    let pedestal = before.iter().sum::<f64>() / before.len() as f64;
    let first = (0..grid.len()).find(|&i| time(i) >= onset_s - 0.01)?;
    let peak_index = (first..grid.len()).max_by(|&a, &b| energy[a].total_cmp(&energy[b]))?;
    let peak = energy[peak_index];
    if peak <= 4.0 * pedestal || power_db(peak) < ABSOLUTE_FLOOR_DB + 20.0 {
        return None;
    }
    let amplitude = |i: usize| (energy[i] - pedestal).max(0.0).sqrt();
    let top = (peak - pedestal).sqrt();
    // First crossing of 90 %, then the last point below 10 % before it.
    let above = (first.max(1)..=peak_index).find(|&i| amplitude(i) >= 0.9 * top)?;
    let below = (0..above).rev().find(|&i| amplitude(i) < 0.1 * top)?;
    let crossing = |i: usize, level: f64| {
        // Linear interpolation between grid points i and i + 1.
        let (a, b) = (amplitude(i), amplitude(i + 1));
        let fraction = if b > a {
            ((level - a) / (b - a)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        time(i) + fraction * (time(i + 1) - time(i))
    };
    let t10 = crossing(below, 0.1 * top);
    let t90 = crossing(above - 1, 0.9 * top);
    Some((1000.0 * (t90 - t10)).max(0.0))
}

fn measure_note(
    x: &[f64],
    sample_rate: f64,
    note: &PlannedNote,
    offset_s: f64,
    config: &NotesConfig,
    bank: &FftBank,
    ws: &mut Workspace,
) -> NoteMeasurement {
    let mut out = NoteMeasurement::empty(note);
    if !note.analysable {
        return out;
    }
    let onset_s = note.start_s + offset_s;
    if note.isolated_onset {
        out.attack_ms = attack_time_ms(x, sample_rate, onset_s, note.nominal_hz);
    }
    let first = ((onset_s + config.onset_skip_s) * sample_rate).round();
    if first < 0.0 {
        return out;
    }
    let first = first as usize;

    // Frequencies, from one long window. The partials are searched from the
    // lowest up, and the string parameters are refitted after each find so
    // that the next one is looked for in the right place.
    let mut found: Vec<Found> = Vec::new();
    let mut fit = tracking_fit(&found, note, 0.0);
    let frequency_len = samples(note.frequency_window_s, sample_rate);
    if note.frequency_window_s > 0.0 && first + frequency_len <= x.len() {
        let n_fft = next_pow2(FREQUENCY_PADDING * frequency_len);
        let bin_hz = sample_rate / n_fft as f64;
        let window_s = frequency_len as f64 / sample_rate;
        ws.spectrum(bank, x, first, frequency_len, n_fft);
        let frequency_error = FREQUENCY_ERROR_FRACTION / window_s;
        let prior_weight = (2.0 * frequency_error / (note.nominal_hz * note.prior_b)).powi(2);
        for partial in note.partials.iter().filter(|p| p.frequency_clean) {
            let predicted = partial_hz(fit.f0, fit.b, partial.n);
            let half = search_half_width(
                note,
                &fit,
                found.len(),
                partial.n,
                predicted,
                window_s,
                config,
            );
            let Some(peak) = find_peak(&ws.amplitude, bin_hz, predicted, half) else {
                continue;
            };
            let floor = noise_floor(
                &ws.amplitude,
                &mut ws.sorted,
                bin_hz,
                peak.hz,
                &neighbours(&fit, partial.n, peak.hz),
                note.nominal_hz,
                window_s,
            );
            if amplitude_db(peak.amplitude / floor) < config.min_snr_db
                || amplitude_db(peak.amplitude) < ABSOLUTE_FLOOR_DB
            {
                continue;
            }
            found.push(Found {
                n: partial.n,
                hz: peak.hz,
            });
            fit = tracking_fit(&found, note, prior_weight);
        }
        // Drop partials that do not follow the stiff-string law.
        let mut free = free_fit(&found, note);
        for _ in 0..3 {
            let reference = free.unwrap_or(fit);
            let worst = found
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    (
                        i,
                        cents(f.hz / partial_hz(reference.f0, reference.b, f.n)).abs(),
                    )
                })
                .max_by(|a, b| a.1.total_cmp(&b.1));
            match worst {
                Some((index, error)) if error > OUTLIER_CENTS && found.len() > 3 => {
                    found.remove(index);
                    fit = tracking_fit(&found, note, prior_weight);
                    free = free_fit(&found, note);
                }
                _ => break,
            }
        }
        if let Some(free) = free {
            fit = free;
            out.inharmonicity = Some(free.b);
        }
        if !found.is_empty() {
            out.fundamental_hz = Some(fit.f0);
            let lowest = found[0];
            out.tuning_cents = if lowest.n == 1 {
                Some(cents(lowest.hz / note.nominal_hz))
            } else if out.inharmonicity.is_some()
                || STRETCH_CENTS * fit.b * (lowest.n * lowest.n) as f64 <= MIN_STRETCH_CENTS
            {
                // The first partial is hidden; extrapolate to it where the
                // inharmonicity is known or does not matter.
                Some(cents(fit.f0 * (1.0 + fit.b).sqrt() / note.nominal_hz))
            } else {
                None
            };
        }
    }

    // Levels, in frames short enough to follow the decay.
    let frame_len = samples(note.frame_s, sample_rate);
    if first + frame_len > x.len() {
        return out;
    }
    let n_fft = next_pow2(LEVEL_PADDING * frame_len);
    let bin_hz = sample_rate / n_fft as f64;
    let frame_s = frame_len as f64 / sample_rate;
    let hop = (frame_len / 2).max(1);
    let hop_s = hop as f64 / sample_rate;
    let decay_end_s =
        (note.hold_end_s + offset_s).min(onset_s + config.onset_skip_s + config.decay_window_s);
    let decay_end = ((decay_end_s.max(0.0) * sample_rate) as usize).min(x.len());
    let frames = 1 + decay_end.saturating_sub(first + frame_len) / hop;

    struct Track {
        n: usize,
        hz: f64,
        snr_db: f64,
        floor_db: f64,
        clean_until_s: f64,
        levels: Vec<f64>,
        usable: bool,
    }
    ws.spectrum(bank, x, first, frame_len, n_fft);
    let mut tracks: Vec<Track> = Vec::new();
    let searched = note.frequency_window_s > 0.0 && first + frequency_len <= x.len();
    for partial in note.partials.iter().filter(|p| p.level_clean) {
        let (hz, amplitude) = match found.iter().find(|f| f.n == partial.n) {
            Some(f) => (f.hz, level_at(&ws.amplitude, bin_hz, f.hz)),
            // The long window had a clear view of this partial and did not
            // find it; a short frame will not do better.
            None if searched && partial.frequency_clean => {
                let predicted = partial_hz(fit.f0, fit.b, partial.n);
                let level = amplitude_db(level_at(&ws.amplitude, bin_hz, predicted));
                out.undetected.push((partial.n, level));
                continue;
            }
            None => {
                let predicted = partial_hz(fit.f0, fit.b, partial.n);
                let half = search_half_width(
                    note,
                    &fit,
                    found.len(),
                    partial.n,
                    predicted,
                    frame_s,
                    config,
                );
                match find_peak(&ws.amplitude, bin_hz, predicted, half) {
                    Some(peak) => (peak.hz, peak.amplitude),
                    None => (predicted, level_at(&ws.amplitude, bin_hz, predicted)),
                }
            }
        };
        let floor = noise_floor(
            &ws.amplitude,
            &mut ws.sorted,
            bin_hz,
            hz,
            &neighbours(&fit, partial.n, hz),
            note.nominal_hz,
            frame_s,
        );
        tracks.push(Track {
            n: partial.n,
            hz,
            snr_db: amplitude_db(amplitude / floor),
            floor_db: amplitude_db(floor),
            clean_until_s: partial.clean_until_s + offset_s,
            levels: vec![amplitude_db(amplitude)],
            usable: false,
        });
    }
    let clear =
        |track: &Track| track.snr_db >= config.min_snr_db && track.levels[0] >= ABSOLUTE_FLOOR_DB;
    let strongest = tracks
        .iter()
        .filter(|t| clear(t))
        .map(|t| t.levels[0])
        .fold(f64::NEG_INFINITY, f64::max);
    for track in &mut tracks {
        track.usable = clear(track) && track.levels[0] >= strongest - config.partial_range_db;
        if !track.usable {
            out.undetected.push((track.n, track.levels[0]));
        }
    }
    out.undetected.sort_by_key(|&(n, _)| n);
    if !tracks.iter().any(|t| t.usable) {
        return out;
    }

    for frame in 1..frames {
        let start = first + frame * hop;
        let end_s = (start + frame_len) as f64 / sample_rate;
        // A partial is followed for as long as its frames end before the
        // first interfering note begins.
        if !tracks
            .iter()
            .any(|t| t.usable && t.levels.len() == frame && end_s <= t.clean_until_s)
        {
            break;
        }
        ws.spectrum(bank, x, start, frame_len, n_fft);
        for track in &mut tracks {
            if track.usable && track.levels.len() == frame && end_s <= track.clean_until_s {
                track
                    .levels
                    .push(amplitude_db(level_at(&ws.amplitude, bin_hz, track.hz)));
            }
        }
    }

    out.partials = tracks
        .iter()
        .filter(|t| t.usable)
        .map(|t| PartialMeasurement {
            n: t.n,
            frequency_hz: t.hz,
            level_db: t.levels[0],
            snr_db: t.snr_db,
            decay_db_per_s: fit_decay(&t.levels, hop_s, t.floor_db),
        })
        .collect();

    // Brightness and level from the partials that could be followed. A
    // centroid over a small part of the spectrum would mean little, so at
    // least half of the first eight partials must be free of interference.
    let needed = note.partials.len().min(8).div_ceil(2).max(2);
    if tracks.len() >= needed {
        let (mut weighted, mut total) = (0.0, 0.0);
        for track in tracks.iter().filter(|t| t.usable) {
            let power = 10f64.powf(track.levels[0] / 10.0);
            weighted += track.hz / note.nominal_hz * power;
            total += power;
        }
        if total > 0.0 {
            out.centroid = Some(weighted / total);
            out.level_db = Some(power_db(total));
        }
    }
    out
}

/// Measure every planned note in the signal `x`.
///
/// `offset_s` is added to the MIDI times to get times in the signal (see
/// [`estimate_midi_offset`]). The result has one entry per planned note, in
/// the same order.
pub fn measure_notes(
    x: &[f64],
    sample_rate: f64,
    plan: &NotePlan,
    offset_s: f64,
    config: &NotesConfig,
) -> Vec<NoteMeasurement> {
    let mut sizes = Vec::new();
    for note in plan.notes.iter().filter(|n| n.analysable) {
        if note.frequency_window_s > 0.0 {
            let len = samples(note.frequency_window_s, sample_rate);
            sizes.push(next_pow2(FREQUENCY_PADDING * len));
        }
        sizes.push(next_pow2(
            LEVEL_PADDING * samples(note.frame_s, sample_rate),
        ));
    }
    sizes.sort_unstable();
    sizes.dedup();
    let bank = FftBank::new(sizes);
    plan.notes
        .par_iter()
        .map_init(Workspace::default, |ws, note| {
            measure_note(x, sample_rate, note, offset_s, config, &bank, ws)
        })
        .collect()
}

/// Time by which the note onsets in the signal lag the MIDI, in seconds.
///
/// A train of pulses at the MIDI onsets is cross-correlated with the onset
/// strength of the signal, within `config.midi_search_s`. Recordings lag
/// their MIDI by the travel time of the sound to the microphones, plus
/// whatever the alignment of the dataset left over. Zero when the search is
/// switched off or nothing correlates.
pub fn estimate_midi_offset(
    x: &[f64],
    sample_rate: f64,
    plan: &NotePlan,
    config: &NotesConfig,
) -> f64 {
    if config.midi_search_s <= 0.0 || plan.notes.is_empty() {
        return 0.0;
    }
    let envelope = alignment_envelope(x, sample_rate);
    let hop_s = envelope.hop_s;
    let mut train = vec![0.0; envelope.values.len()];
    // Each onset as a short triangle, about as wide as an attack.
    const HALF_WIDTH: isize = 3;
    for note in &plan.notes {
        let centre = (note.start_s / hop_s).round() as isize;
        for d in -HALF_WIDTH..=HALF_WIDTH {
            let index = centre + d;
            if index >= 0 && (index as usize) < train.len() {
                let shape = 1.0 - d.abs() as f64 / (HALF_WIDTH + 1) as f64;
                train[index as usize] += shape * note.velocity as f64 / 127.0;
            }
        }
    }
    let max_lag = (config.midi_search_s / hop_s).round() as usize;
    match best_lag(&train, &envelope.values, max_lag) {
        Some((lag, correlation)) if correlation > 0.05 => (lag * hop_s
            + ONSET_LEAD_FRACTION * envelope.window_s)
            .clamp(-config.midi_search_s, config.midi_search_s),
        _ => 0.0,
    }
}
