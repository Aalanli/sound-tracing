//! The coupled tuning checked against the solver: single notes are played
//! through `instrument::solver` and the modes of the sounding partial are
//! read off the motion of the bridge.

use std::f64::consts::PI;

use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use super::coupling::{KeyTuning, Outcome, lu_factor, lu_solve};
use super::scale::key_index;
use super::tuning::cents;
use super::{build_model, key_tunings};
use crate::config::Config;
use crate::curve::Curve;
use crate::curve::Envelope;
use crate::instrument::solver::Simulation;
use crate::stage::{ActionOutput, HammerStrike, PianoModel, Polarization};

/// One damped sinusoid found in a signal.
#[derive(Clone, Copy, Debug)]
pub(super) struct Component {
    /// Frequency, Hz.
    pub frequency: f64,
    /// Decay rate of the amplitude, 1/s.
    pub decay: f64,
    /// Half the peak amplitude (the size of the complex exponential) at the
    /// first analysed sample; for comparing components with each other.
    pub amplitude: f64,
}

/// Solve the square complex system `a·x = b` (row-major `a`).
fn solve(mut a: Vec<Complex64>, mut b: Vec<Complex64>) -> Vec<Complex64> {
    let n = b.len();
    let pivots = lu_factor(&mut a, n);
    lu_solve(&a, &pivots, &mut b);
    b
}

/// Least-squares solution of the overdetermined system `rows·x = rhs` by the
/// normal equations, with a trace of regularization so that unneeded
/// unknowns come out small instead of arbitrary.
fn least_squares(rows: &[Vec<Complex64>], rhs: &[Complex64], unknowns: usize) -> Vec<Complex64> {
    let mut normal = vec![Complex64::ZERO; unknowns * unknowns];
    let mut right = vec![Complex64::ZERO; unknowns];
    for (row, value) in rows.iter().zip(rhs) {
        for i in 0..unknowns {
            let conj = row[i].conj();
            right[i] += conj * value;
            for j in 0..unknowns {
                normal[i * unknowns + j] += conj * row[j];
            }
        }
    }
    let trace: f64 = (0..unknowns).map(|i| normal[i * unknowns + i].re).sum();
    for i in 0..unknowns {
        normal[i * unknowns + i] += 1.0e-13 * trace;
    }
    solve(normal, right)
}

/// Roots of the monic polynomial `zᵐ + c[0]·zᵐ⁻¹ + … + c[m−1]` (Durand-Kerner).
fn polynomial_roots(c: &[Complex64]) -> Vec<Complex64> {
    let m = c.len();
    let eval = |z: Complex64| {
        c.iter()
            .fold(Complex64::new(1.0, 0.0), |acc, &ck| acc * z + ck)
    };
    let mut roots: Vec<Complex64> = (0..m)
        .map(|k| Complex64::from_polar(0.9, 0.4 + 2.0 * PI * k as f64 / m as f64))
        .collect();
    for _ in 0..2_000 {
        let mut change = 0.0f64;
        for i in 0..m {
            let mut denominator = Complex64::new(1.0, 0.0);
            for j in 0..m {
                if j != i {
                    denominator *= roots[i] - roots[j];
                }
            }
            let step = eval(roots[i]) / denominator;
            roots[i] -= step;
            change = change.max(step.norm());
        }
        if change < 1.0e-15 {
            break;
        }
    }
    roots
}

/// The damped sinusoids of `signal` (sampled at `rate` Hz) within about a
/// sixth of `centre_hz` of it, strongest first.
///
/// The signal is shifted down by `centre_hz`, low-pass filtered by four
/// moving averages of one period of `centre_hz` each (their zeros fall on
/// the neighbouring partials and on the mirror image of the band) and
/// decimated to half that frequency. A sum of `order` complex exponentials
/// is then fitted by linear prediction from `start_s` on for `length_s`.
/// Filtering changes the amplitude of an exponential, not its frequency or
/// decay; the amplitudes returned are corrected for the filter's gain.
pub(super) fn components(
    signal: &[f64],
    rate: f64,
    centre_hz: f64,
    start_s: f64,
    length_s: f64,
    order: usize,
) -> Vec<Component> {
    let period = (rate / centre_hz).round() as usize;
    let mut shifted: Vec<Complex64> = signal
        .iter()
        .enumerate()
        .map(|(n, &y)| Complex64::from_polar(y, -2.0 * PI * centre_hz * n as f64 / rate))
        .collect();
    for _ in 0..4 {
        let mut sum = Complex64::ZERO;
        let mut out = Vec::with_capacity(shifted.len());
        for n in 0..shifted.len() {
            sum += shifted[n];
            if n >= period {
                sum -= shifted[n - period];
            }
            out.push(sum / period as f64);
        }
        shifted = out;
    }
    let step = 2 * period;
    let step_s = step as f64 / rate;
    // Samples that have the whole filter behind them and lie after `start_s`.
    let first = ((start_s * rate) as usize + 4 * period).div_ceil(step);
    let count =
        ((length_s / step_s) as usize).min(shifted.len() / step - first.min(shifted.len() / step));
    let z: Vec<Complex64> = (first..first + count).map(|n| shifted[n * step]).collect();
    assert!(z.len() > 3 * order, "{} samples for order {order}", z.len());

    // z[n] = Σ a_k·z[n − k].
    let rows: Vec<Vec<Complex64>> = (order..z.len())
        .map(|n| (1..=order).map(|k| z[n - k]).collect())
        .collect();
    let a = least_squares(&rows, &z[order..], order);
    let roots = polynomial_roots(&a.iter().map(|ak| -ak).collect::<Vec<_>>());
    // z[n] = Σ c_m·r_mⁿ.
    let rows: Vec<Vec<Complex64>> = (0..z.len())
        .map(|n| roots.iter().map(|r| r.powi(n as i32)).collect())
        .collect();
    let c = least_squares(&rows, &z, order);

    let mut found: Vec<Component> = roots
        .iter()
        .zip(&c)
        .filter(|(r, _)| r.norm() > 1.0e-6)
        .map(|(r, c)| {
            let s = r.ln() / step_s;
            let offset = s.im / (2.0 * PI);
            // Gain of the four moving averages at this offset (on its decay
            // the gain is taken as that of the undamped tone).
            let x = PI * offset * period as f64 / rate;
            let gain = if x.abs() < 1.0e-9 {
                1.0
            } else {
                (x.sin() / (period as f64 * (x / period as f64).sin())).powi(4)
            };
            Component {
                frequency: centre_hz + offset,
                decay: -s.re,
                amplitude: c.norm() / gain.abs().max(1.0e-12),
            }
        })
        .collect();
    found.sort_by(|a, b| b.amplitude.total_cmp(&a.amplitude));
    found
}

/// One hammer strike on `key` with every other damper down, or, with
/// `pedal`, with all dampers up.
pub(super) fn single_note(key: u8, seconds: f64, pedal: bool) -> ActionOutput {
    let mut damper_lift = vec![Envelope::constant(if pedal { 1.0 } else { 0.0 }); 88];
    damper_lift[key_index(key)] = Envelope::constant(1.0);
    ActionOutput {
        strikes: vec![HammerStrike {
            key,
            time: 0.002,
            velocity: 2.0,
        }],
        impacts: Vec::new(),
        damper_lift,
        una_corda: Envelope::default(),
        end_time: seconds,
    }
}

/// What is recorded of a note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Pickup {
    /// Displacement of the bridge at the key's point.
    Bridge,
    /// Sum over the key's vertical strings of the amplitude of one partial
    /// (1-based): the motion the hammer excites and the bridge feels.
    Partial(usize),
}

/// Play one note on `key` and record `pickup` at the solver's internal rate.
/// Returns the samples and the rate.
pub(super) fn record(
    model: &PianoModel,
    config: &Config,
    key: u8,
    seconds: f64,
    pedal: bool,
    pickup: Pickup,
) -> (Vec<f64>, f64) {
    let action = single_note(key, seconds, pedal);
    let mut sim = Simulation::new(model, &action, config).unwrap();
    let rate = 1.0 / sim.dt();
    let k = key_index(key);
    let shape = model.board.bridge_shapes.row(k);
    let vertical: Vec<usize> = model.keys[k]
        .strings
        .iter()
        .copied()
        .filter(|&s| model.strings[s].polarization == Polarization::Vertical)
        .collect();
    let steps = (seconds * rate) as usize;
    let mut samples = Vec::with_capacity(steps);
    for _ in 0..steps {
        sim.step();
        samples.push(match pickup {
            Pickup::Bridge => shape
                .iter()
                .enumerate()
                .map(|(j, phi)| phi * sim.board_mode(j))
                .sum(),
            Pickup::Partial(n) => vertical.iter().map(|&s| sim.string_mode(s, n - 1)).sum(),
        });
    }
    (samples, rate)
}

/// Length of the stretch analysed for a partial at `hz`: long enough for
/// the fit to have some two hundred samples after decimation.
pub(super) fn analysis_seconds(hz: f64) -> f64 {
    (400.0 / hz).clamp(0.6, 8.0)
}

/// Play `key` and return the damped sinusoids of its partial `n` near
/// `centre_hz` in the summed motion of its vertical strings.
pub(super) fn partial_components(
    model: &PianoModel,
    config: &Config,
    key: u8,
    n: usize,
    centre_hz: f64,
) -> Vec<Component> {
    let length = analysis_seconds(centre_hz);
    let start = 0.03;
    let (samples, rate) = record(
        model,
        config,
        key,
        start + length + 0.1,
        false,
        Pickup::Partial(n),
    );
    components(&samples, rate, centre_hz, start, length, 16)
}

/// Energy-weighted mean offset (cents) from `target` of the components
/// within `span` cents of it: weights are the time-integrated squared
/// amplitudes `A²/(2σ)`.
pub(super) fn centroid_cents(found: &[Component], target: f64, span: f64) -> f64 {
    let (mut weight, mut sum) = (0.0, 0.0);
    for c in found {
        let offset = cents(c.frequency / target);
        if offset.abs() <= span && c.decay > 0.0 {
            let w = c.amplitude * c.amplitude / (2.0 * c.decay);
            weight += w;
            sum += w * offset;
        }
    }
    sum / weight
}

/// The default piano without the random differences between the strings of
/// a key: every string of a unison at the same tuning, struck alike. Only
/// the mode in which they move together is then excited, besides the weak
/// one of the horizontal polarization.
fn even_unisons() -> Config {
    let mut config = super::coupling::bare_plate_config();
    config.piano.strings.unison_detune_cents = 0.0;
    config.piano.hammers.irregularity = 0.0;
    config
}

#[test]
fn linear_prediction_finds_damped_sinusoids() {
    // Three partial-like tones around 440 Hz, 2.6 and 20 cents apart, with
    // different decays, next to a second partial that must not disturb.
    let rate = 96_000.0;
    let tones = [
        (440.0, 6.0, 1.0, 0.3),
        (440.66, 0.7, 0.12, 1.1),
        (434.9, 21.0, 0.4, -0.7),
        (880.9, 2.0, 0.8, 0.2),
    ];
    let signal: Vec<f64> = (0..(1.2 * rate) as usize)
        .map(|n| {
            let t = n as f64 / rate;
            tones
                .iter()
                .map(|&(f, d, a, phase): &(f64, f64, f64, f64)| {
                    a * (-d * t).exp() * (2.0 * PI * f * t + phase).cos()
                })
                .sum()
        })
        .collect();
    let found = components(&signal, rate, 440.3, 0.03, 1.0, 16);
    assert!((found[0].frequency - 440.0).abs() < 1e-5, "strongest first");
    // The moment the amplitudes refer to, from the strongest tone: shortly
    // after the start of the analysed stretch.
    let moment = (0.5 / found[0].amplitude).ln() / 6.0;
    assert!((0.03..0.05).contains(&moment), "{moment} s");
    for &(f, d, a, _) in &tones[..3] {
        let best = found
            .iter()
            .min_by(|x, y| (x.frequency - f).abs().total_cmp(&(y.frequency - f).abs()))
            .unwrap();
        assert!(
            (best.frequency - f).abs() < 1e-5,
            "{f} Hz: found {}",
            best.frequency
        );
        assert!(
            (best.decay - d).abs() < 1e-3,
            "{f} Hz: decay {}",
            best.decay
        );
        let expected = 0.5 * a * (-d * moment).exp();
        assert!(
            (best.amplitude / expected - 1.0).abs() < 0.01,
            "{f} Hz: {} vs {expected}",
            best.amplitude
        );
    }
    // Nothing else of any size: the second partial is filtered away.
    assert!(found[3].amplitude < 1e-6 * found[0].amplitude);
}

/// The acceptance test of the coupled tuning. Twelve keys from A0's octave
/// to C8, A1 with its neighbours among them, are played through the solver
/// with the default configuration (no pedal, velocity 2 m/s). The partial
/// the tuning put on its target must sound there, and decay at the rate the
/// tuning predicted. With the tuning switched off, the same partial must be
/// off by what the coupled model predicts for rigid-end tuning.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow without optimization: run with --release"
)]
fn tuned_keys_sound_on_their_targets_in_the_solver() {
    let keys = [28u8, 32, 33, 34, 45, 52, 60, 64, 76, 81, 93, 108];
    let config = even_unisons();
    let tunings = key_tunings(&config).unwrap();
    let model = build_model(&config).unwrap();
    let mut off = config.clone();
    off.piano.tuning.coupled = false;
    let rigid_model = build_model(&off).unwrap();
    let rigid = super::tune(&off).unwrap();
    let rigid_keys = rigid.coupled(&off);

    let rows: Vec<(KeyTuning, Component, Component, f64)> = keys
        .par_iter()
        .map(|&key| {
            let t = tunings[key_index(key)];
            let n = t.partial as usize;
            let on = partial_components(&model, &config, key, n, t.target_hz)[0];
            let without = partial_components(&rigid_model, &off, key, n, t.target_hz)[0];
            let predicted = rigid_keys.sounding(key, t.partial).unwrap();
            (t, on, without, cents(predicted.frequency_hz / t.target_hz))
        })
        .collect();
    println!(
        "key partial target_hz | rigid-end tuning: sounds (predicted) | coupled tuning: correction, sounds, decay (predicted)"
    );
    for (t, on, without, predicted) in &rows {
        let before = cents(without.frequency / t.target_hz);
        let after = cents(on.frequency / t.target_hz);
        println!(
            "{:3} {:2} {:9.3} | {before:+7.2} c ({predicted:+7.2}) | {:+7.2} c, {after:+6.3} c, {:6.2} /s ({:.2})",
            t.key,
            t.partial,
            t.target_hz,
            t.correction_cents,
            on.decay,
            t.decay.unwrap(),
        );
        assert_eq!(t.outcome, Outcome::Tuned, "key {}", t.key);
        assert!(
            after.abs() < 0.3,
            "key {}: {after} cents from the target",
            t.key
        );
        // Where the correction is small the aftersound, a fraction of a
        // hertz away, is not resolved and blurs the decay rate of the fit.
        assert!(
            (on.decay / t.decay.unwrap() - 1.0).abs() < 0.15,
            "key {}: decay {}",
            t.key,
            on.decay
        );
        assert!(
            (before - predicted).abs() < 0.3,
            "key {}: {before} vs {predicted}",
            t.key
        );
    }
    // Middle C by its first partial, as measured before the tuning existed.
    let c4 = rows.iter().find(|r| r.0.key == 60).unwrap();
    assert!((cents(c4.2.frequency / c4.0.target_hz) - 6.4).abs() < 0.1);
}

/// With the random mistuning of the unisons and the uneven felt of the
/// default piano the strings of a key no longer move exactly together, but
/// the motion of the bridge, which is what radiates, is still on target.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow without optimization: run with --release"
)]
fn bridge_of_the_default_piano_moves_at_the_target_frequency() {
    let config = Config::default();
    let tunings = key_tunings(&config).unwrap();
    let model = build_model(&config).unwrap();
    let rows: Vec<(KeyTuning, Vec<Component>)> = [60u8, 76, 93]
        .par_iter()
        .map(|&key| {
            let t = tunings[key_index(key)];
            let (samples, rate) = record(&model, &config, key, 1.2, false, Pickup::Bridge);
            (t, components(&samples, rate, t.target_hz, 0.05, 1.0, 24))
        })
        .collect();
    for (t, found) in rows {
        // The strongest component within a quarter tone; the bridge also
        // rings briefly at the board's own resonances.
        let near: Vec<&Component> = found
            .iter()
            .filter(|c| cents(c.frequency / t.target_hz).abs() < 20.0)
            .collect();
        let offset = cents(near[0].frequency / t.target_hz);
        println!(
            "key {}: bridge moves at {:.3} Hz, {offset:+.2} cents from the target, decaying at {:.2} /s",
            t.key, near[0].frequency, near[0].decay
        );
        assert_eq!((t.partial, t.outcome), (1, Outcome::Tuned));
        assert!(offset.abs() < 1.0, "key {}: {offset} cents", t.key);
    }
}

/// Every key of the keyboard, through the solver.
#[test]
#[ignore = "long: 88 notes of up to three seconds; run with --release"]
fn every_tuned_key_sounds_on_its_target_in_the_solver() {
    let config = even_unisons();
    let tunings = key_tunings(&config).unwrap();
    let model = build_model(&config).unwrap();
    let rows: Vec<(KeyTuning, Component)> = tunings
        .par_iter()
        .map(|t| {
            (
                *t,
                partial_components(&model, &config, t.key, t.partial as usize, t.target_hz)[0],
            )
        })
        .collect();
    let (mut tuned, mut worst) = (0, 0.0f64);
    for (t, c) in rows {
        let offset = cents(c.frequency / t.target_hz);
        println!(
            "{:3} partial {} {:9.3} Hz {:<8} correction {:+7.2} c: sounds {offset:+7.2} c, decay {:6.2} /s",
            t.key,
            t.partial,
            t.target_hz,
            format!("{:?}", t.outcome),
            t.correction_cents,
            c.decay
        );
        if t.outcome == Outcome::Tuned {
            tuned += 1;
            worst = worst.max(offset.abs());
            assert!(offset.abs() < 1.0, "key {}: {offset} cents", t.key);
        }
    }
    println!("{tuned} tuned keys, the worst {worst:.2} cents from its target");
}

/// The first partial of every key as the reference: the fundamentals come
/// out on target wherever a string-like mode exists, at the price of the
/// other partials in the bass.
#[test]
#[ignore = "long: bass fundamentals need eight seconds each; run with --release"]
fn first_partials_can_be_tuned_instead() {
    let mut config = even_unisons();
    config.piano.tuning.coupled_partial = Curve::constant(1.0);
    let tunings = key_tunings(&config).unwrap();
    let model = build_model(&config).unwrap();
    let keys = [
        21u8, 25, 29, 31, 32, 33, 34, 35, 39, 41, 45, 48, 52, 56, 60, 64, 76, 93, 108,
    ];
    let rows: Vec<(KeyTuning, Vec<Component>, f64)> = keys
        .par_iter()
        .map(|&key| {
            let t = tunings[key_index(key)];
            let found = partial_components(&model, &config, key, 1, t.target_hz);
            // The sixth partial against where the rule had put it.
            let string = &model.strings[model.keys[key_index(key)].strings[0]];
            let sixth = if string.modes.len() >= 6 {
                let plan = t.target_hz / t.ratio();
                let _ = plan;
                let rigid = string.modes[5].omega / (2.0 * PI);
                cents(
                    partial_components(&model, &config, key, 6, rigid)[0].frequency
                        / (rigid / t.ratio()),
                )
            } else {
                f64::NAN
            };
            (t, found, sixth)
        })
        .collect();
    for (t, found, sixth) in rows {
        let list: Vec<String> = found
            .iter()
            .filter(|c| c.amplitude > 0.2 * found[0].amplitude)
            .map(|c| {
                format!(
                    "{:+.2} c (decay {:.2})",
                    cents(c.frequency / t.target_hz),
                    c.decay
                )
            })
            .collect();
        println!(
            "{:3} {:8.3} Hz {:<10} correction {:+7.2} c: first partial sounds {}; sixth partial {sixth:+.2} c from the rule",
            t.key,
            t.target_hz,
            format!("{:?}", t.outcome),
            t.correction_cents,
            list.join(", ")
        );
        if t.outcome == Outcome::Tuned {
            let offset = cents(found[0].frequency / t.target_hz);
            assert!(offset.abs() < 0.3, "key {}: {offset} cents", t.key);
        } else {
            assert_eq!(t.correction_cents, 0.0);
        }
    }
    // A1 and the keys next to it sit on the lowest resonance of the board.
    for key in [32u8, 33, 34] {
        assert_ne!(tunings[key_index(key)].outcome, Outcome::Tuned, "key {key}");
    }
}

/// Prints what the sustain pedal does to the sounding partial: with all
/// dampers up the board carries every string with its full dynamics, not
/// the load the tuning was made for.
#[test]
#[ignore = "diagnostic output, no assertions"]
fn report_pedal() {
    let config = Config::default();
    let model = build_model(&config).unwrap();
    let tunings = key_tunings(&config).unwrap();
    let lines: Vec<String> = [45u8, 52, 60, 67, 76, 93]
        .par_iter()
        .map(|&key| {
            let t = tunings[key_index(key)];
            let mut line = format!(
                "key {key}, partial {}, target {:.3} Hz ({:?}, correction {:+.2} c):",
                t.partial, t.target_hz, t.outcome, t.correction_cents
            );
            for pedal in [false, true] {
                for pickup in [Pickup::Bridge, Pickup::Partial(t.partial as usize)] {
                    let (samples, rate) = record(&model, &config, key, 1.15, pedal, pickup);
                    let found = components(&samples, rate, t.target_hz, 0.05, 1.0, 28);
                    let near: Vec<&Component> = found
                        .iter()
                        .filter(|c| cents(c.frequency / t.target_hz).abs() < 30.0)
                        .collect();
                    let top = near[0].amplitude;
                    let list: Vec<String> = near
                        .iter()
                        .filter(|c| c.amplitude > 0.05 * top)
                        .map(|c| {
                            format!(
                                "{:+.2} c (amplitude {:.2}, decay {:.1})",
                                cents(c.frequency / t.target_hz),
                                c.amplitude / top,
                                c.decay
                            )
                        })
                        .collect();
                    line += &format!(
                        "\n   pedal {} {pickup:?}: energy centroid within 20 c {:+.2} c | {}",
                        if pedal { "down" } else { "up  " },
                        centroid_cents(&found, t.target_hz, 20.0),
                        list.join(", ")
                    );
                }
            }
            line
        })
        .collect();
    for line in lines {
        println!("{line}");
    }
}

/// Prints the tables of the coupled tuning of the default piano: run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "diagnostic output, no assertions"]
fn report_coupled_tuning() {
    let mut config = Config::default();
    // FIRST=1 tunes the first partial of every key.
    if std::env::var("FIRST").is_ok() {
        config.piano.tuning.coupled_partial = Curve::constant(1.0);
    }
    let tuned = super::tune(&config).unwrap();
    let after = tuned.coupled(&config);
    let mut rigid_config = config.clone();
    rigid_config.piano.tuning.coupled = false;
    let rigid = super::tune(&rigid_config).unwrap();
    let before = rigid.coupled(&rigid_config);
    let offset = |keys: &super::coupling::CoupledKeys<'_>, key: u8, n: u32, reference: f64| {
        keys.sounding(key, n).map_or("  hybrid".to_string(), |s| {
            format!("{:+8.2}", cents(s.frequency_hz / reference))
        })
    };
    println!(
        "key  n  target_hz  correction  decay  share  outcome | reference partial before/after | first partial before/after (cents from the rule)"
    );
    for t in &tuned.keys {
        let k = key_index(t.key);
        let f1 = tuned.plan[k];
        println!(
            "{:3} {:2} {:9.3} {:+10.2} {:>6} {:>6} {:<10} | {} {} | {} {}",
            t.key,
            t.partial,
            t.target_hz,
            t.correction_cents,
            t.decay.map_or("-".into(), |d| format!("{d:.2}")),
            t.string_share.map_or("-".into(), |d| format!("{d:.2}")),
            format!("{:?}", t.outcome),
            offset(&before, t.key, t.partial, t.target_hz),
            offset(&after, t.key, t.partial, t.target_hz),
            offset(&before, t.key, 1, f1),
            offset(&after, t.key, 1, f1),
        );
    }
    let tuned_keys: Vec<&KeyTuning> = tuned
        .keys
        .iter()
        .filter(|t| t.outcome == Outcome::Tuned)
        .collect();
    let mut sizes: Vec<f64> = tuned_keys
        .iter()
        .map(|t| t.correction_cents.abs())
        .collect();
    sizes.sort_by(f64::total_cmp);
    println!(
        "{} keys tuned, {} hybrid, {} other; |correction| median {:.2} c, 90th percentile {:.2} c, largest {:.2} c",
        tuned_keys.len(),
        tuned
            .keys
            .iter()
            .filter(|t| t.outcome == Outcome::Hybrid)
            .count(),
        tuned
            .keys
            .iter()
            .filter(|t| !matches!(t.outcome, Outcome::Tuned | Outcome::Hybrid))
            .count(),
        sizes[sizes.len() / 2],
        sizes[sizes.len() * 9 / 10],
        sizes[sizes.len() - 1],
    );

    // The partial pairs the octave rule matched on rigid-end strings.
    println!(
        "octave matches: key (partial) with key (partial): coupled minus rule, lower / upper / mismatch, cents; before and after"
    );
    let mut mismatches = (Vec::new(), Vec::new());
    for key in 21..=108u8 {
        let Some(m) = super::tuning::octave_match(&config.piano.tuning, key) else {
            continue;
        };
        let (lower, upper) = (key.min(m.reference), key.max(m.reference));
        let planned = tuned.scale[key_index(lower)]
            .partial_from_first(tuned.plan[key_index(lower)], m.lower_partial);
        let mut line = format!(
            "{lower:3} ({}) with {upper:3} ({}):",
            m.lower_partial, m.upper_partial
        );
        for (keys, store) in [(&before, &mut mismatches.0), (&after, &mut mismatches.1)] {
            let lo = keys
                .sounding(lower, m.lower_partial)
                .map(|s| cents(s.frequency_hz / planned));
            let up = keys
                .sounding(upper, m.upper_partial)
                .map(|s| cents(s.frequency_hz / planned));
            match (lo, up) {
                (Some(lo), Some(up)) => {
                    line += &format!("  {lo:+7.2} {up:+7.2} {:+7.2}", lo - up);
                    store.push((lo - up).abs());
                }
                _ => {
                    line += &format!(
                        "  {:>7} {:>7}  hybrid",
                        lo.map_or("hybrid".into(), |v| format!("{v:+.2}")),
                        up.map_or("hybrid".into(), |v| format!("{v:+.2}"))
                    )
                }
            }
        }
        println!("{line}");
    }
    for (name, mut list) in [("before", mismatches.0), ("after", mismatches.1)] {
        list.sort_by(f64::total_cmp);
        println!(
            "mismatch of matched partial pairs {name}: {} pairs, median {:.2} c, 90th percentile {:.2} c, largest {:.2} c",
            list.len(),
            list[list.len() / 2],
            list[list.len() * 9 / 10],
            list[list.len() - 1]
        );
    }
}
