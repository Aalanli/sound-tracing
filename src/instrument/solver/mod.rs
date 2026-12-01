//! Time stepping of the coupled hammers, strings and soundboard.
//!
//! See DESIGN.md, "Coupled solver". The parts:
//!
//! - `resonator`: the exact two-step recursion every mode is advanced with.
//! - `simulation`: the state and one step of the coupled scheme, dampers,
//!   sleeping, strikes and keybed pulses.
//! - `hammer`: the felt law and the implicit solve for the contact forces.
//! - `energy`: the discrete energy the scheme conserves.
//! - `output`: source signals from the radiation weights and decimation to
//!   the output rate.
//! - `validate`: checks of the model and of the stability of the time step.
//! - `kernels`: the inner loops, in plain Rust and with vector instructions.
//!
//! [`simulate`] runs a whole performance. [`Simulation`] gives access to the
//! individual steps and to the state, for tests and diagnostics.
//!
//! # Where this goes beyond DESIGN.md
//!
//! The scheme of section 6.2 is implemented as written. Four points of
//! sections 6.3 and 6.4 are made more precise:
//!
//! - **Contact force.** The force of a step is defined from the felt
//!   compressions one step before and one step after it, as a discrete
//!   gradient of the felt's stored energy plus the hysteresis term, and is
//!   never negative. With that definition hammer, strings and board keep an
//!   exact energy balance through the contact.
//! - **No lag.** The contact forces are found after the board has taken its
//!   step without them. The board's response to a force at the bridge is
//!   known in closed form, so the solve includes it, and the forces of all
//!   hammers in play are solved together.
//! - **Sleeping strings keep their tension.** A string that is not simulated
//!   still resists the tilt the bridge gives it, by `(T/L)·γ²` per string.
//!   For a full-size instrument these springs raise the lowest soundboard
//!   resonances considerably, so dropping them with the sleeping strings
//!   would make those resonances jump whenever strings wake or sleep (with
//!   the sustain pedal, for one). The term is kept on the low board modes,
//!   where it matters; see `SolverConfig::sleeping_stiffness_tolerance`.
//!   Everything else about a sleeping string is gone, as designed: its
//!   inertia, and the little a damped string still answers to the bridge.
//! - **Sleeping is decided per key.** The strings of a key share hammer and
//!   damper, so they sleep and wake together, by their summed energy.

mod energy;
mod hammer;
mod kernels;
mod output;
mod resonator;
mod simulation;
mod validate;

#[cfg(test)]
mod physics_tests;
#[cfg(test)]
mod testing;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::stage::{ActionOutput, InstrumentOutput, PianoModel};

pub use energy::Energy;
pub use simulation::{EnergyAudit, Simulation, StrikeRecord};

/// Number of internal steps whose board motion is mixed into source signals
/// at a time.
const BLOCK_STEPS: usize = 256;

/// Simulate the instrument and return the signals of its sound sources at
/// `config.render.sample_rate`.
///
/// The instrument runs at `render.sample_rate × solver.oversampling` from
/// time zero to `action.end_time + render.tail_s`; the source signals are
/// low-pass filtered and decimated to the output rate. The render ends
/// earlier once nothing is left to happen and the output has stayed
/// `render.tail_threshold_db` below its peak for `solver.tail_window_s`.
pub fn simulate(
    model: &PianoModel,
    action: &ActionOutput,
    config: &Config,
) -> Result<InstrumentOutput> {
    config.solver.validate()?;
    let mut sim = Simulation::new(model, action, config)?;
    let rate = config.render.sample_rate;
    let factor = config.solver.oversampling as usize;
    let n_sources = model.radiation.sources.len();
    let mut signals = vec![Vec::new(); n_sources];

    let duration = action.end_time + config.render.tail_s;
    let max_samples = (duration * rate as f64).ceil() as usize;
    if n_sources > 0 && max_samples > 0 {
        let taps = output::decimation_taps(
            factor,
            config.solver.decimation_passband,
            config.solver.decimation_attenuation_db,
        );
        let mut mixer = output::Mixer::new(&model.radiation, model.board.modes.len(), BLOCK_STEPS);
        let mut decimator = output::Decimator::new(n_sources, factor, taps);
        let window = (config.solver.tail_window_s * rate as f64).ceil() as usize;
        let mut tail = output::TailDetector::new(config.render.tail_threshold_db, window);
        // Nothing may be cut off before the last strike or pulse has happened.
        let settled = action.end_time.max(sim.last_event_time());

        let total_steps = (max_samples - 1) * factor + decimator.lookahead() + 1;
        for step in 0..total_steps {
            sim.step();
            mixer.push(sim.modal_acceleration(), sim.modal_velocity());
            if mixer.is_full() || step + 1 == total_steps {
                let before = decimator.produced();
                let (steps, block) = mixer.mix();
                decimator.push(steps, block, &mut signals);
                tail.update(&signals, before);
                if tail.broken {
                    return Err(Error::Simulation(format!(
                        "the instrument simulation produced non-finite output near {:.3} s",
                        sim.time()
                    )));
                }
                let time = decimator.produced() as f64 / rate as f64;
                if time > settled && tail.is_quiet() {
                    break;
                }
            }
        }
        let len = decimator.produced().min(max_samples);
        for signal in &mut signals {
            signal.truncate(len);
        }
    }

    Ok(InstrumentOutput {
        sample_rate: rate,
        sources: model.radiation.sources.clone(),
        signals,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::testing::*;
    use super::*;
    use crate::stage::{ActionOutput, KeybedImpact, StringMode};

    /// One quickly decaying string on a damped board with two sources, struck once.
    fn short_note() -> (PianoModel, ActionOutput) {
        let board = board(
            &[
                (150.0, 30.0, 50.0),
                (900.0, 100.0, 40.0),
                (3000.0, 300.0, 60.0),
            ],
            1,
        );
        let mut model = blank_model(board);
        let spec = StringSpec {
            decay: 8.0,
            ..StringSpec::default()
        };
        add_key(&mut model, 60, vec![spec.build()], &HammerSpec::default());
        add_source(&mut model, 1.0, 0.0);
        add_source(&mut model, -0.5, 0.01);
        let mut action = steady_action(1.0, 0.3);
        action.strikes.push(strike(60, 0.05, 2.0));
        (model, action)
    }

    #[test]
    fn output_has_the_requested_shape() {
        let (model, action) = short_note();
        let mut config = Config::default();
        config.render.sample_rate = 44_100;
        config.render.tail_s = 0.25;
        config.render.tail_threshold_db = -300.0; // never quiet: full length
        let output = simulate(&model, &action, &config).unwrap();
        assert_eq!(output.sample_rate, 44_100);
        assert_eq!(output.sources, model.radiation.sources);
        assert_eq!(output.signals.len(), 2);
        let expected = ((0.3 + 0.25) * 44_100.0f64).ceil() as usize;
        for signal in &output.signals {
            assert_eq!(signal.len(), expected);
            assert!(signal.iter().all(|x| x.is_finite()));
        }
        // Nothing sounds before the strike; something does after it.
        let strike_sample = (0.05 * 44_100.0) as usize;
        assert!(
            output.signals[0][..strike_sample - 200]
                .iter()
                .all(|&x| x == 0.0)
        );
        assert!(
            output.signals[0][strike_sample..]
                .iter()
                .any(|&x| x.abs() > 1e-3)
        );
        // The second source is the first one scaled, plus a velocity term.
        assert!(output.signals[1].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn render_stops_once_the_output_is_quiet() {
        let (model, action) = short_note();
        let mut config = Config::default();
        config.render.tail_s = 6.0;
        config.render.tail_threshold_db = -60.0;
        let output = simulate(&model, &action, &config).unwrap();
        let rate = config.render.sample_rate as f64;
        let len = output.signals[0].len();
        let seconds = len as f64 / rate;
        println!("a note decaying at 8 1/s rendered with a 6 s tail stops after {seconds:.2} s");
        // −60 dB at 8 1/s takes 0.86 s; the board and the upper partials decay faster.
        assert!(seconds > 0.3, "not before the end of the performance");
        assert!((0.6..1.5).contains(&seconds), "stopped at {seconds} s");
        assert!(output.signals.iter().all(|s| s.len() == len));
        // The last window is below the threshold, the one before it is not.
        let peak = output
            .signals
            .iter()
            .flatten()
            .fold(0.0f32, |m, x| m.max(x.abs()));
        let window = (config.solver.tail_window_s * rate) as usize;
        let level = |range: std::ops::Range<usize>| {
            output
                .signals
                .iter()
                .flat_map(|s| &s[range.clone()])
                .fold(0.0f32, |m, x| m.max(x.abs()))
        };
        assert!(level(len - window..len) <= 1e-3 * peak);
        assert!(level(len - 3 * window..len - window) > 1e-3 * peak);

        // With no strikes the render ends right after the performance.
        let silent = simulate(&model, &steady_action(1.0, 0.3), &config).unwrap();
        let silent_len = silent.signals[0].len();
        assert!(silent.signals.iter().flatten().all(|&x| x == 0.0));
        assert!(silent_len as f64 / rate > 0.3 && (silent_len as f64 / rate) < 0.45);

        // A strike after `end_time` is still waited for.
        let mut late = steady_action(1.0, 0.0);
        late.strikes.push(strike(60, 0.5, 2.0));
        let late = simulate(&model, &late, &config).unwrap();
        assert!(late.signals[0].len() as f64 / rate > 1.0);
        assert!(late.signals[0].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn render_is_deterministic() {
        let (model, action) = short_note();
        let config = Config::default();
        let a = simulate(&model, &action, &config).unwrap();
        let b = simulate(&model, &action, &config).unwrap();
        assert!(a == b);
        assert!(a.signals[0].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn zero_length_and_sourceless_renders_are_empty() {
        let (mut model, action) = short_note();
        let mut config = Config::default();
        config.render.tail_s = 0.0;
        let empty = simulate(&model, &steady_action(1.0, 0.0), &config).unwrap();
        assert_eq!(empty.signals.len(), 2);
        assert!(empty.signals.iter().all(Vec::is_empty));
        model.radiation = Default::default();
        let none = simulate(&model, &action, &config).unwrap();
        assert!(none.signals.is_empty() && none.sources.is_empty());
    }

    /// A board with one mode at `frequency` Hz, hit by a very short keybed
    /// pulse, radiating its modal acceleration.
    fn ringing_mode(frequency: f64) -> (PianoModel, ActionOutput, Config) {
        let mut model = blank_model(board(&[(frequency, 20.0, 1.0)], 1));
        add_source(&mut model, 1.0, 0.0);
        let mut action = steady_action(0.0, 0.04);
        action.impacts.push(KeybedImpact {
            key: 60,
            time: 0.001,
            impulse: 1.0e-3,
        });
        let mut config = Config::default();
        config.render.tail_s = 0.0;
        config.piano.action.thump.pulse_s = 2.0e-5;
        (model, action, config)
    }

    /// The source signal at the internal rate, straight from the simulation.
    fn internal_signal(
        model: &PianoModel,
        action: &ActionOutput,
        config: &Config,
        steps: usize,
    ) -> Vec<f64> {
        let mut sim = Simulation::new(model, action, config).unwrap();
        (0..steps)
            .map(|_| {
                sim.step();
                sim.modal_acceleration()[0]
            })
            .collect()
    }

    #[test]
    fn decimation_keeps_the_audio_band_and_does_not_alias() {
        // Samples after the pulse and the filter's reach: pure ringing.
        let first = 400;

        // 15 kHz: inside the band of the 48 kHz output. Output sample m is
        // internal sample 2m, unchanged.
        let (model, action, config) = ringing_mode(15_000.0);
        let output = simulate(&model, &action, &config).unwrap();
        let signal = &output.signals[0];
        let reference = internal_signal(&model, &action, &config, 2 * signal.len());
        let amplitude = reference[2 * first..]
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        let error = (first..signal.len())
            .map(|m| (signal[m] as f64 - reference[2 * m]).abs())
            .fold(0.0, f64::max);
        println!(
            "15 kHz board mode: decimated output follows the 96 kHz signal within {:.1} dB of its amplitude",
            20.0 * (error / amplitude).log10()
        );
        assert!(amplitude > 0.0 && error < 1e-4 * amplitude);

        // 30 kHz: above the output Nyquist frequency. It would fold to
        // 18 kHz; it must be gone instead.
        let (model, action, config) = ringing_mode(30_000.0);
        let output = simulate(&model, &action, &config).unwrap();
        let signal = &output.signals[0];
        let reference = internal_signal(&model, &action, &config, 2 * signal.len());
        let amplitude = reference[2 * first..]
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        let residue = signal[first..]
            .iter()
            .fold(0.0f64, |m, &x| m.max((x as f64).abs()));
        println!(
            "30 kHz board mode: what is left after decimation lies {:.1} dB below its amplitude",
            20.0 * (residue / amplitude).log10()
        );
        assert!(amplitude > 0.0 && residue < 1e-5 * amplitude);
    }

    #[test]
    fn no_decimation_at_oversampling_one() {
        let (model, action, mut config) = ringing_mode(15_000.0);
        config.solver.oversampling = 1;
        let output = simulate(&model, &action, &config).unwrap();
        let signal = &output.signals[0];
        let reference = internal_signal(&model, &action, &config, signal.len());
        assert!(signal.iter().any(|&x| x != 0.0));
        for (m, (&x, &r)) in signal.iter().zip(&reference).enumerate() {
            assert_eq!(x, r as f32, "sample {m}");
        }
    }

    #[test]
    fn modes_above_the_stability_limit_are_refused() {
        let (mut model, action) = short_note();
        let config = Config::default(); // 96 kHz internally: limit 43.2 kHz
        // A string partial at 44 kHz.
        model.strings[0].modes.push(StringMode {
            omega: 2.0 * PI * 44_000.0,
            decay: 1.0,
            damper_decay: 0.0,
        });
        let error = simulate(&model, &action, &config).unwrap_err();
        assert!(matches!(error, Error::Simulation(_)), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("44000 Hz") && message.contains("oversampling"),
            "{message}"
        );
        // The same model is accepted with a finer step.
        let mut finer = config.clone();
        finer.solver.oversampling = 3;
        assert!(Simulation::new(&model, &action, &finer).is_ok());
        // A board mode is checked in the same way.
        model.strings[0].modes.pop();
        assert!(simulate(&model, &action, &config).is_ok());
        model.board.modes[2].omega = 2.0 * PI * 43_300.0;
        assert!(matches!(
            simulate(&model, &action, &config),
            Err(Error::Simulation(_))
        ));
        let mut coarse = config.clone();
        coarse.solver.oversampling = 1;
        model.board.modes[2].omega = 2.0 * PI * 21_500.0;
        assert!(simulate(&model, &action, &coarse).is_ok());
        model.board.modes[2].omega = 2.0 * PI * 21_700.0;
        assert!(simulate(&model, &action, &coarse).is_err());
    }

    #[test]
    fn a_board_too_light_for_its_strings_is_refused() {
        // Every mode lies below the frequency limit, but the strings load
        // the board so heavily that the explicit coupling cannot be stable.
        let (mut model, action) = short_note();
        let config = Config::default();
        for mode in &mut model.board.modes {
            mode.mass = 1.0e-7;
        }
        let error = simulate(&model, &action, &config).unwrap_err();
        assert!(matches!(error, Error::Simulation(_)));
        assert!(error.to_string().contains("not stable"), "{error}");
    }

    #[test]
    fn malformed_input_is_refused() {
        let (model, action) = short_note();
        let config = Config::default();
        let refused = |model: &PianoModel, action: &ActionOutput| {
            matches!(simulate(model, action, &config), Err(Error::Simulation(_)))
        };
        let mut bad = action.clone();
        bad.damper_lift.pop();
        assert!(refused(&model, &bad));
        let mut bad = action.clone();
        bad.strikes[0].key = 20;
        assert!(refused(&model, &bad));
        let mut bad = action.clone();
        bad.end_time = f64::NAN;
        assert!(refused(&model, &bad));
        let mut bad = model.clone();
        bad.keys.pop();
        assert!(refused(&bad, &action));
        let mut bad = model.clone();
        bad.strings[0].bridge_point = 5;
        assert!(refused(&bad, &action));
        let mut bad = model.clone();
        bad.board.keybed_shape.pop();
        assert!(refused(&bad, &action));
        let mut bad = model.clone();
        bad.radiation.accel_weights.cols = 2;
        assert!(refused(&bad, &action));
        let mut bad = model.clone();
        bad.keys[0].strings.push(0); // string 0 belongs to key 60 already
        assert!(refused(&bad, &action));
        let mut bad_config = config.clone();
        bad_config.solver.oversampling = 0;
        assert!(matches!(
            simulate(&model, &action, &bad_config),
            Err(Error::Config(_))
        ));
    }
}
