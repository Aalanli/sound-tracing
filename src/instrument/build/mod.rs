//! Static physics: configuration to [`PianoModel`].
//!
//! See DESIGN.md, "Instrument model". Everything here is computed once from
//! the configuration:
//!
//! | Module | Contents |
//! |---|---|
//! | [`scale`] | string geometry and the stiff-string formulas |
//! | [`tuning`] | first-partial frequency of each key, with stretch |
//! | [`coupling`] | the tension that puts a key on its target on the board |
//! | [`strings`] | tension, partials and decay rates of every string |
//! | [`dampers`] | extra decay of each partial with the damper down |
//! | [`hammers`] | hammer mass, felt and contacts with the strings |
//! | [`soundboard`] | modes of the ribbed plate, shapes at the bridge |
//! | [`radiation`] | sound sources and their weights per board mode |

pub mod coupling;
pub mod dampers;
pub mod hammers;
pub mod radiation;
pub mod scale;
pub mod soundboard;
pub mod strings;
pub mod tuning;

#[cfg(test)]
mod coupled_tests;

use crate::config::Config;
use crate::error::Result;
use crate::stage::{KeyModel, PianoModel};

use coupling::{CoupledKeys, KeyTuning, Sounding};
use scale::KeyScale;
use soundboard::Soundboard;

/// `sin(x)/x`, continued to 1 at `x = 0`.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        // Two terms of the series are exact to machine precision here.
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// Everything the tuning decides: the scale, the first partials of the
/// tuning rule, the soundboard, and the coupled tuning of every key.
struct Tuned {
    scale: Vec<KeyScale>,
    /// First-partial frequency the tuning rule assigns to each key, Hz.
    plan: Vec<f64>,
    board: Soundboard,
    keys: Vec<KeyTuning>,
}

impl Tuned {
    /// The keys on the board at their final tuning.
    fn coupled(&self, config: &Config) -> CoupledKeys<'_> {
        CoupledKeys::new(
            &config.piano,
            &config.solver,
            &self.scale,
            &self.plan,
            &self.board.model,
        )
        .with_tunings(&self.keys)
    }
}

fn tune(config: &Config) -> Result<Tuned> {
    let piano = &config.piano;
    config.air.validate()?;
    config.solver.validate()?;
    piano.strings.validate()?;
    piano.hammers.validate()?;
    piano.dampers.validate()?;
    piano.tuning.validate()?;
    piano.soundboard.validate()?;
    piano.radiation.validate()?;

    let scale = scale::build_scale(&piano.strings);
    let plan = tuning::first_partials(&piano.tuning, &scale)?;
    let board = soundboard::build_soundboard(&piano.soundboard)?;
    let keys = coupling::coupled_tuning(piano, &config.solver, &scale, &plan, &board.model);
    Ok(Tuned {
        scale,
        plan,
        board,
        keys,
    })
}

/// The tuning of every key as [`build_model`] applies it, index `key - 21`:
/// which partial is put on which frequency, and by how much the strings are
/// moved from their rigid-end tuning for it (see [`coupling`]).
pub fn key_tunings(config: &Config) -> Result<Vec<KeyTuning>> {
    Ok(tune(config)?.keys)
}

/// Where partial `partial` (1-based) of `key` sounds on the board with the
/// tuning [`build_model`] applies, while that key is held and no other is:
/// the frequency and decay rate of the coupled mode in which the strings of
/// the key move together, and how much of that mode is string. `None` when
/// the key has no such partial or no such mode is found near it.
pub fn sounding_partial(config: &Config, key: u8, partial: u32) -> Result<Option<Sounding>> {
    let tuned = tune(config)?;
    Ok(tuned.coupled(config).sounding(key, partial))
}

/// Build the numerical model of the piano described by `config`.
///
/// Uses `config.piano.{strings, hammers, dampers, tuning, soundboard,
/// radiation}`, the speed of sound and density of `config.air`, and, for the
/// coupled tuning, the way `config.solver` treats strings that are not
/// played. The result is deterministic: the random mistuning and felt
/// irregularity come from the seeds in the configuration.
pub fn build_model(config: &Config) -> Result<PianoModel> {
    let piano = &config.piano;
    let Tuned {
        scale,
        plan,
        board,
        keys: tunings,
    } = tune(config)?;
    // Rigid-end first partial of the mean string of each key.
    let first_partials: Vec<f64> = plan
        .iter()
        .zip(&tunings)
        .map(|(hz, tuning)| hz * tuning.ratio())
        .collect();
    let strings::StringSet { strings, groups } =
        strings::build_strings(piano, &scale, &first_partials)?;
    let hammers = hammers::build_hammers(&piano.hammers, &piano.strings, &groups);

    let keys = scale
        .iter()
        .zip(hammers)
        .zip(&groups)
        .map(|((key_scale, hammer), key_groups)| KeyModel {
            key: key_scale.key,
            hammer,
            strings: key_groups.iter().flatten().copied().collect(),
            has_damper: key_scale.key <= piano.dampers.last_damped_key,
        })
        .collect();

    let radiation = radiation::build_radiation(
        &piano.radiation,
        &board,
        config.air.sound_speed(),
        config.air.density(),
    );

    Ok(PianoModel {
        strings,
        keys,
        board: board.model,
        radiation,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::time::Instant;

    use super::scale::{FIRST_KEY, KEY_COUNT, LAST_KEY, key_index};
    use super::tuning::{cents, equal_temperament};
    use super::*;
    use crate::stage::{Matrix, Polarization};

    fn finite(values: &[f64]) -> bool {
        values.iter().all(|v| v.is_finite())
    }

    #[test]
    fn sinc_is_continuous_at_zero() {
        assert_eq!(sinc(0.0), 1.0);
        assert!((sinc(1e-4) - sinc(1.0001e-4)).abs() < 1e-11);
        assert!(sinc(PI).abs() < 1e-15);
        assert!((sinc(0.5) - 0.958_851_077_208_406).abs() < 1e-15);
        assert_eq!(sinc(-0.3), sinc(0.3));
    }

    /// Every index in range and consistent, every shape as documented in
    /// `stage.rs`, every number finite.
    fn check_model(model: &PianoModel, config: &Config) {
        let strings_cfg = &config.piano.strings;
        let polarizations = if strings_cfg.horizontal_polarization {
            2
        } else {
            1
        };
        let mode_count = model.board.modes.len();

        // Keys.
        assert_eq!(model.keys.len(), KEY_COUNT);
        let mut seen = vec![false; model.strings.len()];
        for (index, key) in model.keys.iter().enumerate() {
            assert_eq!(usize::from(key.key), index + 21);
            assert_eq!(
                key.has_damper,
                key.key <= config.piano.dampers.last_damped_key
            );
            let count = strings_cfg.strings_per_key.eval_key(key.key).round() as usize;
            assert_eq!(key.hammer.contacts.len(), count);
            assert_eq!(key.strings.len(), count * polarizations);
            for &s in &key.strings {
                assert!(s < model.strings.len());
                assert!(!seen[s], "string {s} belongs to two keys");
                seen[s] = true;
                assert_eq!(model.strings[s].key, key.key);
            }
            // The contacts cover exactly the strings of the key, each once.
            let mut contact_strings: Vec<usize> = Vec::new();
            for contact in &key.hammer.contacts {
                assert_eq!(contact.strings.len(), polarizations);
                assert!(contact.stiffness > 0.0 && contact.stiffness.is_finite());
                assert!((0.0..=1.0).contains(&contact.una_corda_stiffness_scale));
                let norm: f64 = contact.strings.iter().map(|&(_, w)| w * w).sum();
                assert!((norm - 1.0).abs() < 1e-12);
                let (first, _) = contact.strings[0];
                assert_eq!(model.strings[first].polarization, Polarization::Vertical);
                for &(s, weight) in &contact.strings {
                    assert!(weight.is_finite());
                    // One contact touches the polarizations of one wire.
                    assert_eq!(model.strings[s].tension, model.strings[first].tension);
                    contact_strings.push(s);
                }
                if polarizations == 2 {
                    let (second, _) = contact.strings[1];
                    assert_eq!(model.strings[second].polarization, Polarization::Horizontal);
                }
            }
            assert_eq!(contact_strings, key.strings);
            assert!(key.hammer.mass > 0.0 && key.hammer.mass.is_finite());
            assert!(key.hammer.exponent >= 1.0 && key.hammer.exponent.is_finite());
            assert!(key.hammer.hysteresis >= 0.0 && key.hammer.hysteresis.is_finite());
        }
        assert!(seen.iter().all(|&s| s), "every string belongs to a key");

        // Strings.
        for string in &model.strings {
            assert!((FIRST_KEY..=LAST_KEY).contains(&string.key));
            assert_eq!(string.bridge_point, key_index(string.key));
            assert!(string.bridge_point < model.board.bridge_shapes.rows);
            assert!(finite(&[
                string.length,
                string.tension,
                string.linear_density,
                string.bending_stiffness,
                string.strike_position,
                string.bridge_coupling,
            ]));
            assert!(string.length > 0.0 && string.tension > 0.0 && string.linear_density > 0.0);
            assert!(string.strike_position > 0.0 && string.strike_position < string.length);
            match string.polarization {
                Polarization::Vertical => assert_eq!(string.bridge_coupling, 1.0),
                Polarization::Horizontal => {
                    assert_eq!(
                        string.bridge_coupling,
                        strings_cfg.horizontal_bridge_coupling
                    )
                }
            }
            assert!(string.modes.len() <= strings_cfg.max_partials);
            for mode in &string.modes {
                assert!(finite(&[mode.omega, mode.decay, mode.damper_decay]));
                assert!(mode.omega > 0.0 && mode.decay >= 0.0 && mode.damper_decay >= 0.0);
                assert!(mode.omega <= 2.0 * PI * strings_cfg.max_frequency_hz);
            }
        }

        // Board.
        assert!(mode_count > 0);
        assert!(mode_count <= config.piano.soundboard.max_modes);
        for mode in &model.board.modes {
            assert!(finite(&[mode.omega, mode.decay, mode.mass]));
            assert!(mode.omega > 0.0 && mode.decay > 0.0 && mode.mass > 0.0);
            assert!(mode.omega <= 2.0 * PI * config.piano.soundboard.max_frequency_hz);
        }
        let shape = |m: &Matrix, rows: usize| {
            assert_eq!((m.rows, m.cols), (rows, mode_count));
            assert_eq!(m.data.len(), rows * mode_count);
            assert!(finite(&m.data));
        };
        shape(&model.board.bridge_shapes, KEY_COUNT);
        assert!(
            model
                .board
                .bridge_shapes
                .data
                .iter()
                .all(|v| v.abs() <= 1.0)
        );
        assert_eq!(model.board.keybed_shape.len(), mode_count);
        assert!(finite(&model.board.keybed_shape));

        // Radiation.
        let radiation_cfg = &config.piano.radiation;
        let panels = radiation_cfg.panels_x * radiation_cfg.panels_y;
        let hemispheres = if radiation_cfg.underside_gain == 0.0 {
            1
        } else {
            2
        };
        let source_count = panels * radiation_cfg.directions_per_hemisphere * hemispheres;
        assert_eq!(model.radiation.sources.len(), source_count);
        shape(&model.radiation.accel_weights, source_count);
        shape(&model.radiation.velocity_weights, source_count);
        for source in &model.radiation.sources {
            assert!(source.panel < panels);
            assert!(finite(&source.position) && finite(&source.direction));
            let norm = source.direction.iter().map(|c| c * c).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-12);
            assert!(source.position[0].abs() < 0.5 * config.piano.soundboard.size_x_m);
            assert!(source.position[1].abs() < 0.5 * config.piano.soundboard.size_y_m);
            assert_eq!(source.position[2], 0.0);
        }
    }

    #[test]
    fn default_model_is_complete_and_consistent() {
        let config = Config::default();
        let model = build_model(&config).unwrap();
        check_model(&model, &config);
        // Deterministic.
        assert_eq!(model, build_model(&config).unwrap());
    }

    #[test]
    fn variations_of_the_configuration_build_consistent_models() {
        let mut cheap = Config::default();
        cheap.piano.strings.horizontal_polarization = false;
        cheap.piano.strings.max_frequency_hz = 5_000.0;
        cheap.piano.soundboard.max_frequency_hz = 5_000.0;
        cheap.piano.soundboard.max_modes = 80;
        cheap.piano.radiation.underside_gain = 0.0;
        cheap.piano.radiation.panels_x = 1;
        cheap.piano.radiation.directions_per_hemisphere = 1;
        cheap.piano.dampers.last_damped_key = 60;
        let model = build_model(&cheap).unwrap();
        check_model(&model, &cheap);
        assert_eq!(model.board.modes.len(), 80);
        assert_eq!(model.radiation.sources.len(), 1);
        assert_eq!(model.radiation.sources[0].direction, [0.0, 0.0, 1.0]);
        assert!(model.keys[key_index(60)].has_damper);
        assert!(!model.keys[key_index(61)].has_damper);

        let mut rich = Config::default();
        rich.piano.radiation.panels_x = 3;
        rich.piano.radiation.panels_y = 2;
        rich.piano.radiation.directions_per_hemisphere = 9;
        rich.piano.tuning.stretch = crate::config::StretchRule::EqualTemperament;
        let model = build_model(&rich).unwrap();
        check_model(&model, &rich);
        assert_eq!(model.radiation.sources.len(), 3 * 2 * 9 * 2);
    }

    #[test]
    fn highest_mode_respects_the_solver_limit() {
        // The solver refuses models whose highest mode exceeds 0.45 of its
        // internal rate; the slowest supported setting is 48 kHz.
        let model = build_model(&Config::default()).unwrap();
        let limit = 2.0 * PI * 0.45 * 48_000.0;
        let string_max = model
            .strings
            .iter()
            .flat_map(|s| &s.modes)
            .map(|m| m.omega)
            .fold(0.0, f64::max);
        let board_max = model
            .board
            .modes
            .iter()
            .map(|m| m.omega)
            .fold(0.0, f64::max);
        assert!(string_max < limit && board_max < limit);
    }

    #[test]
    fn invalid_configuration_is_an_error() {
        let mut config = Config::default();
        config.piano.soundboard.size_x_m = -1.0;
        assert!(build_model(&config).is_err());
        let mut config = Config::default();
        config.piano.tuning.temperament_high_key = config.piano.tuning.temperament_low_key + 3;
        assert!(build_model(&config).is_err());
    }

    /// The strings of the model carry the tuning rule's frequencies moved by
    /// the coupled correction of their key, and nothing else changes.
    #[test]
    fn rigid_first_partials_carry_the_coupled_correction() {
        let config = coupling::bare_plate_config();
        let model = build_model(&config).unwrap();
        let tunings = key_tunings(&config).unwrap();
        let scale = scale::build_scale(&config.piano.strings);
        let plan = tuning::first_partials(&config.piano.tuning, &scale).unwrap();
        assert_eq!(tunings.len(), KEY_COUNT);
        let mut moved = 0;
        for (k, tuning) in tunings.iter().enumerate() {
            assert_eq!(tuning.key, model.keys[k].key);
            let vertical: Vec<f64> = model.keys[k]
                .strings
                .iter()
                .map(|&s| &model.strings[s])
                .filter(|s| s.polarization == Polarization::Vertical)
                .map(|s| cents(s.modes[0].omega / (2.0 * PI) / plan[k]))
                .collect();
            let mean = vertical.iter().sum::<f64>() / vertical.len() as f64;
            assert!(
                (mean - tuning.correction_cents).abs() < 1e-9,
                "key {}: strings at {mean} cents, correction {}",
                tuning.key,
                tuning.correction_cents
            );
            if tuning.correction_cents != 0.0 {
                moved += 1;
            }
        }
        assert!(moved > 60, "{moved} keys corrected");

        // Switched off, the model is the rigid-end one: every key on the rule.
        let mut off = config.clone();
        off.piano.tuning.coupled = false;
        let rigid = build_model(&off).unwrap();
        check_model(&rigid, &off);
        for (k, key) in rigid.keys.iter().enumerate() {
            let vertical: Vec<f64> = key
                .strings
                .iter()
                .map(|&s| &rigid.strings[s])
                .filter(|s| s.polarization == Polarization::Vertical)
                .map(|s| cents(s.modes[0].omega / (2.0 * PI) / plan[k]))
                .collect();
            let mean = vertical.iter().sum::<f64>() / vertical.len() as f64;
            assert!(mean.abs() < 1e-9, "key {}: {mean} cents", key.key);
        }
        assert!(
            key_tunings(&off)
                .unwrap()
                .iter()
                .all(|t| t.outcome == coupling::Outcome::Off)
        );
        // Board, hammers and radiation do not depend on the switch.
        assert_eq!(rigid.board, model.board);
        assert_eq!(rigid.radiation, model.radiation);
        let hammers = |m: &PianoModel| m.keys.iter().map(|k| k.hammer.clone()).collect::<Vec<_>>();
        assert_eq!(hammers(&rigid), hammers(&model));

        // The forward question agrees with the tuning: middle C sounds on
        // its target, and 6.4 cents sharp of it without the correction.
        let target = plan[key_index(60)];
        let on = sounding_partial(&config, 60, 1).unwrap().unwrap();
        let without = sounding_partial(&off, 60, 1).unwrap().unwrap();
        assert!(cents(on.frequency_hz / target).abs() < 1e-5);
        assert!((cents(without.frequency_hz / target) - 6.36).abs() < 0.05);
        // A3 lies next to a soundboard resonance and is left alone: its
        // first partial is one of two modes shared by strings and board.
        let a3 = sounding_partial(&config, 57, 1).unwrap().unwrap();
        assert!((cents(a3.frequency_hz / plan[key_index(57)]) - 13.6).abs() < 0.1);
        assert!(a3.string_share < 0.7);
        assert_eq!(tunings[key_index(57)].outcome, coupling::Outcome::Hybrid);
    }

    /// Prints the figures of the default model; run with `--nocapture` to
    /// read them.
    #[test]
    fn default_model_report() {
        let config = Config::default();
        let start = Instant::now();
        let model = build_model(&config).unwrap();
        let elapsed = start.elapsed();
        println!("build time: {:.2} ms", elapsed.as_secs_f64() * 1e3);

        let physical: usize = model.keys.iter().map(|k| k.hammer.contacts.len()).sum();
        let string_modes: usize = model.strings.iter().map(|s| s.modes.len()).sum();
        println!(
            "strings: {physical} physical, {} with polarizations, {string_modes} modes",
            model.strings.len()
        );
        println!(
            "board modes: {}, sources: {}",
            model.board.modes.len(),
            model.radiation.sources.len()
        );

        let tensions = model.strings.iter().map(|s| s.tension);
        println!(
            "tension range: {:.0} to {:.0} N",
            tensions.clone().fold(f64::INFINITY, f64::min),
            tensions.fold(0.0, f64::max)
        );
        println!(
            "key  length_m  tension_N  B          rule_f1_hz  stretch_cents  partials  coupled tuning"
        );
        let scale = scale::build_scale(&config.piano.strings);
        let targets = tuning::first_partials(&config.piano.tuning, &scale).unwrap();
        let tunings = key_tunings(&config).unwrap();
        for key in [21u8, 33, 45, 57, 60, 69, 81, 93, 108] {
            let s = &scale[key_index(key)];
            let f1 = targets[key_index(key)];
            let tuning = &tunings[key_index(key)];
            let tension = s.tension_for_first_partial(f1 * tuning.ratio());
            let string = &model.strings[model.keys[key_index(key)].strings[0]];
            println!(
                "{key:3}  {:8.4}  {:9.1}  {:.3e}  {:10.3}  {:+13.2}  {:8}  partial {} {:?} {:+.2} c",
                s.length,
                tension,
                s.inharmonicity(tension),
                f1,
                cents(f1 / equal_temperament(config.piano.tuning.a4_hz, key)),
                string.modes.len(),
                tuning.partial,
                tuning.outcome,
                tuning.correction_cents,
            );
        }

        let modes = &model.board.modes;
        let below = |hz: f64| modes.iter().filter(|m| m.omega <= 2.0 * PI * hz).count();
        println!(
            "soundboard: first mode {:.1} Hz, modal density {:.4}/Hz below 1 kHz, {:.4}/Hz below \
             3 kHz, {:.4}/Hz below 10 kHz",
            modes[0].omega / (2.0 * PI),
            below(1_000.0) as f64 / 1_000.0,
            below(3_000.0) as f64 / 3_000.0,
            below(10_000.0) as f64 / 10_000.0,
        );
        let (mut sum, mut sum_real) = (0.0, 0.0);
        let keys = [33u8, 45, 57, 69, 81];
        for key in keys {
            let shape = model.board.bridge_shapes.row(key_index(key));
            let (magnitude, real) = soundboard::mean_mobility(modes, shape, 200.0, 2_000.0, 4_000);
            println!(
                "bridge at key {key}, 200 Hz to 2 kHz: 1/mean|Y| = {:.0} kg/s, 1/mean(Re Y) = \
                 {:.0} kg/s",
                1.0 / magnitude,
                1.0 / real
            );
            sum += 1.0 / magnitude;
            sum_real += 1.0 / real;
        }
        println!(
            "mean over these keys: {:.0} kg/s and {:.0} kg/s",
            sum / keys.len() as f64,
            sum_real / keys.len() as f64
        );
        assert!(elapsed.as_secs_f64() < 5.0);
    }
}
